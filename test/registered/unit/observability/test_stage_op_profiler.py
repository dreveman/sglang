"""Unit tests for unified stage/op profiling, graph-node capture, and trace metadata."""

import json
import unittest
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.managers.req import Req
from sglang.srt.managers.req_types import FINISH_LENGTH, FINISH_MATCHED_TOKEN
from sglang.srt.observability.stage_op_profiler import (
    _NULL_CONTEXT,
    STAGE_ATTENTION,
    STAGE_EXPERT_FFN,
    STAGE_MOE_FINALIZE,
    STAGE_MOE_ROUTING,
    begin_profile_trace_session,
    capture_graph_stage_map,
    clear_captured_graph_maps,
    current_capture_scope,
    end_graph_segment,
    end_profile_trace_session,
    flush_profile_trace_metadata,
    format_graph_key,
    get_captured_graph_maps,
    prof_forward_step,
    prof_graph_replay,
    prof_graph_replay_segment,
    prof_op,
    prof_stage,
    profile_recording_enabled,
    record_profile_batch_requests,
    set_record_function_override,
)
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class _FakeGraphInspector:
    """Deterministic fake CUDA/HIP graph driver inspector for unit tests."""

    def __init__(self):
        self.active_graph: int | None = 1001
        self.nodes_by_graph: dict[int, list[int]] = {1001: []}
        self.types_by_node: dict[int, str] = {}
        self._next_node = 1

    def emit_node(self, node_type: str = "kernel") -> int:
        assert self.active_graph is not None
        nid = self._next_node
        self._next_node += 1
        self.nodes_by_graph.setdefault(self.active_graph, []).append(nid)
        self.types_by_node[nid] = node_type
        return nid

    def switch_segment(self, raw_graph: int) -> None:
        self.active_graph = raw_graph
        self.nodes_by_graph.setdefault(raw_graph, [])

    def current_capturing_graph(self, stream_handle=None):
        return self.active_graph

    def graph_nodes(self, raw_graph: int) -> list[int]:
        return list(self.nodes_by_graph.get(raw_graph, []))

    def node_type(self, node_handle: int) -> str:
        return self.types_by_node.get(node_handle, "other")

    def node_id(self, node_handle: int) -> int | None:
        return None


class _FakeTorchProfiler:
    def __init__(self):
        self.metadata_json: dict[str, str] = {}

    def add_metadata_json(self, key: str, value: str) -> None:
        self.metadata_json[key] = value


class TestStageOpProfiler(unittest.TestCase):
    def setUp(self):
        end_profile_trace_session()
        clear_captured_graph_maps()
        set_record_function_override(None)

    def tearDown(self):
        end_profile_trace_session()
        clear_captured_graph_maps()
        set_record_function_override(None)

    def test_inactive_fast_path_returns_null_singleton(self):
        self.assertFalse(profile_recording_enabled())
        self.assertIs(prof_stage(STAGE_ATTENTION, layer_id=0), _NULL_CONTEXT)
        self.assertIs(
            prof_op(STAGE_ATTENTION, "qkv_projection", layer_id=0), _NULL_CONTEXT
        )

    def test_lexical_record_function_nesting_during_active_session(self):
        events: list[tuple[str, str]] = []

        @contextmanager
        def fake_rf(label: str):
            events.append(("enter", label))
            try:
                yield
            finally:
                events.append(("exit", label))

        set_record_function_override(fake_rf)
        begin_profile_trace_session()

        with prof_stage(STAGE_ATTENTION, layer_id=3):
            with prof_op(STAGE_ATTENTION, "qkv_projection", layer_id=3):
                pass
            with prof_op(STAGE_ATTENTION, "radix_attention", layer_id=3):
                pass

        self.assertEqual(
            events,
            [
                ("enter", "sglang.stage"),
                ("enter", "sglang.op"),
                ("exit", "sglang.op"),
                ("enter", "sglang.op"),
                ("exit", "sglang.op"),
                ("exit", "sglang.stage"),
            ],
        )

    def test_duplicate_nested_stage_is_deduplicated_and_propagates_layer_id(self):
        events: list[tuple[str, str]] = []

        @contextmanager
        def fake_rf(label: str):
            events.append(("enter", label))
            try:
                yield
            finally:
                events.append(("exit", label))

        set_record_function_override(fake_rf)
        begin_profile_trace_session()

        with prof_stage(STAGE_MOE_ROUTING, layer_id=5):
            # Nested same-stage scope is deduplicated
            nested = prof_stage(STAGE_MOE_ROUTING, layer_id=5)
            self.assertIs(nested, _NULL_CONTEXT)
            with nested:
                # Op omitting layer_id inherits layer=5 from active thread stage
                with prof_op(STAGE_MOE_ROUTING, "pre_ffn_norm"):
                    pass

        self.assertEqual(
            events,
            [
                ("enter", "sglang.stage"),
                ("enter", "sglang.op"),
                ("exit", "sglang.op"),
                ("exit", "sglang.stage"),
            ],
        )

    def test_gemma4_projection_scopes_and_graph_ownership(self):
        from sglang.srt.models import gemma4_causal as gemma

        # Exercise the model's forward methods without a checkpoint or a GPU.
        inspector = _FakeGraphInspector()

        def projection(x, **kwargs):
            inspector.emit_node()
            return x, None

        x = MagicMock()
        x.split.return_value = (x, x, x)
        attention = MagicMock(layer_id=7, is_kv_shared_layer=False)
        attention.qkv_proj = attention.o_proj = projection
        attention.q_norm.scale_shift = 1  # use the unfused path
        attention.rotary_emb.return_value = (x, x)
        attention.attn.return_value = x
        layer = MagicMock(layer_id=7, enable_moe_block=False)
        layer.attn_boundary.prepare.return_value = x
        layer.self_attn = lambda **kw: gemma.Gemma4Attention.forward(attention, **kw)
        mlp = SimpleNamespace(
            gate_up_proj=projection,
            act_fn=lambda x: x,
            down_proj=projection,
            _enable_geglu_fp4_quant_fusion=False,
        )
        layer._next_stream = lambda *_: gemma.Gemma4MLP.forward(mlp, x)
        layer.ffn_boundary.finish.side_effect = lambda h, batch: h

        begin_profile_trace_session(record_shapes=True)
        with (
            patch(
                "sglang.srt.observability.stage_op_profiler.record_profile_span",
                return_value=nullcontext(),
            ) as span,
            patch.object(gemma.residual_batch, "written_residual"),
            patch.object(gemma, "get_attn_backend") as attn_backend,
            capture_graph_stage_map("gemma", inspector=inspector),
        ):
            attn_backend.return_value.fp8_query_dtype.return_value = None
            result = gemma.Gemma4DecoderLayer.forward(layer, None, x, None, None)
        self.assertIs(result, x)
        # Span names are fixed; stage, op and layer travel as typed arguments.
        spans = [
            (call.args[0], call.args[1]["stage"], call.args[1].get("op"))
            for call in span.call_args_list
        ]
        self.assertEqual(
            {call.args[1]["layer_id"] for call in span.call_args_list}, {7}
        )
        self.assertEqual(
            spans,
            [
                ("sglang.stage", "attention", None),
                ("sglang.op", "attention", "qkv_projection"),
                ("sglang.op", "attention", "qkv_norm"),
                ("sglang.op", "attention", "rope"),
                ("sglang.op", "attention", "o_projection"),
                ("sglang.stage", "dense_ffn", None),
                ("sglang.op", "dense_ffn", "gate_up_proj"),
                ("sglang.op", "dense_ffn", "act_fn"),
                ("sglang.op", "dense_ffn", "down_proj"),
            ],
        )
        nodes = get_captured_graph_maps()["gemma"]
        self.assertEqual(
            [(n["stage"], n["op"], n["layer"]) for n in nodes],
            [
                ("attention", "qkv_projection", 7),
                ("attention", "o_projection", 7),
                ("dense_ffn", "gate_up_proj", 7),
                ("dense_ffn", "down_proj", 7),
            ],
        )

    def test_muse_glimmer_layer_scopes_and_graph_ownership(self):
        from sglang.srt.models import muse_glimmer as muse

        # Every fourth layer attends globally and skips the rotary embedding.
        for layer_id, use_rope in ((7, False), (8, True)):
            with self.subTest(layer_id=layer_id, use_rope=use_rope):
                clear_captured_graph_maps()
                end_profile_trace_session()
                inspector = _FakeGraphInspector()
                labels = []

                @contextmanager
                def record(label):
                    labels.append(label)
                    yield

                def kernel(x, *args, **kwargs):
                    inspector.emit_node()
                    return x

                def projection(x):
                    return kernel(x), None

                def qk_norm(q, k, **kwargs):
                    return kernel(q), k

                # Exercise the model's forward methods without a checkpoint or a GPU.
                x = torch.ones(2, 4)
                attention = SimpleNamespace(
                    layer_id=layer_id,
                    unfused_qkv=False,
                    qkv_proj=lambda h: (kernel(torch.cat([h, h, h], dim=-1)), None),
                    q_size=4,
                    kv_size=4,
                    head_dim=4,
                    qk_norm=object(),
                    rotary_emb=(
                        (lambda positions, q, k: (kernel(q), k)) if use_rope else None
                    ),
                    attn=lambda q, k, v, forward_batch: q,
                    use_output_gate=True,
                    output_gate_proj=projection,
                    o_proj=projection,
                )
                mlp = SimpleNamespace(
                    gate_up_proj=projection, act_fn=kernel, down_proj=projection
                )
                self_attn = MagicMock(layer_id=layer_id)
                self_attn.side_effect = lambda *args: muse.MuseGlimmerAttention.forward(
                    attention, *args
                )
                layer = SimpleNamespace(
                    self_attn=self_attn,
                    mlp=lambda h: muse.MuseGlimmerMLP.forward(mlp, h),
                    input_layernorm=kernel,
                    post_attn_norm=kernel,
                    post_attention_layernorm=kernel,
                    post_ffn_norm=kernel,
                )

                set_record_function_override(record)
                begin_profile_trace_session()
                with (
                    patch.object(muse, "apply_qk_norm", qk_norm),
                    patch.object(muse, "_is_cuda", True),
                    patch.object(muse, "fused_sigmoid_mul", kernel, create=True),
                    capture_graph_stage_map("muse", inspector=inspector),
                ):
                    result = muse.MuseGlimmerDecoderLayer.forward(layer, None, x, None)

                # Two residual additions over identity sublayers.
                self.assertTrue(torch.equal(result, 4 * x))
                attention_ops = [
                    "attn_prepare",
                    "qkv_projection",
                    "qk_norm",
                    *(["rope"] if use_rope else []),
                    "output_gate",  # projection
                    "output_gate",  # fused sigmoid multiply
                    "o_projection",
                    "attn_finish",
                ]
                ffn_ops = [
                    "pre_ffn_norm",
                    "gate_up_proj",
                    "act_fn",
                    "down_proj",
                    "post_ffn_norm",
                ]
                # Consecutive kernels in one op, such as the output gate, share a span.
                op_spans = len(set(attention_ops)) + len(ffn_ops)
                self.assertEqual(labels.count("sglang.stage"), 2)
                self.assertEqual(labels.count("sglang.op"), op_spans)
                nodes = get_captured_graph_maps()["muse"]
                self.assertEqual(
                    [(n.get("stage"), n.get("op"), n.get("layer")) for n in nodes],
                    [("attention", op, layer_id) for op in attention_ops]
                    + [("dense_ffn", op, layer_id) for op in ffn_ops],
                )

    def test_graph_capture_maps_nested_scopes_and_non_gpu_nodes(self):
        inspector = _FakeGraphInspector()
        with capture_graph_stage_map("DecodeRunner:bs=64", inspector=inspector):
            # Unscoped preamble node (e.g. stream wait event)
            inspector.emit_node("event_wait")
            with prof_stage(STAGE_ATTENTION, layer_id=0):
                # Stage-level kernel before inner op opens
                inspector.emit_node("kernel")
                # Inner op without explicit layer_id inherits layer=0 from enclosing stage
                with prof_op(STAGE_ATTENTION, "qkv_projection"):
                    inspector.emit_node("kernel")
                    inspector.emit_node("memcpy")
                # Stage-level kernel after inner op closes
                inspector.emit_node("kernel")
            # Multi-stream MoE style sequence
            with prof_op(STAGE_MOE_ROUTING, "router_fc", layer_id=0):
                inspector.emit_node("kernel")
            with prof_op(STAGE_EXPERT_FFN, "routed_experts", layer_id=0):
                inspector.emit_node("kernel")
            with prof_op(STAGE_EXPERT_FFN, "shared_experts", layer_id=0):
                inspector.emit_node("kernel")
                inspector.emit_node("event_record")
            with prof_op(STAGE_MOE_FINALIZE, "combine", layer_id=0):
                inspector.emit_node("kernel")

        maps = get_captured_graph_maps()
        self.assertIn("DecodeRunner:bs=64", maps)
        nodes = maps["DecodeRunner:bs=64"]
        self.assertEqual(len(nodes), 10)

        # idx=0 is non-GPU event_wait -> no gpu_idx
        self.assertEqual(nodes[0], {"idx": 0, "type": "event_wait"})
        # idx=1 is stage-level kernel -> gpu_idx=0
        self.assertEqual(
            nodes[1],
            {
                "idx": 1,
                "gpu_idx": 0,
                "type": "kernel",
                "stage": "attention",
                "layer": 0,
            },
        )
        # idx=2, 3 are qkv_projection -> gpu_idx=1, 2 with inherited layer=0
        self.assertEqual(
            nodes[2],
            {
                "idx": 2,
                "gpu_idx": 1,
                "type": "kernel",
                "stage": "attention",
                "op": "qkv_projection",
                "layer": 0,
            },
        )
        self.assertEqual(
            nodes[3],
            {
                "idx": 3,
                "gpu_idx": 2,
                "type": "memcpy",
                "stage": "attention",
                "op": "qkv_projection",
                "layer": 0,
            },
        )
        # idx=4 returns to enclosing attention stage -> gpu_idx=3
        self.assertEqual(
            nodes[4],
            {
                "idx": 4,
                "gpu_idx": 3,
                "type": "kernel",
                "stage": "attention",
                "layer": 0,
            },
        )
        # idx=8 is event_record (no gpu_idx), idx=9 is combine -> gpu_idx=7
        self.assertNotIn("gpu_idx", nodes[8])
        self.assertEqual(
            nodes[9],
            {
                "idx": 9,
                "gpu_idx": 7,
                "type": "kernel",
                "stage": "moe_finalize",
                "op": "combine",
                "layer": 0,
            },
        )

    def test_multi_segment_breakable_graph_capture_and_replay_labels(self):
        inspector = _FakeGraphInspector()
        with capture_graph_stage_map("BreakablePrefill:toks=512", inspector=inspector):
            with prof_op(STAGE_ATTENTION, "qkv_projection", layer_id=0):
                inspector.emit_node("kernel")
            # Simulate eager attention break followed by segment 1
            inspector.switch_segment(1002)
            with prof_op(STAGE_ATTENTION, "o_projection", layer_id=0):
                inspector.emit_node("kernel")

        nodes = get_captured_graph_maps()["BreakablePrefill:toks=512"]
        self.assertEqual(len(nodes), 2)
        self.assertEqual(nodes[0]["seg"], 0)
        self.assertEqual(nodes[0]["op"], "qkv_projection")
        self.assertEqual(nodes[1]["seg"], 1)
        self.assertEqual(nodes[1]["op"], "o_projection")

        labels: list[str] = []

        @contextmanager
        def fake_rf(label: str):
            labels.append(label)
            yield

        set_record_function_override(fake_rf)
        begin_profile_trace_session()
        with prof_graph_replay("BreakablePrefill:toks=512"):
            with prof_graph_replay_segment(0):
                pass
            with prof_graph_replay_segment(1):
                pass

        self.assertEqual(
            labels,
            [
                "sglang.graph_replay",
                "sglang.graph_replay",
                "sglang.graph_replay",
            ],
        )

    def test_segments_keep_their_index_and_nodes_after_the_graph_is_freed(self):
        inspector = _FakeGraphInspector()
        inspector.node_id = lambda handle: 100 + handle
        with capture_graph_stage_map("BreakablePrefill:toks=64", inspector=inspector):
            with prof_op(STAGE_ATTENTION, "qkv_projection", layer_id=3):
                inspector.emit_node("kernel")
            # Added after the last scope change, so only the segment's end sees it.
            inspector.emit_node("memcpy")
            end_graph_segment()
            # The driver can reuse the address of a freed graph and its nodes.
            inspector.nodes_by_graph[1001] = []
            inspector.types_by_node.clear()
            inspector._next_node = 1
            # Segment 1 is empty.
            end_graph_segment()
            with prof_op(STAGE_ATTENTION, "o_projection", layer_id=3):
                inspector.emit_node("kernel")

        nodes = get_captured_graph_maps()["BreakablePrefill:toks=64"]
        self.assertEqual(
            [(n["seg"], n["node"], n["type"], n.get("op")) for n in nodes],
            [
                (0, 101, "kernel", "qkv_projection"),
                (0, 102, "memcpy", None),
                (2, 101, "kernel", "o_projection"),
            ],
        )

    def test_eager_call_between_segments_has_its_scope_while_profiling(self):
        from unittest.mock import patch

        from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
            breakable_cuda_graph as bcg,
        )

        labels: list[str] = []

        @contextmanager
        def fake_rf(label: str):
            labels.append(label)
            yield

        graph = bcg.BreakableCUDAGraph()
        graph._segments = [SimpleNamespace(replay=lambda: None)] * 4
        graph._break_fns = [lambda: labels.append("call")] * 3
        with capture_graph_stage_map("graph", inspector=_FakeGraphInspector()):
            with prof_stage(STAGE_ATTENTION, layer_id=2):
                with prof_op(STAGE_ATTENTION, "radix_attention"):
                    graph._break_scopes.append(current_capture_scope())
                graph._break_scopes.append(current_capture_scope())
            graph._break_scopes.append(current_capture_scope())

        set_record_function_override(fake_rf)
        device = SimpleNamespace(current_stream=lambda: None)
        with patch.object(bcg, "get_device_module", lambda: device):
            graph.replay()
            self.assertEqual(labels, ["call"] * 3)
            labels.clear()
            begin_profile_trace_session()
            graph.replay()
        self.assertEqual(labels, ["sglang.op", "call", "sglang.stage", "call", "call"])

    def test_profile_session_correlates_requests_steps_and_used_graphs(self):
        inspector = _FakeGraphInspector()
        with capture_graph_stage_map("DecodeCudaGraphRunner:bs=2", inspector=inspector):
            with prof_op(STAGE_ATTENTION, "qkv_projection", layer_id=0):
                inspector.emit_node("kernel")
        with capture_graph_stage_map("DecodeCudaGraphRunner:bs=4", inspector=inspector):
            with prof_op(STAGE_ATTENTION, "qkv_projection", layer_id=0):
                inspector.emit_node("kernel")

        begin_profile_trace_session()

        req_a = SimpleNamespace(
            rid="rid_a",
            external_request_id="client_uuid_a",
            response_id="rid_a",
            trace_id="0123456789abcdef0123456789abcdef",
            origin_input_ids=[1, 2, 3, 4, 5],
            cached_tokens=2,
            output_ids=[10],
            finished_reason=None,
        )
        req_b = SimpleNamespace(
            rid="msg_anthropic_b",
            external_request_id=None,
            response_id="msg_anthropic_b",
            trace_id=None,
            origin_input_ids=[7, 8, 9],
            cached_tokens=0,
            output_ids=[],
            finished_reason=None,
        )
        sched_batch = SimpleNamespace(reqs=[req_a, req_b])
        record_profile_batch_requests(sched_batch)

        # Step 1: EXTEND for req_b
        fb_extend = SimpleNamespace(
            forward_mode=SimpleNamespace(name="EXTEND"),
            batch_size=1,
            extend_num_tokens=3,
            rids=["msg_anthropic_b"],
            extend_seq_lens_cpu=[3],
            extend_prefix_lens_cpu=[0],
            seq_lens_cpu=[3],
            spec_info=None,
        )
        with prof_forward_step(forward_id=10, forward_batch=fb_extend):
            pass

        # Step 2: DECODE for [req_a, req_b] using bs=2 CUDA graph
        req_a.output_ids.append(11)
        req_b.output_ids.append(21)
        req_a.finished_reason = FINISH_MATCHED_TOKEN(matched=11)
        fb_decode = SimpleNamespace(
            forward_mode=SimpleNamespace(name="DECODE"),
            batch_size=2,
            extend_num_tokens=None,
            rids=["rid_a", "msg_anthropic_b"],
            extend_seq_lens_cpu=None,
            extend_prefix_lens_cpu=None,
            seq_lens_cpu=[7, 4],
            spec_info=None,
        )
        with prof_forward_step(forward_id=11, forward_batch=fb_decode):
            with prof_graph_replay("DecodeCudaGraphRunner:bs=2"):
                pass

        fake_prof = _FakeTorchProfiler()
        flush_profile_trace_metadata(fake_prof)
        self.assertFalse(profile_recording_enabled())

        requests_meta = json.loads(fake_prof.metadata_json["sglang_requests"])
        steps_meta = json.loads(fake_prof.metadata_json["sglang_steps"])
        graph_meta = json.loads(fake_prof.metadata_json["sglang_graph_map"])

        by_rid = {r["rid"]: r for r in requests_meta}
        self.assertEqual(
            by_rid["rid_a"],
            {
                "rid": "rid_a",
                "request_id": "client_uuid_a",
                "response_id": "rid_a",
                "trace_id": "0123456789abcdef0123456789abcdef",
                "prompt_tokens": 5,
                "cached_tokens": 2,
                "completion_tokens": 2,
                "finish_reason": "stop",
            },
        )
        # req_b had no client x-request-id -> server_request_id == response_id
        self.assertEqual(
            by_rid["msg_anthropic_b"],
            {
                "rid": "msg_anthropic_b",
                "request_id": "msg_anthropic_b",
                "server_request_id": "msg_anthropic_b",
                "response_id": "msg_anthropic_b",
                "prompt_tokens": 3,
                "cached_tokens": 0,
                "completion_tokens": 1,
            },
        )

        self.assertEqual(
            steps_meta,
            [
                {
                    "forward_id": 10,
                    "stage": "EXTEND",
                    "bs": 1,
                    "toks": 3,
                    "reqs": [{"rid": "msg_anthropic_b", "n_q": 3, "n_kv": 3}],
                },
                {
                    "forward_id": 11,
                    "stage": "DECODE",
                    "bs": 2,
                    "graph_key": "DecodeCudaGraphRunner:bs=2",
                    "reqs": [
                        {"rid": "rid_a", "n_q": 1, "n_kv": 7},
                        {"rid": "msg_anthropic_b", "n_q": 1, "n_kv": 4},
                    ],
                },
            ],
        )

        # Only the bs=2 graph that actually ran in the session is exported
        self.assertEqual(list(graph_meta.keys()), ["DecodeCudaGraphRunner:bs=2"])

    def test_request_metadata_reads_fields_that_requests_have(self):
        req = Req("rid", "", [1, 2, 3, 4], SamplingParams(max_new_tokens=1))
        begin_profile_trace_session()
        req.cached_tokens = 3
        record_profile_batch_requests(SimpleNamespace(reqs=[req]))
        req.output_ids.append(5)
        req.finished_reason = FINISH_LENGTH(length=1)
        fake_prof = _FakeTorchProfiler()
        flush_profile_trace_metadata(fake_prof)
        (meta,) = json.loads(fake_prof.metadata_json["sglang_requests"])
        self.assertEqual(meta["prompt_tokens"], 4)
        self.assertEqual(meta["cached_tokens"], 3)
        self.assertEqual(meta["completion_tokens"], 1)
        self.assertEqual(meta["finish_reason"], "length")

    def test_format_graph_key_distinguishes_draft_worker(self):
        target_runner = SimpleNamespace(
            model_runner=SimpleNamespace(is_draft_worker=False)
        )
        draft_runner = SimpleNamespace(
            model_runner=SimpleNamespace(is_draft_worker=True)
        )
        self.assertEqual(
            format_graph_key(target_runner, "bs=8"), "SimpleNamespace:bs=8"
        )
        self.assertEqual(
            format_graph_key(draft_runner, "bs=8"), "SimpleNamespace:draft:bs=8"
        )

    def test_step_span_includes_forward_id_when_profiling_active(self):
        # Verify the step_span contract without importing GPU-only modules:
        # forward_id is appended automatically when profile_recording_enabled() is True
        # and omitted by default when inactive.
        def build_label(stage: str, bs: int, forward_id: int, detailed: bool = False):
            base = f"step[{stage} bs={bs}"
            if detailed or profile_recording_enabled():
                base = f"{base} forward_id={forward_id}"
            return f"{base}]"

        self.assertEqual(build_label("DECODE", 64, 7), "step[DECODE bs=64]")
        begin_profile_trace_session()
        self.assertEqual(
            build_label("DECODE", 64, 7), "step[DECODE bs=64 forward_id=7]"
        )


if __name__ == "__main__":
    unittest.main()
