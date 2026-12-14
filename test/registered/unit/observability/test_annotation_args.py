"""Profiler args on stable attribution spans and backward-compatible step spans."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.step_span_utils import set_detailed_annotations_enabled
from sglang.srt.observability.annotation_args import (
    supports_annotation_args,
    validate_annotation_format,
)
from sglang.srt.observability.profile_utils import (
    build_step_span_name,
    forward_step_span,
)
from sglang.srt.observability.stage_op_profiler import (
    begin_profile_trace_session,
    end_profile_trace_session,
    prof_graph_replay,
    prof_graph_replay_segment,
    prof_op,
    prof_stage,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


@unittest.skipUnless(supports_annotation_args(), "PyTorch has no typed annotation API")
class TestAnnotationArgs(unittest.TestCase):
    def _capture(self, record_shapes, annotation_format, *, perfetto_path=None):
        batch = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            batch_size=1,
            extend_num_tokens=1,
            seq_lens_cpu=None,
            extend_seq_lens_cpu=[1],
            extend_prefix_lens_cpu=[21],
        )
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU],
            with_stack=False,
            record_shapes=record_shapes,
        ) as profiler:
            begin_profile_trace_session(
                record_shapes=record_shapes, annotation_format=annotation_format
            )
            set_detailed_annotations_enabled(True)
            try:
                with forward_step_span(batch, forward_id=678):
                    with (
                        prof_stage("attention", layer_id=3),
                        prof_op("attention", "qkv"),
                    ):
                        torch.ones(1)
                    with (
                        prof_graph_replay(
                            "runner:key",
                            runner=SimpleNamespace(),
                            shape_key=SimpleNamespace(size=4, variant_label="test"),
                        ),
                        prof_graph_replay_segment(0),
                    ):
                        torch.ones(1)
            finally:
                end_profile_trace_session()
                set_detailed_annotations_enabled(False)
        if perfetto_path is not None:
            profiler.export_perfetto_trace(str(perfetto_path))
            return None
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trace.json"
            profiler.export_chrome_trace(str(path))
            return json.loads(path.read_text())["traceEvents"]

    def test_names_args_and_consecutive_capture_isolation(self):
        legacy_name = (
            "step[EXTEND bs=1 toks=1 c_sq=1 c_sqsq=1 c_sqsk=22 c_sk=22 "
            "ext=[1] prefix=[21] forward_id=678]"
        )
        for shapes, fmt, step_name in (
            (True, "structured", "sglang.step"),
            (False, "legacy", legacy_name),
            (True, "legacy", legacy_name),
        ):
            with self.subTest(shapes=shapes, annotation_format=fmt):
                events = self._capture(shapes, fmt)

                def span_args(name):
                    return [e["args"] for e in events if e.get("name") == name]

                self.assertFalse(any(e.get("cat") == "python_function" for e in events))
                (step,) = span_args(step_name)
                (stage,) = span_args("sglang.stage")
                (op,) = span_args("sglang.op")
                replay, segment = sorted(
                    span_args("sglang.graph_replay"),
                    key=lambda args: "segment" in args,
                )
                if shapes:
                    self.assertEqual(step["forward_id"], 678)
                    self.assertEqual(step["batch_size"], 1)
                    self.assertEqual(step["mode"], "EXTEND")
                    self.assertEqual(step["c_sqsk"], 22)
                    self.assertEqual((step["ext"], step["prefix"]), ("[1]", "[21]"))
                    self.assertEqual(stage["layer_id"], 3)
                    self.assertEqual(op["op"], "qkv")
                    self.assertEqual(op["layer_id"], 3)
                    self.assertEqual(replay["size"], 4)
                    self.assertEqual(replay["variant_label"], "test")
                    self.assertEqual(segment["graph_key"], "runner:key")
                    self.assertEqual(segment["segment"], 0)
                else:
                    self.assertNotIn("forward_id", step)
                    self.assertNotIn("layer_id", stage)
                    self.assertNotIn("op", op)
                    self.assertNotIn("graph_key", replay)

    def test_legacy_verify_and_draft_labels(self):
        batch = SimpleNamespace(forward_mode=ForwardMode.TARGET_VERIFY, batch_size=2)
        self.assertEqual(
            build_step_span_name(batch, False, forward_id=7), "step[VERIFY bs=2]"
        )
        begin_profile_trace_session(record_shapes=False)
        try:
            self.assertEqual(
                build_step_span_name(batch, False, forward_id=7),
                "step[VERIFY bs=2 forward_id=7]",
            )
            self.assertEqual(
                build_step_span_name(batch, False, is_draft_worker=True, forward_id=7),
                "step[DRAFT bs=2 forward_id=7]",
            )
        finally:
            end_profile_trace_session()

    def test_structured_mode_requires_shapes_and_cpu(self):
        for shapes, activities in ((False, ["CPU"]), (True, ["GPU"])):
            with self.assertRaisesRegex(ValueError, "require record_shapes=true"):
                validate_annotation_format("structured", shapes, activities)
        validate_annotation_format("structured", True, ["CPU"])


if __name__ == "__main__":
    unittest.main()
