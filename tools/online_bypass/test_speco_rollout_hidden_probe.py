"""Test MRV2 verify-row selection on CPU or an isolated NPU."""

from contextlib import nullcontext
import os
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call, patch

import torch

from prepare_speco_rollout_hidden_probe import ANCHOR, instrument_runner
from speco_rollout_hidden_probe import Probe, Window, WindowExporter, _write, validate_payload
from speco_rollout_hidden_sample import token_digest, verified_sample


def make_export_window(value):
    ids = torch.arange(value, value + 4)
    hidden = torch.full((9, 3, 4), value, dtype=torch.bfloat16)
    payload = {
        "hidden_states": hidden,
        "input_ids": ids[:-1],
        "next_token_ids": ids[1:],
        "present": torch.ones(3, dtype=torch.bool),
    }
    return SimpleNamespace(hidden=hidden, payload=lambda: payload)


def mock_export_device(window):
    device = Mock()
    device.device.side_effect = lambda _: nullcontext()
    device.stream.side_effect = lambda _: nullcontext()
    device.Event.side_effect = [Mock(), Mock()]
    real_empty = torch.empty
    with (
        patch.object(torch, "get_device_module", return_value=device),
        patch.object(torch, "empty", side_effect=lambda *args, pin_memory, **kwargs: real_empty(*args, **kwargs)),
    ):
        exporter = WindowExporter(window)
    return device, exporter


class HiddenProbeTest(unittest.TestCase):
    def test_rejection_and_window_boundaries(self):
        device = os.environ.get("SPECO_HIDDEN_TEST_DEVICE", "cpu")
        if device.startswith("npu"):
            import torch_npu  # noqa: F401

        def ids(values):
            return torch.tensor(values, dtype=torch.int64, device=device)

        def layers(values):
            base = torch.tensor(values, dtype=torch.bfloat16, device=device)
            return tuple((base + 10 * layer)[:, None].repeat(1, 4) for layer in range(9))

        window = Window(10, 4, 4, layers([0]), ids([0]), ids([0]))
        # Verify accepts the first proposed token and rejects the remaining two.
        window.add(ids([9, 10, 11, 12]), ids(2), ids(2), ids([90, 100, 910, 920]),
                   ids([100, 110, -1, -1]), layers([9, 10, 91, 92]))
        with self.assertRaisesRegex(ValueError, "complete hidden window"):
            validate_payload({k: v.cpu() for k, v in window.payload().items()})
        # The replacement token is evaluated on the next pass. All proposals
        # are accepted here and the sampler emits a bonus token at the end.
        window.add(ids([11, 12, 13, 14]), ids(4), ids(0), ids([110, 120, 130, 140]),
                   ids([120, 130, 140, 150]), layers([11, 12, 13, 14]))
        payload = {k: v.cpu() for k, v in window.payload().items()}
        validate_payload(payload)
        self.assertEqual(payload["input_ids"].tolist(), [100, 110, 120, 130])
        self.assertEqual(payload["next_token_ids"].tolist(), [110, 120, 130, 140])
        self.assertTrue(torch.equal(payload["hidden_states"], torch.stack(layers([10, 11, 12, 13])).cpu()))
        if device.startswith("npu"):
            with tempfile.TemporaryDirectory() as directory:
                probe = Probe.__new__(Probe)
                probe.directory = Path(directory)
                probe.rank = 0
                probe.request_id = "fixture"
                probe.window = window
                writer = probe.publish()
                writer.join(timeout=20)
                self.assertFalse(writer.is_alive())
                [path] = probe.directory.glob("*.pt")
                result = torch.load(path, weights_only=True)
                for key, expected in payload.items():
                    self.assertTrue(torch.equal(expected, result[key]), key)

    def test_exporter_reuses_copy_slot_only_after_writer_exits(self):
        first, second = make_export_window(10), make_export_window(20)
        device, exporter = mock_export_device(first)
        writer_started = threading.Event()
        finish_write = threading.Event()
        host_ids = {key: id(tensor) for key, tensor in exporter.host.items()}

        def delayed_write(path, metadata, payload):
            writer_started.set()
            if finish_write.wait(timeout=10):
                _write(path, metadata, payload)

        with tempfile.TemporaryDirectory() as directory:
            first_path, second_path = (Path(directory) / name for name in ("first.pt", "second.pt"))
            with patch("speco_rollout_hidden_probe._write", side_effect=delayed_write):
                writer = exporter.publish(first, first_path, {"revision": 1})
                try:
                    self.assertTrue(writer_started.wait(timeout=5))
                    self.assertIsNone(exporter.publish(second, second_path, {"revision": 2}))
                finally:
                    finish_write.set()
                    writer.join(timeout=5)
                self.assertFalse(writer.is_alive())
                writer = exporter.publish(second, second_path, {"revision": 2})
                writer.join(timeout=5)
                self.assertFalse(writer.is_alive())
            for path, window, revision in ((first_path, first, 1), (second_path, second, 2)):
                result = torch.load(path, weights_only=True)
                self.assertEqual(result["revision"], revision)
                for key, tensor in window.payload().items():
                    self.assertTrue(torch.equal(result[key], tensor), key)
        self.assertEqual(host_ids, {key: id(tensor) for key, tensor in exporter.host.items()})
        self.assertEqual(device.Stream.call_count, 1)
        self.assertEqual(device.Event.call_count, 2)
        self.assertEqual(exporter.copy_stream.wait_event.call_args_list, [call(exporter.source_ready)] * 2)
        self.assertEqual(exporter.source_ready.record.call_args_list, [call(device.current_stream.return_value)] * 2)
        self.assertEqual(exporter.copy_done.record.call_args_list, [call(exporter.copy_stream)] * 2)

    def test_exporter_disables_slot_if_copy_completion_is_unknown(self):
        window = make_export_window(10)
        _, exporter = mock_export_device(window)
        exporter.copy_done.synchronize.side_effect = RuntimeError("event failed")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "window.pt"
            with self.assertLogs("speco_rollout_hidden_probe", level="ERROR"):
                writer = exporter.publish(window, path, {})
                writer.join(timeout=5)
            self.assertFalse(writer.is_alive())
            self.assertTrue(exporter.failed)
            self.assertIs(exporter._inflight_window, window)
            self.assertIsNone(exporter.publish(window, path, {}))
            self.assertFalse(path.exists())
        self.assertEqual(exporter.source_ready.record.call_count, 1)

    def test_exporter_quarantines_slot_if_copy_submission_fails(self):
        window = make_export_window(10)
        _, exporter = mock_export_device(window)
        exporter.copy_done.record.side_effect = RuntimeError("event record failed")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "window.pt"
            with self.assertLogs("speco_rollout_hidden_probe", level="ERROR"):
                self.assertIsNone(exporter.publish(window, path, {}))
            self.assertTrue(exporter.failed)
            self.assertIs(exporter._inflight_window, window)
            self.assertIsNone(exporter.publish(window, path, {}))
            self.assertFalse(path.exists())
        self.assertEqual(exporter.copy_done.record.call_count, 1)
        exporter.copy_done.synchronize.assert_not_called()

    def test_mismatched_shifted_labels_fail(self):
        payload = {
            "present": torch.tensor([True, True]),
            "input_ids": torch.tensor([5, 6]),
            "next_token_ids": torch.tensor([7, 8]),
        }
        with self.assertRaisesRegex(ValueError, "subsequent verified inputs"):
            validate_payload(payload)

    def test_runner_overlay_fails_closed(self):
        original = "class Runner:\n    def sample_tokens(self):\n" + ANCHOR
        patched = instrument_runner(original)
        self.assertEqual(patched.count("speco_rollout_hidden_probe import capture"), 1)
        with self.assertRaises(ValueError):
            instrument_runner(patched)
        with self.assertRaises(ValueError):
            instrument_runner("pass")

    def test_online_sample_requires_committed_tokens_mask_and_head(self):
        ids = torch.tensor([10, 11, 12, 13, 14, 15])
        mask = torch.tensor([False, False, True, True, True, True])
        sample = {
            "session": "session-id",
            "target_revision": 4,
            "start_position": 2,
            "prompt_length": 2,
            "prompt_digest": token_digest(ids[:2]),
            "input_ids": ids[2:5],
            "next_token_ids": ids[3:6],
            "present": torch.ones(3, dtype=torch.bool),
            "hidden_states": torch.arange(9 * 3 * 4).reshape(9, 3, 4).bfloat16(),
        }
        kwargs = dict(session="session-id", step=5, rows=3, width=4, min_version=5)
        result = verified_sample(sample, ids, mask, **kwargs)
        self.assertEqual(result["target_version"], 5)
        self.assertEqual(result["input_ids"].tolist(), [[12, 13, 14, 15]])
        self.assertTrue(torch.equal(result["hidden_states"][0, 0], sample["hidden_states"][:, 0].flatten()))
        for wrong in [dict(target_revision=3), dict(prompt_digest="wrong"), dict(next_token_ids=ids[:3])]:
            self.assertIsNone(verified_sample(sample | wrong, ids, mask, **kwargs))
        mask[3] = False
        self.assertIsNone(verified_sample(sample, ids, mask, **kwargs))


if __name__ == "__main__":
    unittest.main()
