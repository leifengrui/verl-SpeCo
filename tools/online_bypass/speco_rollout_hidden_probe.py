"""Bounded, opt-in MRV2 hidden capture for alignment experiments."""

import logging
import os
from pathlib import Path
import threading

import torch


logger = logging.getLogger(__name__)
ENV_DIR = "SPECO_ROLLOUT_HIDDEN_PROBE_DIR"


class Window:
    def __init__(self, start, rows, capacity, layers, token_ids, next_ids):
        self.start = start
        self.rows = rows
        self.capacity = capacity
        device = layers[0].device
        shape = (len(layers), rows + capacity, layers[0].shape[-1])
        self.hidden = torch.empty(shape, device=device, dtype=layers[0].dtype)
        self.token_ids = token_ids.new_empty(rows + capacity)
        self.next_ids = next_ids.new_empty(rows + capacity)
        self.present = torch.zeros(rows + capacity, dtype=torch.bool, device=device)
        self.offsets = torch.arange(capacity, device=device)

    def add(self, positions, sampled, rejected, tokens, next_ids, layers):
        # Each verify row predicts the output at the same offset in sampled IDs.
        # Padding and rejected rows write to distinct slots beyond the export.
        offsets = self.offsets[:positions.numel()]
        relative = positions - self.start
        valid = (
            (relative >= 0)
            & (relative < self.rows)
            & (offsets < positions.numel() - rejected)
            & (offsets < sampled)
            & (next_ids >= 0)
        )
        dst = torch.where(valid, relative, self.rows + offsets)
        self.token_ids.index_copy_(0, dst, tokens)
        self.next_ids.index_copy_(0, dst, next_ids)
        self.present.index_copy_(0, dst, valid)
        for dest, source in zip(self.hidden.unbind(0), layers, strict=True):
            dest.index_copy_(0, dst, source)

    def payload(self):
        return {
            "hidden_states": self.hidden[:, :self.rows],
            "input_ids": self.token_ids[:self.rows],
            "next_token_ids": self.next_ids[:self.rows],
            "present": self.present[:self.rows],
        }


def validate_payload(payload):
    if not bool(payload["present"].all()):
        raise ValueError("selected request did not produce a complete hidden window")
    if not torch.equal(payload["input_ids"][1:], payload["next_token_ids"][:-1]):
        raise ValueError("sampled next tokens do not match subsequent verified inputs")


def _write(path, metadata, payload, *, wait_for_copy=None):
    temporary = path.with_suffix(".tmp")
    try:
        if wait_for_copy is not None:
            wait_for_copy()
        validate_payload(payload)
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        with os.fdopen(os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as out:
            torch.save({**metadata, **payload}, out)
        temporary.replace(path)
        logger.info("SPECO rollout hidden probe wrote %s", path)
    except Exception:
        temporary.unlink(missing_ok=True)
        logger.exception("SPECO rollout hidden probe failed to write %s", path)


class Probe:
    def __init__(self, runner, directory):
        from vllm.distributed import get_tensor_model_parallel_rank

        self.rank = get_tensor_model_parallel_rank()
        self.directory = Path(directory)
        self.rows = int(os.environ.get("SPECO_ROLLOUT_HIDDEN_PROBE_ROWS", "32"))
        self.output_offset = int(os.environ.get("SPECO_ROLLOUT_HIDDEN_PROBE_OFFSET", "16"))
        self.hidden_size = runner.model_config.get_hidden_size()
        self.capacity = runner.num_speculative_steps + 1
        self.request_id = None
        self.window = None
        all_ranks = os.environ.get("SPECO_ROLLOUT_HIDDEN_PROBE_ALL_TP") == "1"
        self.done = self.rank != 0 and not all_ranks
        if not 1 <= self.rows <= 512 or self.output_offset < 1:
            raise ValueError("probe requires 1–512 rows and output offset >= 1")
        if (
            runner.pcp_manager is not None
            or runner.pp_handler is not None
            or runner.adaptive_verification is not None
        ):
            raise ValueError("probe is scoped to TP-only MRV2 without adaptive verification")

    def capture(self, runner, batch, final, aux, sampled_ids, num_sampled, num_rejected, finished):
        if self.request_id in finished:
            self.publish()
            return
        for i, request_id in enumerate(batch.req_ids):
            if self.request_id is not None and self.request_id != request_id:
                continue
            if batch.is_prefilling_np[i]:
                continue
            lo, hi = map(int, batch.query_start_loc_np[i:i + 2])
            count = hi - lo
            if not 0 < count <= self.capacity or count > sampled_ids.shape[-1]:
                continue
            computed = int(batch.num_computed_tokens_np[i])
            state_index = int(batch.idx_mapping_np[i])
            prompt_length = int(runner.req_states.prompt_len.np[state_index])
            start = prompt_length - 1 + self.output_offset
            if self.window is not None and computed >= self.window.start + self.rows:
                self.publish()
                return
            if computed >= start + self.rows or computed + count <= start:
                continue

            layers = (*aux, final) if aux is not None else (final,)
            if self.window is None:
                self.check_layout(layers, batch.num_tokens)
                self.request_id = request_id
                self.window = Window(
                    start, self.rows, self.capacity, layers, batch.input_ids, sampled_ids
                )
                logger.info("SPECO rollout hidden probe started request=%s rank=%s", request_id, self.rank)
            self.window.add(
                batch.positions[lo:hi], num_sampled[i], num_rejected[i],
                batch.input_ids[lo:hi], sampled_ids[i, :count],
                tuple(layer[lo:hi] for layer in layers),
            )
            return

    def check_layout(self, layers, num_tokens):
        if len(layers) != 9 or any(
            layer.ndim != 2
            or layer.shape[0] < num_tokens
            or layer.shape[1] != self.hidden_size
            or layer.device != layers[0].device
            or layer.dtype != layers[0].dtype
            for layer in layers
        ):
            shapes = [tuple(layer.shape) for layer in layers]
            raise ValueError(f"expected 8 full-width aux tensors plus final; got {shapes}")

    def publish(self):
        self.done = True
        if self.window is None:
            return
        window = self.window
        self.window = None
        path = self.directory / f"rollout-hidden-{os.getpid()}-tp{self.rank}.pt"
        metadata = {
            "request_id": self.request_id,
            "tp_rank": self.rank,
            "start_position": window.start,
        }
        return publish_window(window, path, metadata)


def _pinned_payload(payload):
    return {
        name: torch.empty(tensor.shape, dtype=tensor.dtype, device="cpu", pin_memory=True)
        for name, tensor in payload.items()
    }


def _copy_payload(payload, host):
    for name, source in payload.items():
        if name == "hidden_states":
            for dst_layer, src_layer in zip(host[name].unbind(), source.unbind(), strict=True):
                dst_layer.copy_(src_layer, non_blocking=True)
        else:
            host[name].copy_(source, non_blocking=True)


def publish_window(window, path, metadata):
    """Transfer the fixed probe's single window and return its writer."""
    payload = window.payload()
    device = window.hidden.device
    device_module = torch.get_device_module(device)
    stream = device_module.Stream()
    ready = device_module.Event()
    host = _pinned_payload(payload)
    stream.wait_stream(device_module.current_stream())
    with device_module.stream(stream):
        for source in payload.values():
            source.record_stream(stream)
        _copy_payload(payload, host)
        ready.record()

    def wait():
        with device_module.device(device):
            ready.synchronize()

    writer = threading.Thread(
        target=_write,
        args=(path, metadata, host),
        kwargs={"wait_for_copy": wait},
        daemon=True,
    )
    writer.start()
    return writer


class WindowExporter:
    """One reusable D2H slot owned by a rollout worker."""

    def __init__(self, window):
        self.device = window.hidden.device
        self.device_module = torch.get_device_module(self.device)
        with self.device_module.device(self.device):
            self.copy_stream = self.device_module.Stream()
            self.source_ready = self.device_module.Event()
            self.copy_done = self.device_module.Event()
        self.host = _pinned_payload(window.payload())
        self.writer = None
        self.failed = False
        self._inflight_window = None

    @property
    def busy(self):
        return self.writer is not None and self.writer.is_alive()

    def publish(self, window, path, metadata):
        if self.failed or self.busy:
            return None
        payload = window.payload()
        if window.hidden.device != self.device or any(
            source.shape != self.host[name].shape or source.dtype != self.host[name].dtype
            for name, source in payload.items()
        ):
            raise ValueError("Rollout hidden window does not match the copy slot")

        # The owned staging tensors must stay alive until the copy completes.
        self._inflight_window = window
        try:
            with self.device_module.device(self.device):
                self.source_ready.record(self.device_module.current_stream())
                self.copy_stream.wait_event(self.source_ready)
                with self.device_module.stream(self.copy_stream):
                    _copy_payload(payload, self.host)
                    self.copy_done.record(self.copy_stream)
            self.writer = threading.Thread(
                target=self._finish,
                args=(path, metadata),
                daemon=True,
            )
            self.writer.start()
        except Exception:
            self.failed = True
            logger.exception("Disabled rollout hidden export after D2H submission failed")
            return None
        return self.writer

    def _finish(self, path, metadata):
        try:
            with self.device_module.device(self.device):
                self.copy_done.synchronize()
        except Exception:
            # Preserve the slot when the runtime cannot confirm completion.
            self.failed = True
            logger.exception("Disabled rollout hidden export after D2H synchronization failed")
            return
        self._inflight_window = None
        _write(path, metadata, self.host)


def capture(runner, batch, final, aux, sampled_ids, num_sampled, num_rejected, finished):
    """Run the one-window probe without making successful export a generation requirement."""
    state = getattr(runner, "_speco_rollout_hidden_probe", None)
    if state is False or (state is not None and state.done):
        return
    try:
        if state is None:
            state = Probe(runner, os.environ[ENV_DIR])
            runner._speco_rollout_hidden_probe = state
        if not state.done:
            state.capture(runner, batch, final, aux, sampled_ids, num_sampled, num_rejected, finished)
    except Exception:
        runner._speco_rollout_hidden_probe = False
        logger.exception("Disabling SPECO rollout hidden probe on this worker")


def main():
    import argparse
    import json

    parser = argparse.ArgumentParser(description="Check rollout hidden windows against committed token IDs")
    parser.add_argument("--tokens", required=True, type=Path, help="JSON array of prompt + committed output token IDs")
    parser.add_argument("windows", nargs="+", type=Path, help="Window files for the same request and position")
    args = parser.parse_args()
    committed = torch.tensor(json.loads(args.tokens.read_text(encoding="utf-8")), dtype=torch.int64)
    reference = None
    for path in args.windows:
        payload = torch.load(path, weights_only=True, map_location="cpu")
        validate_payload(payload)
        start = payload["start_position"]
        size = payload["input_ids"].numel()
        if not torch.equal(payload["input_ids"], committed[start:start + size]):
            raise ValueError(f"{path}: input rows differ from the committed request")
        if not torch.equal(payload["next_token_ids"], committed[start + 1:start + size + 1]):
            raise ValueError(f"{path}: labels differ from the committed request")
        if reference is not None:
            for name in ("request_id", "start_position"):
                if payload[name] != reference[name]:
                    raise ValueError(f"{path}: {name} differs from the first window")
            if not torch.equal(payload["hidden_states"], reference["hidden_states"]):
                raise ValueError(f"{path}: hidden differs from the first TP rank")
        reference = payload
        print(f"OK {path}: rows={size} shape={tuple(payload['hidden_states'].shape)}")


if __name__ == "__main__":
    main()
