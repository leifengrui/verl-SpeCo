"""Bounded device capture buffers and host copies for rollout windows."""

import logging
import threading

import torch

logger = logging.getLogger(__name__)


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
        offsets = self.offsets[: positions.numel()]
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
            "hidden_states": self.hidden[:, : self.rows],
            "input_ids": self.token_ids[: self.rows],
            "next_token_ids": self.next_ids[: self.rows],
            "present": self.present[: self.rows],
        }


def _pinned_payload(payload):
    return {
        name: torch.empty(
            tensor.shape, dtype=tensor.dtype, device="cpu", pin_memory=True
        )
        for name, tensor in payload.items()
    }


def _copy_payload(payload, host):
    for name, source in payload.items():
        if name == "hidden_states":
            for dst_layer, src_layer in zip(
                host[name].unbind(), source.unbind(), strict=True
            ):
                dst_layer.copy_(src_layer, non_blocking=True)
        else:
            host[name].copy_(source, non_blocking=True)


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
            source.shape != self.host[name].shape
            or source.dtype != self.host[name].dtype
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
            logger.exception(
                "Disabled rollout hidden export after D2H submission failed"
            )
            return None
        return self.writer
