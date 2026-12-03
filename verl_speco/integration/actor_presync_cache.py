"""Release idle NPU allocator blocks before an Actor's synchronous grad reduce."""

import logging
from functools import wraps


logger = logging.getLogger(__name__)


def _log_memory(npu, phase, rank):
    try:
        free, total = npu.mem_get_info()
        allocated = npu.memory_allocated()
        reserved = npu.memory_reserved()
    except RuntimeError:
        logger.warning(
            "SPECO_ACTOR_PRESYNC phase=%s rank=%s query_failed",
            phase,
            rank,
            exc_info=True,
        )
        return
    logger.warning(
        "SPECO_ACTOR_PRESYNC phase=%s rank=%s free_bytes=%s total_bytes=%s allocated_bytes=%s reserved_bytes=%s",
        phase,
        rank,
        free,
        total,
        allocated,
        reserved,
    )


def _with_cache_trim(finalize, npu, rank):
    @wraps(finalize)
    def finalize_after_trim(*args, **kwargs):
        _log_memory(npu, "before", rank)
        npu.empty_cache()
        _log_memory(npu, "after", rank)
        return finalize(*args, **kwargs)

    finalize_after_trim._speco_actor_presync_cache_trim = True
    return finalize_after_trim


def install_actor_presync_cache_trim(worker):
    """Wrap the callbacks installed by Megatron on this worker's Actor only."""
    actor = getattr(worker, "actor", None)
    if actor is None:
        return

    import torch
    from megatron.core.utils import get_model_config

    npu = getattr(torch, "npu", None)
    if npu is None or not npu.is_available():
        raise RuntimeError("SPECO Actor presync cache trim requires an NPU")

    chunks = getattr(actor.engine, "module", ())
    if not chunks:
        raise RuntimeError(
            "SPECO Actor presync cache trim requires Megatron model chunks"
        )
    rank = getattr(worker, "rank", -1)
    for chunk in chunks:
        if (
            getattr(getattr(chunk, "ddp_config", None), "overlap_grad_reduce", None)
            is not False
        ):
            raise RuntimeError(
                "SPECO Actor presync cache trim requires overlap_grad_reduce=False"
            )
        config = get_model_config(chunk)
        finalize = getattr(config, "finalize_model_grads_func", None)
        if not callable(finalize):
            raise RuntimeError("Missing Megatron Actor finalize_model_grads_func")
        if not getattr(finalize, "_speco_actor_presync_cache_trim", False):
            config.finalize_model_grads_func = _with_cache_trim(finalize, npu, rank)
