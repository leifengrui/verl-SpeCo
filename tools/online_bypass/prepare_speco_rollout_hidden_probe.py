"""Build a mountable MRV2 source override for the rollout hidden probe."""

import argparse
from pathlib import Path
import shutil


ANCHOR = """        sampler_output, num_sampled, num_rejected = self.sample(
            hidden_states, input_batch, grammar_output
        )
"""

HOOK = """
        if _speco_hidden_probe_enabled:
            from vllm.v1.worker.gpu.speco_rollout_hidden_probe import capture

            capture(
                self, input_batch, hidden_states, aux_hidden_states,
                sampler_output.sampled_token_ids, num_sampled, num_rejected,
                finished_req_ids,
            )
"""

ENABLE = """

def _speco_read_hidden_probe_flag():
    import os

    return bool(os.environ.get("SPECO_ROLLOUT_HIDDEN_PROBE_DIR"))


_speco_hidden_probe_enabled = _speco_read_hidden_probe_flag()
"""


def instrument_runner(source):
    if "_speco_hidden_probe_enabled" in source or source.count(ANCHOR) != 1:
        raise ValueError("expected one unpatched MRV2 sampling anchor")
    patched = source.replace(ANCHOR, ANCHOR + HOOK) + ENABLE
    compile(patched, "model_runner.py", "exec")
    return patched


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runner", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    runner = instrument_runner(args.runner.read_text(encoding="utf-8"))
    args.output_dir.mkdir(parents=True, exist_ok=False)
    (args.output_dir / "model_runner.py").write_text(runner, encoding="utf-8")
    shutil.copyfile(
        Path(__file__).with_name("speco_rollout_hidden_probe.py"),
        args.output_dir / "speco_rollout_hidden_probe.py",
    )


if __name__ == "__main__":
    main()
