"""Stage the MRV2 rollout-window producer in a job's private runtime copies.

Run this module with --vllm, --verl, and --uni-agent pointing to their Python
package directories. Put the same SPECO checkout on the trainer and rollout
workers' import paths. Set SPECO_ONLINE_ROLLOUT_HIDDEN_DIR to a job-scoped path
visible to the producer and trainer, including across nodes.

Enable collect_hidden_states_from_rollout and disable actor hidden collection.
Use V1 colocate_async with parameter_sync_step=1, DSpark block size 16,
training_interval_steps=2, collect_interval_steps=1, sample_last_n_steps=1,
and use_data_buffer=true. Set rollout_windows_per_replica to control the
two-step per-replica quota. The MRV2 producer expects five auxiliary layers
and the final hidden layer.
"""

import argparse
from pathlib import Path

ANCHOR = """        sampler_output, num_sampled, num_rejected = self.sample(
            hidden_states, input_batch, grammar_output
        )
"""


def edit(path, changes):
    source = path.read_text(encoding="utf-8")
    for old, new in changes:
        if source.count(old) != 1:
            raise ValueError(f"{path}: expected one source anchor {old.strip()!r}")
        source = source.replace(old, new)
    compile(source, str(path), "exec")
    return source


def prepare(vllm, verl, uni_agent):
    probe_flag = '_speco_capture_online = bool(__import__("os").environ.get("SPECO_ONLINE_ROLLOUT_HIDDEN_DIR"))\n'
    hook = "from verl_speco.trainer.v1.rollout_hidden_collect import call as _capture_hidden\n"
    runner = vllm / "v1/worker/gpu/model_runner.py"
    server = verl / "workers/rollout/vllm_rollout/vllm_async_server.py"
    session = uni_agent / "gateway/session/session.py"

    runner_source = (
        edit(
            runner,
            [
                (
                    ANCHOR,
                    ANCHOR
                    + "        if _speco_capture_online:\n            "
                    + hook
                    + '            _capture_hidden(self, "run", input_batch, hidden_states, aux_hidden_states,\n'
                    "                            sampler_output.sampled_token_ids, num_sampled, num_rejected,\n"
                    '                            getattr(self, "_speco_online_draft_revision", 0))\n',
                ),
                (
                    "            sampling_params = new_req_data.sampling_params\n",
                    "            sampling_params = new_req_data.sampling_params\n"
                    "            if _speco_capture_online:\n                "
                    + hook
                    + '                _capture_hidden(self, "register", new_req_data)\n',
                ),
                (
                    "    def _remove_request(self, req_id: str) -> bool:\n",
                    "    def _remove_request(self, req_id: str) -> bool:\n"
                    "        if _speco_capture_online:\n            "
                    + hook
                    + '            _capture_hidden(self, "forget", req_id)\n',
                ),
            ],
        )
        + "\n"
        + probe_flag
    )
    compile(runner_source, str(runner), "exec")

    writes = {
        runner: runner_source,
        server: edit(
            server,
            [
                (
                    "        rejected = await self._park_until_admitted(request_id)\n        if rejected is not None:\n            return rejected\n",
                    "        rejected = await self._park_until_admitted(request_id)\n        if rejected is not None:\n            return rejected\n"
                    '        if __import__("os").environ.get("SPECO_ONLINE_ROLLOUT_HIDDEN_DIR"):\n'
                    "            extra = dict(sampling_params.extra_args or {})\n"
                    '            session_id = extra.pop("speco_online_rollout_session", None)\n'
                    "            if session_id is not None:\n"
                    '                extra["speco_online_rollout_hidden"] = (session_id, self.global_steps)\n'
                    "                sampling_params.extra_args = extra\n",
                )
            ],
        ),
        session: edit(
            session,
            [
                (
                    "                output = await backend.generate(\n"
                    "                    request_id=self.handle.session_id,\n"
                    "                    prompt_ids=encoded.context_ids,\n"
                    "                    sampling_params=encoded.sampling_params,\n",
                    "                sampling_params = encoded.sampling_params\n"
                    '                if __import__("os").environ.get("SPECO_ONLINE_ROLLOUT_HIDDEN_DIR"):\n'
                    "                    sampling_params = dict(sampling_params)\n"
                    '                    extra = dict(sampling_params.get("extra_args") or {})\n'
                    '                    extra["speco_online_rollout_session"] = self.handle.session_id\n'
                    '                    sampling_params["extra_args"] = extra\n'
                    "                output = await backend.generate(\n"
                    "                    request_id=self.handle.session_id,\n"
                    "                    prompt_ids=encoded.context_ids,\n"
                    "                    sampling_params=sampling_params,\n",
                ),
                (
                    "        trajectory_extra_fields: dict[str, Any] = {}\n",
                    "        trajectory_extra_fields: dict[str, Any] = {}\n"
                    '        if __import__("os").environ.get("SPECO_ONLINE_ROLLOUT_HIDDEN_DIR"):\n'
                    '            trajectory_extra_fields["_speco_rollout_hidden_session"] = self.handle.session_id\n',
                ),
            ],
        ),
    }
    for path, source in writes.items():
        path.write_text(source, encoding="utf-8", newline="\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("vllm", "verl", "uni-agent"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    prepare(args.vllm, args.verl, args.uni_agent)


if __name__ == "__main__":
    main()
