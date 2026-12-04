"""Install the online rollout-hidden integration in isolated package copies."""

import argparse
from pathlib import Path
import shutil

from prepare_speco_rollout_hidden_probe import ANCHOR


def edit(path, changes):
    source = path.read_text(encoding="utf-8")
    for old, new in changes:
        if source.count(old) != 1:
            raise ValueError(f"{path}: expected one source anchor {old.strip()!r}")
        source = source.replace(old, new)
    if path.suffix == ".py":
        compile(source, str(path), "exec")
    return source


def prepare(vllm, verl, uni_agent, speco):
    probe_flag = '_speco_capture_online = bool(__import__("os").environ.get("SPECO_ONLINE_ROLLOUT_HIDDEN_DIR"))\n'
    hook = 'from vllm.v1.worker.gpu.speco_rollout_hidden_collect import call as _capture_hidden\n'
    runner_dir = vllm / "v1/worker/gpu"
    runner = runner_dir / "model_runner.py"
    server = verl / "workers/rollout/vllm_rollout/vllm_async_server.py"
    session = uni_agent / "gateway/session/session.py"
    trainer = speco / "trainer"
    source_types = trainer / "scheduler/schedule_types.py"
    runtime = trainer / "speco_ray_trainer.py"
    mixin = trainer / "v1/speco_mixin.py"

    runner_source = edit(runner, [
        (ANCHOR, ANCHOR + '        if _speco_capture_online:\n            ' + hook
            + '            _capture_hidden(self, "run", input_batch, hidden_states, aux_hidden_states,\n'
              '                            sampler_output.sampled_token_ids, num_sampled, num_rejected,\n'
              '                            getattr(self, "_speco_online_draft_revision", 0))\n'),
        ('            sampling_params = new_req_data.sampling_params\n',
         '            sampling_params = new_req_data.sampling_params\n'
         '            if _speco_capture_online:\n                ' + hook
         + '                _capture_hidden(self, "register", new_req_data)\n'),
        ('    def _remove_request(self, req_id: str) -> bool:\n',
         '    def _remove_request(self, req_id: str) -> bool:\n'
         '        if _speco_capture_online:\n            ' + hook
         + '            _capture_hidden(self, "forget", req_id)\n'),
    ]) + '\n' + probe_flag
    compile(runner_source, str(runner), "exec")

    support = Path(__file__).parent
    old_source = '                "collect_hidden_states_from_sgl"\n                if source is DrafterCollectionSource.SGLANG\n                else "collect_hidden_states_from_old_logprob",'
    new_source = '                {DrafterCollectionSource.SGLANG: "collect_hidden_states_from_sgl",\n'
    new_source += '                 DrafterCollectionSource.ROLLOUT: "collect_hidden_states_from_rollout"}.get(\n'
    new_source += '                    source, "collect_hidden_states_from_old_logprob"),'

    old_check = '        if not bool(training.get("collect_hidden_states_from_old_logprob", False)):'
    rollout_check = '''        if training.get("collect_hidden_states_from_rollout", False):
            import os

            rollout = config.actor_rollout_ref.rollout
            if (
                str(rollout.get("name", "")).lower() != "vllm"
                or str(drafter.get("speculative_algorithm", "")).upper() != "DSPARK"
                or config.trainer.v1.get("trainer_mode") != "colocate_async"
                or int(config.trainer.v1.get("colocate_async", {}).get("parameter_sync_step", 1)) != 1
                or not bool(rollout.get("calculate_log_probs", False))
                or not bool(training.get("use_data_buffer", False))
                or training.get("use_logits", False)
                or training.get("collect_hidden_states_from_old_logprob", False)
                or int(training.get("hidden_state_window_tokens_per_sample", 0)) != 512
                or not config.algorithm.rollout_correction.get("bypass_mode", False)
                or not os.environ.get("SPECO_ONLINE_ROLLOUT_HIDDEN_DIR")
            ):
                raise ValueError("Rollout hidden requires online colocate_async DSpark, 512 rows, bypass, and its capture spool")
            return
'''

    writes = {
        runner: runner_source,
        server: edit(server, [(
            '        rejected = await self._park_until_admitted(request_id)\n        if rejected is not None:\n            return rejected\n',
            '        rejected = await self._park_until_admitted(request_id)\n        if rejected is not None:\n            return rejected\n'
            '        if __import__("os").environ.get("SPECO_ONLINE_ROLLOUT_HIDDEN_DIR"):\n'
            '            extra = dict(sampling_params.extra_args or {})\n'
            '            session_id = extra.pop("speco_online_rollout_session", None)\n'
            '            if session_id is not None:\n'
            '                extra["speco_online_rollout_hidden"] = (session_id, self.global_steps)\n'
            '                sampling_params.extra_args = extra\n',
        )]),
        session: edit(session, [(
            '                output = await backend.generate(\n'
            '                    request_id=self.handle.session_id,\n'
            '                    prompt_ids=encoded.context_ids,\n'
            '                    sampling_params=encoded.sampling_params,\n',
            '                sampling_params = encoded.sampling_params\n'
            '                if __import__("os").environ.get("SPECO_ONLINE_ROLLOUT_HIDDEN_DIR"):\n'
            '                    sampling_params = dict(sampling_params)\n'
            '                    extra = dict(sampling_params.get("extra_args") or {})\n'
            '                    extra["speco_online_rollout_session"] = self.handle.session_id\n'
            '                    sampling_params["extra_args"] = extra\n'
            '                output = await backend.generate(\n'
            '                    request_id=self.handle.session_id,\n'
            '                    prompt_ids=encoded.context_ids,\n'
            '                    sampling_params=sampling_params,\n',
        ), (
            '        trajectory_extra_fields: dict[str, Any] = {}\n',
            '        trajectory_extra_fields: dict[str, Any] = {}\n'
            '        if __import__("os").environ.get("SPECO_ONLINE_ROLLOUT_HIDDEN_DIR"):\n'
            '            trajectory_extra_fields["_speco_rollout_hidden_session"] = self.handle.session_id\n',
        )]),
        source_types: edit(source_types, [
            ('    OLD_LOGPROB = "oldlogprob"\n', '    OLD_LOGPROB = "oldlogprob"\n    ROLLOUT = "rollout"\n'),
            ('            DrafterCollectionSource.OLD_LOGPROB: 2,\n',
             '            DrafterCollectionSource.OLD_LOGPROB: 2,\n            DrafterCollectionSource.ROLLOUT: 4,\n'),
        ]),
        trainer / "scheduler/collection_adapter.py": edit(
            trainer / "scheduler/collection_adapter.py", []
        ) + '\n\nclass RolloutCollectionAdapter(OldLogProbCollectionAdapter):\n    source = DrafterCollectionSource.ROLLOUT\n',
        trainer / "scheduler/drafter_scheduler.py": edit(trainer / "scheduler/drafter_scheduler.py", [
            ('    OldLogProbCollectionAdapter,\n', '    OldLogProbCollectionAdapter,\n    RolloutCollectionAdapter,\n'),
            ('            DrafterCollectionSource.OLD_LOGPROB: OldLogProbCollectionAdapter(),\n',
             '            DrafterCollectionSource.OLD_LOGPROB: OldLogProbCollectionAdapter(),\n'
             '            DrafterCollectionSource.ROLLOUT: RolloutCollectionAdapter(),\n'),
        ]),
        runtime: edit(runtime, [
            (old_source, new_source),
            ('            and self._speco_has_collected_drafter_samples_this_step()\n'
             '            and self._speco_last_collected_step == int(self.global_steps)\n',
             '            and (self._speco_drafter_training_config().get("collect_hidden_states_from_rollout", False)\n'
             '                 or (self._speco_has_collected_drafter_samples_this_step()\n'
             '                     and self._speco_last_collected_step == int(self.global_steps)))\n'),
        ]),
        speco / "integration/vllm_runtime.py": edit(speco / "integration/vllm_runtime.py", [(
            '        logger.warning(\n            "SPECO committed online drafter revision=%d loaded_params=%d",',
            '        runner = getattr(self, "model_runner", None)\n'
            '        if runner is not None:\n'
            '            runner._speco_online_draft_revision = self._speco_draft_runtime_revision\n'
            '        logger.warning(\n            "SPECO committed online drafter revision=%d loaded_params=%d",',
        )]),
        trainer / "data_buffer.py": edit(trainer / "data_buffer.py", [(
            '        and training.get("collect_hidden_states_from_old_logprob", False)\n',
            '        and (training.get("collect_hidden_states_from_old_logprob", False)\n'
            '             or training.get("collect_hidden_states_from_rollout", False))\n',
        ), (
            '    def add_batch(self, batch: dict[str, Any]) -> bool:\n',
            '    def add_batch(self, batch: dict[str, Any], *, source_step: int | None = None) -> bool:\n',
        ), (
            '        batch["step"] = self._current_step\n',
            '        batch["step"] = self._current_step if source_step is None else source_step\n',
        )]),
        trainer / "base_trainer.py": edit(trainer / "base_trainer.py", [(
            '            collect_hidden_states_from_sgl or collect_hidden_states_from_old_logprob\n',
            '            collect_hidden_states_from_sgl or collect_hidden_states_from_old_logprob\n'
            '            or training_cfg.get("collect_hidden_states_from_rollout", False)\n',
        ), (
            '            data_item["target_version"] = int(self.current_rl_step)\n'
            '            if self.use_data_buffer:\n'
            '                added = self.data_buffer.add_batch(data_item)\n',
            '            source_step = None\n'
            '            if self.config.rollout.drafter.training.get("collect_hidden_states_from_rollout", False):\n'
            '                source_step = _batch_item_int(batch.get("target_version"), i)\n'
            '                if source_step is None or not max(1, self.current_rl_step - self.dspark_history_window) <= source_step <= self.current_rl_step:\n'
            '                    continue\n'
            '            data_item["target_version"] = int(self.current_rl_step) if source_step is None else source_step\n'
            '            if self.use_data_buffer:\n'
            '                added = self.data_buffer.add_batch(data_item, source_step=source_step)\n',
        ), (
            '        # A Sync training RPC holds references until it returns.\n',
            '        if self.config.rollout.drafter.training.get("collect_hidden_states_from_rollout", False):\n'
            '            current = int(self.current_rl_step if keep_version is None else keep_version)\n'
            '            oldest = max(1, current - self.dspark_history_window)\n'
            '            versions = {v for v in self._target_lm_head_snapshots if oldest <= v <= current}\n'
            '        # A Sync training RPC holds references until it returns.\n',
        )]),
        speco / "workers/speco_worker.py": edit(speco / "workers/speco_worker.py", [(
            '                "source_replica_rank",\n                "_speco_global_sample_id",\n',
            '                "source_replica_rank",\n                "target_version",\n                "_speco_global_sample_id",\n',
        )]),
        mixin: edit(mixin, [
            (old_check, rollout_check + old_check),
            ('        result.meta_info["speco_v1_padding_rows"] = sum(padding)\n        for key in (\n',
             '        result.meta_info["speco_v1_padding_rows"] = sum(padding)\n        for key in (\n'
             '            "_speco_rollout_hidden_session",\n'),
            ('        if not self._speco_oldlogprob_collection_enabled():\n',
             '        if self._speco_online_enabled_from_config(self.config) and self._speco_drafter_training_config().get("collect_hidden_states_from_rollout", False):\n'
             '            from verl_speco.trainer.v1.online_rollout_ingest import collect_rollout_hidden\n\n'
             '            if int(getattr(self, "local_trigger_step", 0)) == 0:\n'
             '                collect_rollout_hidden(self, batch, metrics)\n'
             '            return super()._compute_old_log_prob(batch, metrics)\n'
             '        if not self._speco_oldlogprob_collection_enabled():\n'),
        ]),
        speco / "config/speco_base.yaml": edit(speco / "config/speco_base.yaml", [(
            '        collect_hidden_states_from_old_logprob: false\n',
            '        collect_hidden_states_from_old_logprob: false\n        collect_hidden_states_from_rollout: false\n',
        )]),
    }
    # Same-revision windows are assigned to the pre-update head by the existing
    # collector. All matching happens before submitting sample refs to workers.
    for path, source in writes.items():
        if path.suffix == ".py":
            compile(source, str(path), "exec")
        path.write_text(source, encoding="utf-8")
    for module in ('speco_rollout_hidden_probe.py', 'speco_rollout_hidden_collect.py', 'speco_rollout_hidden_sample.py'):
        shutil.copyfile(support / module, runner_dir / module)
    shutil.copyfile(support / 'speco_rollout_hidden_sample.py', trainer / 'v1/rollout_hidden_sample.py')
    shutil.copyfile(support / 'speco_online_rollout_ingest.py', trainer / 'v1/online_rollout_ingest.py')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for label in ('vllm', 'verl', 'uni-agent', 'speco'):
        parser.add_argument('--' + label, type=Path, required=True)
    args = parser.parse_args()
    prepare(args.vllm, args.verl, args.uni_agent, args.speco)


if __name__ == '__main__':
    main()
