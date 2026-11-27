"""One configuration schema, with explicit scientific-readiness checks."""

from pathlib import Path

from omegaconf import OmegaConf


def load_config(path, overrides=()):
    config = OmegaConf.load(path)
    config = OmegaConf.merge(config, OmegaConf.from_dotlist(list(overrides)))
    validate_config(config)
    return config


def validate_config(config, *, assets=False, for_training=False, for_model=False):
    if config.framework.name != "DemoTTT":
        raise ValueError("framework.name must be DemoTTT; migrate legacy configurations explicitly")
    memory = config.framework.demottt
    if memory.readout_mode != "dynamic_delta":
        raise ValueError("This release's canonical reader is dynamic_delta")
    if int(memory.hidden_size) % int(memory.num_heads):
        raise ValueError("hidden_size must be divisible by num_heads")
    mode = str(memory.get("retrieval_memory_mode", "legacy_phase_bank"))
    if mode not in {"full_reference", "legacy_phase_bank"}:
        raise ValueError(f"Unknown retrieval_memory_mode: {mode}")
    if int(memory.retrieval_phases) <= 0:
        raise ValueError("retrieval_phases (offline encoding chunks) must be positive")
    if mode == "legacy_phase_bank" and int(memory.retrieval_phases) != 4:
        raise ValueError("The historical profile requires four cumulative reference snapshots")
    if int(config.framework.backbone.action_length) != 30:
        raise ValueError("The paper profile requires 30 action steps")
    if memory.execution_training.mode != "tbptt":
        raise ValueError("The canonical training profile requires episode-ordered TBPTT")
    if memory.execution_training.alignment != "endpoint":
        raise ValueError("Execution writers must use endpoint observation/state and preceding executed action")
    if int(config.datasets.vla_data.segment_length) != 8:
        raise ValueError("The canonical training profile requires eight-step segments")
    if bool(config.trainer.is_resume):
        raise ValueError("Exact resume requires trainer.resume_from and ddp_full_state, not the legacy is_resume flag")
    full_state = config.trainer.get("checkpoint_format", "weights_only") == "ddp_full_state"
    resume = config.trainer.get("resume_from")
    if full_state:
        if (int(config.trainer.gradient_accumulation_steps) != 1
                or config.trainer.pretrained_checkpoint or config.trainer.get("continuation_mode")):
            raise ValueError("Full DDP state requires accumulation one and no weights-only continuation")
        keep_last = int(config.trainer.get("checkpoint_keep_last", 0))
        keep_every = int(config.trainer.get("checkpoint_keep_every", 0))
        save_interval = int(config.trainer.save_interval)
        if (keep_last not in (0, 1) or save_interval <= 0
                or (keep_last == 0 and keep_every != 0)
                or (keep_last == 1 and (keep_every <= 0 or keep_every % save_interval))):
            raise ValueError("Full-state retention must be keep-all or latest-full plus aligned milestone weights")
        if (config.datasets.vla_data.dataset_py != "demottt_imitationgame"
                or bool(config.datasets.vla_data.augment)):
            raise ValueError("Full-state data cursors require the deterministic IG data pipeline")
        if for_training:
            import os
            if os.environ.get("STARVLA_DISTRIBUTED_BACKEND") != "ddp":
                raise ValueError("Full-state checkpointing supports DDP, not sharded optimizers")
    if "disable_periodic_probes" in config.trainer:
        if (config.trainer.disable_periodic_probes is not True
                or int(config.trainer.get("fixed_probe_interval", 0)) != 0
                or int(config.trainer.get("fixed_long_probe_interval", 0)) != 0
                or config.trainer.get("cache_fixed_probe_inputs", False) is not False):
            raise ValueError("Fixed/long training probes must remain disabled, without cached probe inputs")
    if resume:
        if not full_state:
            raise ValueError("resume_from requires checkpoint_format=ddp_full_state")
        if assets and not (Path(str(resume)) / "COMPLETE.json").is_file():
            raise FileNotFoundError("Resume requires a completed full-state checkpoint directory")
    from demottt.training.continuation import continuation_step, verify_source_config
    continuing = continuation_step(config)
    if continuing and (assets or for_training):
        verify_source_config(config)
    if not bool(memory.freeze_vlm):
        raise ValueError("The paper requires frozen Qwen visual-language parameters")
    if bool(memory.retrieval_temporal_encoder.trainable):
        raise ValueError("The temporal encoder must remain frozen")
    router = str(config.components.router)
    selector = str(config.components.selector)
    if router not in {"none", "legacy_visual", "goal_router"}:
        raise ValueError(f"Unknown router: {router}")
    if selector not in {"legacy_initial", "refreward", "benchmark_random"}:
        raise ValueError(f"Unknown reference selector: {selector}")
    imitationgame = str(config.datasets.vla_data.dataset_py) == "demottt_imitationgame"
    if imitationgame != (selector == "benchmark_random"):
        raise ValueError("benchmark_random is exclusively the ImitationGame dataset protocol")
    if (mode == "full_reference") != (router == "none"):
        raise ValueError("full_reference requires components.router=none; legacy modes require a router")
    if mode == "full_reference":
        for field in (
            "phase_routing_loss_weight", "consistency_loss_weight",
            "phase_teacher_start_probability", "phase_teacher_end_probability",
        ):
            if float(memory.get(field, 0.0)) != 0.0:
                raise ValueError(f"full_reference requires {field}=0")
    from demottt.training.auxiliaries import validate_auxiliary_contract
    validate_auxiliary_contract(config)
    if (for_training or for_model) and router == "goal_router":
        raise RuntimeError(
            "The complete Method profile is a specification, not a trained integrated release. "
            "The historical Goal Router adapter is not implemented. "
            "The current design uses full_reference with no router; see docs/STATUS.md."
        )
    if selector == "refreward" and (for_training or for_model or assets):
        from demottt.retrieval.selections import require_hash, validate_selections
        spec = config.auxiliaries.refreward
        bound = ("model_manifest_sha256", "dataset_manifest_sha256", "checkpoint_sha256", "catalog_sha256")
        for key in (*bound, "selections_sha256"):
            require_hash(spec.get(key))
        if not spec.get("selections") or not spec.get("catalog"):
            raise ValueError("frozen RefReward selections and paired catalog paths are required")
        if assets:
            import json
            validate_selections(
                json.loads(Path(str(spec.selections)).read_text()),
                expected_sha256=str(spec.selections_sha256),
                expected_bindings={key: str(spec[key]) for key in bound}, expected_role="train",
            )
    online_temporal = memory.retrieval_temporal_encoder.get("mode", "cache") == "online"
    if online_temporal:
        from demottt.data.imitationgame import SAMPLER_HASH
        if not imitationgame or not memory.retrieval_temporal_encoder.enabled:
            raise ValueError("Online temporal encoding requires the explicit ImitationGame profile")
        if memory.retrieval_phase_sampling.sampler_manifest_hash != SAMPLER_HASH:
            raise ValueError("ImitationGame human sampler identity mismatch")
    if for_training and memory.retrieval_temporal_encoder.enabled and not online_temporal:
        if not config.datasets.vla_data.get("retrieval_temporal_cache_path"):
            raise ValueError("Joint semantic-motion training requires a verified temporal cache")
        if not memory.retrieval_phase_sampling.sampler_manifest_hash:
            raise ValueError("A nonempty H-GEC sampler manifest hash is required")
    if assets:
        if imitationgame:
            from demottt.data.imitationgame import ImitationGameDataset, validate_task_inventory
            data = config.datasets.vla_data
            for name, value in {
                "backbone": config.framework.backbone.pretrained,
                "Qwen": config.framework.qwenvl.base_vlm,
                "V-JEPA2 repository": memory.retrieval_temporal_encoder.repository,
                "V-JEPA2 checkpoint": memory.retrieval_temporal_encoder.checkpoint,
            }.items():
                if not value or not Path(str(value)).exists():
                    raise FileNotFoundError(f"Missing {name}: {value}")
            dataset = ImitationGameDataset(
                data.imitationgame_manifest, expected_sha256=data.imitationgame_manifest_sha256,
            )
            selected = data.get("selected_tasks")
            if selected:
                if (
                    not 1 <= len(selected) <= 50 or len(set(selected)) != len(selected)
                    or dataset.manifest["schema"] != "demottt-imitationgame-wo-task-subset-v1"
                    or dataset.manifest.get("selected_tasks") != list(selected)
                ):
                    raise ValueError("Task subset requires distinct tasks and its own explicit subset manifest")
                validate_task_inventory(dataset.manifest, list(selected))
                if not data.get("pad_episode_lanes", False):
                    raise ValueError("The pilot must cover all episode lanes, without tail truncation")
            else:
                if len(dataset.robots) != 10000:
                    raise ValueError("Full-shot requires all 10,000 robot episodes")
                validate_task_inventory(dataset.manifest)
            return config
        required = {
            "backbone": config.framework.backbone.pretrained,
            "Qwen": config.framework.qwenvl.base_vlm,
            "dataset": config.datasets.vla_data.data_root_dir,
            "joint dataset": config.datasets.vla_data.backbone_joint_dataset_path,
            "statistics": config.datasets.vla_data.backbone_statistics_path,
        }
        if selector == "legacy_initial":
            required["retrieval index"] = config.datasets.vla_data.retrieval_index_path
        else:
            required["RefReward selections"] = config.auxiliaries.refreward.selections
            required["RefReward catalog"] = config.auxiliaries.refreward.catalog
        if memory.retrieval_temporal_encoder.enabled:
            required["temporal cache"] = config.datasets.vla_data.retrieval_temporal_cache_path
        for name, value in required.items():
            if not value or not Path(str(value)).exists():
                raise FileNotFoundError(f"Missing {name}: {value!r}; set the corresponding DEMOTTT_* path")
    return config
