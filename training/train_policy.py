"""Prepare a portable policy run; training requires explicit --execute."""
import argparse
import json
import os
from pathlib import Path

from common import MODELS, configure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--memory-gib", type=float)
    parser.add_argument("--stop-after-steps", type=int,
                        help="Stop a corpus/robot development run without changing its schedule")
    parser.add_argument("--save-every", type=int, help="Development checkpoint interval")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--check-assets", action="store_true")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if args.execute and "LOCAL_RANK" not in os.environ:
        parser.error("Launch with torchrun, including --standalone --nproc_per_node=1 for one GPU")
    for name in ("batch_size", "max_steps", "memory_gib", "stop_after_steps", "save_every"):
        if getattr(args, name) is not None and getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    os.environ["STARVLA_DISTRIBUTED_BACKEND"] = "ddp"
    cfg = configure(args.model, args.manifest, args.output,
                    batch_size=args.batch_size, max_steps=args.max_steps,
                    memory_gib=args.memory_gib, resume=args.resume,
                    stop_after_steps=args.stop_after_steps, save_every=args.save_every)
    from demottt.config import validate_config
    validate_config(cfg, assets=args.check_assets or args.execute, for_training=True)
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if not args.execute:
        from omegaconf import OmegaConf
        print(json.dumps({
            "model": args.model, "tasks": MODELS[args.model]["tasks"],
            "selected_publication_step": MODELS[args.model]["selected_step"],
            "optimizer_schedule_steps": cfg.trainer.max_train_steps,
            "world_size": world, "batch_per_gpu": cfg.datasets.vla_data.per_device_batch_size,
            "assets_checked": args.check_assets, "training_started": False,
            "config": OmegaConf.to_container(cfg, resolve=True),
        }, indent=2))
        return
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not visible or visible == "-1":
        parser.error("Explicitly set CUDA_VISIBLE_DEVICES to allocated GPUs")
    local_world = int(os.environ.get("LOCAL_WORLD_SIZE", "1"))
    if local_world > len(visible.split(",")):
        parser.error("More local ranks requested than visible allocated devices")
    if args.output.exists():
        parser.error("Choose a new output directory; resume reads a separate source checkpoint")
    # Isolate compiler caches per rank; torchrun owns all child processes.
    cache = args.output.resolve().parent / (args.output.name + "-cache") / os.environ.get("RANK", "0")
    for key, child in (("TRITON_CACHE_DIR", "triton"), ("TORCHINDUCTOR_CACHE_DIR", "inductor")):
        os.environ[key] = str(cache / child)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    from demottt.training.trainer import accelerator, main as train_main
    from omegaconf import OmegaConf
    if accelerator.is_main_process:
        args.output.mkdir(parents=True, exist_ok=False)
        OmegaConf.save(cfg, args.output / "config.yaml", resolve=True)
        OmegaConf.save(cfg, args.output / "launch-config.yaml", resolve=True)
        (args.output / "launch.json").write_text(json.dumps({
            "model": args.model, "world_size": world,
            "batch_per_gpu": cfg.datasets.vla_data.per_device_batch_size,
            "optimizer_schedule_steps": cfg.trainer.max_train_steps,
            "selected_publication_step": MODELS[args.model]["selected_step"],
            "resume_from": str(args.resume) if args.resume else None,
        }, indent=2) + "\n")
    accelerator.wait_for_everyone()
    train_main(cfg)


if __name__ == "__main__":
    main()
