"""Command-line entry point for Step 1 development checks."""

import argparse
from datetime import datetime, timezone
from importlib import import_module
from pathlib import Path
import platform
import subprocess
import sys
import tempfile

ACTIVE_MODES = ("check", "inspect-data", "inspect-model", "smoke-test")
LATER_MODES = ("centralized", "federated", "experiment", "compare")
DEPENDENCIES = ("torch", "torchvision", "numpy", "pandas", "matplotlib", "yaml", "pytest")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="JC4001 Federated Learning on MNIST")
    parser.add_argument("--mode", default="check", choices=ACTIVE_MODES + LATER_MODES)
    parser.add_argument("--config", type=Path, help="Experiment YAML overlay")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--num-clients", type=int)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--download", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--log-level", choices=("DEBUG", "INFO", "WARNING", "ERROR"), default="INFO")
    return parser.parse_args(argv)


def _overrides(args):
    overrides = {}
    for section, key, value in (
        ("project", "seed", args.seed),
        ("project", "device", args.device),
        ("data", "root", str(args.data_root) if args.data_root is not None else None),
        ("data", "download", args.download),
        ("training", "batch_size", args.batch_size),
        ("federated", "num_clients", args.num_clients),
        ("output", "root", str(args.output_root) if args.output_root is not None else None),
    ):
        if value is not None:
            overrides.setdefault(section, {})[key] = value
    return overrides


def _git_commit(root):
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, timeout=3,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return result.stdout.strip() if result.returncode == 0 else None


def _execute(args, config, device, run_dir, logger):
    import torch

    from src.utils.config import project_path
    from src.utils.verification import check_checkpoint, check_dataset, check_model

    details = {}
    if args.mode == "check":
        for dependency in DEPENDENCIES:
            module = import_module(dependency)
            details[dependency] = module.__version__
        data_root = project_path(config["data"]["root"])
        if config["data"]["download"]:
            data_root.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryFile(dir=data_root):
                pass
        elif not data_root.is_dir():
            raise ValueError(f"Data directory does not exist: {data_root}")
        details.update(data_root=str(data_root), output_root=str(run_dir.parent.parent),
                       cuda_available=torch.cuda.is_available())
        logger.info("Environment check PASS: %s", details)
        logger.info("Available modes: %s", ", ".join(ACTIVE_MODES))
    else:
        batch = None
        if args.mode in ("inspect-data", "smoke-test"):
            details["data"], batch = check_dataset(config)
            logger.info("Dataset validation PASS: %s", details["data"])
        if args.mode in ("inspect-model", "smoke-test"):
            details["model"], model = check_model(config, device, batch)
            logger.info("Forward pass PASS: %s", details["model"])
            if args.mode == "smoke-test":
                if config["output"]["save_checkpoint"]:
                    check_checkpoint(run_dir / "smoke_checkpoint.pt", model, config)
                else:
                    with tempfile.TemporaryDirectory(dir=run_dir) as temporary:
                        check_checkpoint(Path(temporary) / "checkpoint.pt", model, config)
                logger.info("Checkpoint round-trip PASS")
    return details


def main(argv=None):
    args = parse_args(argv)
    if args.mode in LATER_MODES:
        print(f"TODO: {args.mode} is planned for a later development step.", file=sys.stderr)
        return 2

    logger = None
    try:
        import torch

        from src.utils.config import PROJECT_ROOT, load_config, project_path
        from src.utils.device import resolve_device
        from src.utils.logger import configure_logging
        from src.utils.seed import set_seed
        from src.utils.storage import create_run_directory, save_config, save_json

        config = load_config(args.config, _overrides(args))
        output = config["output"]
        seed = config["project"]["seed"]
        device = resolve_device(config["project"]["device"])
        set_seed(seed)
        run_dir = create_run_directory(project_path(output["root"]), args.mode, seed)
        logger = configure_logging(run_dir / "run.log" if output["save_logs"] else None, args.log_level)
        metadata = {
            "run_id": run_dir.name,
            "mode": args.mode,
            "started_at": datetime.now(timezone.utc).isoformat(),
            "python": platform.python_version(),
            "pytorch": torch.__version__,
            "seed": seed,
            "device": str(device),
            "git_commit": _git_commit(PROJECT_ROOT),
        }
        logger.info("JC4001 Federated Learning on MNIST | Python %s | Device %s",
                    metadata["python"], device)
        try:
            if output["save_config"]:
                save_config(run_dir / "config.yaml", config)
            details = _execute(args, config, device, run_dir, logger)
            if output["save_metrics"]:
                save_json(run_dir / "verification.json", details)
        except Exception as exc:
            save_json(run_dir / "metadata.json", {**metadata, "status": "failed", "error": str(exc)})
            raise
        save_json(run_dir / "metadata.json", {**metadata, "status": "passed"})
        logger.info("%s PASS | Results: %s", args.mode, run_dir)
    except Exception as exc:
        if logger is not None:
            logger.error("%s FAIL: %s", args.mode, exc, exc_info=args.log_level == "DEBUG")
        else:
            print(f"{args.mode} FAIL: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
