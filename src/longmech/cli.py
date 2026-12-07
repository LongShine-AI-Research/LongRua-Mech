"""Host CLI for device sessions and offline evaluation reports."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from importlib import import_module
from pathlib import Path

from .agent.config import REASONING_EFFORTS, RUNTIMES, AgentConfig


def _agent_arguments(command: argparse.ArgumentParser) -> None:
    command.add_argument("--deploy", type=Path, help="deployment YAML used by the policy server")
    command.add_argument("--runtime", choices=RUNTIMES)
    command.add_argument("--model")
    command.add_argument("--reasoning-effort", choices=REASONING_EFFORTS)
    command.add_argument("--max-turns", type=int)
    command.add_argument("--budget-s", type=float)
    command.add_argument("--images", choices=("always", "none", "on-demand"))
    command.add_argument("--feedback", choices=("pure", "state"))
    command.add_argument("--builtin-spine", action=argparse.BooleanOptionalAction)
    command.add_argument("--host-guards", action=argparse.BooleanOptionalAction)


def _config(args: argparse.Namespace) -> AgentConfig:
    deployment = {}
    if args.deploy is not None:
        import yaml

        deployment = yaml.safe_load(args.deploy.read_text(encoding="utf-8"))
        if not isinstance(deployment, dict):
            raise ValueError("deployment YAML must contain a mapping")
    overrides = {key: value for key, value in vars(args).items()
                 if key in AgentConfig.__dataclass_fields__ and value is not None}
    return AgentConfig.from_deployment(deployment | overrides)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="longmech", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    config = commands.add_parser("config", help="print the effective agent configuration")
    run = commands.add_parser("run", help="run one episode against a host device factory")
    run.add_argument("device", help="trusted Device factory, in package.module:function form")
    for command in (config, run):
        _agent_arguments(command)
    metrics = commands.add_parser("metrics", help="summarize evaluator episode records")
    metrics.add_argument("path", type=Path)
    compare = commands.add_parser("compare", help="compare paired evaluation runs")
    compare.add_argument("left", type=Path)
    compare.add_argument("right", type=Path)
    compare.add_argument("--samples", type=int, default=10_000)
    args = parser.parse_args(argv)
    exit_code = 0

    if args.command == "config":
        report = asdict(_config(args))
    elif args.command == "run":
        from .protocol.robodojo.native import NativeBackend
        from .protocol.robodojo.xpolicylab_robodojo_rgb import make_segmenter
        from .runtime.engine import EpisodeEngine

        module, sep, factory = args.device.partition(":")
        if not sep or not module or not factory:
            parser.error("device must be package.module:function")
        config = _config(args)
        device = getattr(import_module(module), factory)()
        result = EpisodeEngine(config).run(NativeBackend(device, make_segmenter()))
        report = asdict(result)
        exit_code = int(result.reason == "provider_error")
    else:
        from .evaluation import compare_runs, load_metrics_file, summarize

        if args.command == "metrics":
            report = summarize(load_metrics_file(args.path))
        else:
            report = compare_runs(
                load_metrics_file(args.left), load_metrics_file(args.right), samples=args.samples,
            )
    print(json.dumps(report, indent=2, allow_nan=False))
    return exit_code
