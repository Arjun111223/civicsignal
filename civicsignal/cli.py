# -*- coding: utf-8 -*-
"""Command line interface.

::

    python -m civicsignal generate    # write a labelled multilingual corpus
    python -m civicsignal run         # discover problems, write briefs + dashboard
    python -m civicsignal experiment  # the full research evaluation + figures
    python -m civicsignal all         # everything, in order
    python -m civicsignal info        # what this installation can actually do
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import List, Optional

from .config import PipelineConfig


def _configure_console() -> None:
    """Make Devanagari safe to print on a Windows console."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
        except Exception:
            pass


def _configure_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.INFO if verbose else logging.WARNING,
        format="%(asctime)s  %(levelname)-7s %(name)-34s %(message)s",
        datefmt="%H:%M:%S",
    )
    logging.getLogger("matplotlib").setLevel(logging.WARNING)


def _load_config(args: argparse.Namespace) -> PipelineConfig:
    path = getattr(args, "config", None)
    config = PipelineConfig.load(path) if path else PipelineConfig()
    if getattr(args, "complaints", None):
        config.data.n_complaints = args.complaints
    if getattr(args, "problems", None):
        config.data.n_problems = args.problems
    if getattr(args, "seed", None) is not None:
        config.data.seed = args.seed
        config.random_state = args.seed
    if getattr(args, "embedding_backend", None):
        config.embedding.backend = args.embedding_backend
    if getattr(args, "cluster_backend", None):
        config.cluster.backend = args.cluster_backend
    config.output_dir = getattr(args, "output", None) or config.output_dir
    return config


# --------------------------------------------------------------------------- #
# Commands
# --------------------------------------------------------------------------- #


def cmd_info(args: argparse.Namespace) -> int:
    from .cluster.hdbscan_impl import HDBSCAN  # noqa: F401
    from .text.embeddings import available_backends

    config = _load_config(args)
    optional = {}
    for module in ("sentence_transformers", "hdbscan", "torch"):
        try:
            __import__(module)
            optional[module] = "available"
        except Exception:
            optional[module] = "not installed (a built-in fallback will be used)"

    print("CivicSignal - persistent civic problem discovery\n")
    print("Embedding backends available :", ", ".join(available_backends()))
    print("Clustering backends available: builtin (always), sklearn, hdbscan (if installed)")
    print("\nOptional dependencies:")
    for name, status in optional.items():
        print(f"  {name:24s} {status}")
    print("\nActive configuration:")
    print(f"  fused metric  alpha={config.cluster.alpha_semantic:g} "
          f"beta={config.cluster.beta_geo:g} gamma={config.cluster.gamma_time:g}")
    print(f"  hard gates    geography {config.cluster.geo_gate_km:g} km, "
          f"time {config.cluster.time_gate_days:g} days")
    print(f"  HDBSCAN       min_cluster_size={config.cluster.min_cluster_size} "
          f"min_samples={config.cluster.min_samples}")
    print(f"  corpus        {config.data.n_complaints} complaints, "
          f"{config.data.n_problems} problems, seed {config.data.seed}")
    return 0


def cmd_generate(args: argparse.Namespace) -> int:
    from .data.synthetic import generate_corpus

    config = _load_config(args)
    corpus = generate_corpus(config.data)
    directory = Path(config.output_dir) / "corpus"
    paths = corpus.save(directory)
    print(f"Generated {len(corpus.complaints)} complaints "
          f"across {len(corpus.problems)} ground-truth problems.")
    print(json.dumps(corpus.stats, indent=2, ensure_ascii=False))
    for name, path in paths.items():
        print(f"  {name:12s} {path}")
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    from .pipeline import CivicSignalPipeline, save_results
    from .report.dashboard import render_dashboard

    config = _load_config(args)
    result = CivicSignalPipeline(config).run()
    paths = save_results(result, config.output_dir)

    # If an evaluation has already been run, carry its accuracy figures into the
    # dashboard. Without this, a quick `run` would silently strip the "how much
    # to trust this list" panel that `experiment` had put there.
    summary = None
    measured = Path(config.output_dir) / "experiments" / "experiment_results.json"
    if measured.exists():
        try:
            summary = json.loads(measured.read_text(encoding="utf-8")).get(
                "persistence_evaluation"
            )
        except (OSError, ValueError):
            summary = None

    dashboard = render_dashboard(
        result, Path(config.output_dir) / "dashboard.html", experiment_summary=summary
    )

    print(f"\nDiscovered {len(result.problems)} problem clusters from "
          f"{len(result.complaints)} complaints.")
    print(f"Reported as persistent: "
          f"{sum(1 for p in result.problems if p.is_persistent_problem)} "
          f"({sum(1 for p in result.problems if p.is_recurring)} with observed repeat failure)\n")
    print(f"{'#':>3}  {'PIS':>5}  {'size':>5}  {'relapse':>7}  problem")
    print("-" * 104)
    for index, problem in enumerate(result.top(args.top), start=1):
        print(f"{index:>3}  {problem.persistence_index:>5.2f}  {problem.size:>5}  "
              f"{len(problem.episodes):>7}  {problem.label[:74]}")
    print()
    for name, path in {**paths, "dashboard": dashboard}.items():
        print(f"  {name:16s} {path}")
    return 0


def cmd_experiment(args: argparse.Namespace) -> int:
    from .evaluation.experiment import ExperimentSuite
    from .pipeline import save_results
    from .report.dashboard import render_dashboard
    from .report.plots import render_all_figures

    config = _load_config(args)
    suite = ExperimentSuite(config)
    outputs = suite.run_all(Path(config.output_dir) / "experiments", tune=not args.no_tune)

    if not args.no_figures:
        render_all_figures(outputs, outputs.pipeline_result,
                           Path(config.output_dir) / "figures")
    if outputs.pipeline_result is not None:
        # The evaluation run is also a real pipeline run, so write its briefs.
        save_results(outputs.pipeline_result, config.output_dir)
        render_dashboard(
            outputs.pipeline_result,
            Path(config.output_dir) / "dashboard.html",
            experiment_summary=outputs.persistence,
        )

    shipped = outputs.persistence.get("rule_shipped_default", {})
    at_k = outputs.persistence.get("precision_at_k", {})
    best = max(outputs.ablation, key=lambda r: float(r["pair_f1"]))
    print("\n=== Headline results ===")
    print(f"Best grouping configuration : {best['system']} (pair-F1 {float(best['pair_f1']):.3f})")
    print(f"Persistence precision       : {float(shipped.get('persistence_precision', 0)):.3f}")
    print(f"Persistence recall          : {float(shipped.get('persistence_recall', 0)):.3f}")
    print(f"Persistence F1              : {float(shipped.get('persistence_f1', 0)):.3f}")
    print(f"Precision@10 of the ranking : {float(at_k.get('precision_at_10', 0)):.3f}")
    print(f"\nArtefacts in {Path(config.output_dir).resolve()}")
    return 0


def cmd_all(args: argparse.Namespace) -> int:
    for step in (cmd_generate, cmd_experiment):
        code = step(args)
        if code != 0:
            return code
    return 0


# --------------------------------------------------------------------------- #
# Parser
# --------------------------------------------------------------------------- #


def _common_options() -> argparse.ArgumentParser:
    """Flags accepted both before and after the sub-command.

    Defaults are suppressed so that repeating a flag on the sub-parser cannot
    silently erase a value given before the sub-command - a well-known argparse
    trap when using ``parents=``.
    """
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", default=argparse.SUPPRESS,
                        help="path to a saved PipelineConfig JSON file")
    common.add_argument("-o", "--output", default=argparse.SUPPRESS,
                        help="output directory (default: outputs)")
    common.add_argument("-q", "--quiet", action="store_true", default=argparse.SUPPRESS,
                        help="suppress progress logging")
    common.add_argument("--complaints", type=int, default=argparse.SUPPRESS,
                        help="number of complaints to synthesise")
    common.add_argument("--problems", type=int, default=argparse.SUPPRESS,
                        help="number of ground-truth problems")
    common.add_argument("--seed", type=int, default=argparse.SUPPRESS, help="random seed")
    common.add_argument("--embedding-backend", default=argparse.SUPPRESS,
                        choices=["auto", "sentence-transformers", "lexicon"],
                        help="force an embedding backend")
    common.add_argument("--cluster-backend", default=argparse.SUPPRESS,
                        choices=["auto", "builtin", "sklearn", "hdbscan"],
                        help="force a clustering backend")
    return common


def build_parser() -> argparse.ArgumentParser:
    common = _common_options()
    parser = argparse.ArgumentParser(
        prog="civicsignal",
        description="Discover civic problems that repeatedly go unresolved.",
        parents=[common],
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("info", parents=[common],
                   help="report what this installation can do").set_defaults(func=cmd_info)
    sub.add_parser("generate", parents=[common],
                   help="write a labelled multilingual corpus").set_defaults(func=cmd_generate)

    run = sub.add_parser("run", parents=[common], help="discover problems and write briefs")
    run.add_argument("--top", type=int, default=15, help="how many problems to print")
    run.set_defaults(func=cmd_run)

    experiment = sub.add_parser("experiment", parents=[common],
                                help="run the full research evaluation")
    experiment.add_argument("--no-tune", action="store_true",
                            help="skip development-corpus hyper-parameter selection")
    experiment.add_argument("--no-figures", action="store_true", help="skip figure rendering")
    experiment.set_defaults(func=cmd_experiment)

    everything = sub.add_parser("all", parents=[common],
                                help="generate, evaluate and report")
    everything.add_argument("--no-tune", action="store_true")
    everything.add_argument("--no-figures", action="store_true")
    everything.add_argument("--top", type=int, default=15)
    everything.set_defaults(func=cmd_all)
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    _configure_console()
    parser = build_parser()
    args = parser.parse_args(argv)
    _configure_logging(not getattr(args, "quiet", False))
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
