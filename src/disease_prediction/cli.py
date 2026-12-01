"""Command-line interface: ``disease-prediction <command>``.

disease-prediction list
disease-prediction download [--disease ID]
disease-prediction train --all | --disease ID [ID ...] [--n-iter N] [--fast]
disease-prediction predict --disease ID --input patients.csv [--output out.csv]
disease-prediction serve [--host 0.0.0.0] [--port 8000] [--reload]
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from disease_prediction import __version__, config

log = logging.getLogger("disease_prediction")


def _cmd_list(_: argparse.Namespace) -> int:
    from disease_prediction.registry import list_specs

    models_root = config.models_dir()
    print(f"{'ID':<16} {'NAME':<16} {'FEATURES':>8}  STATUS")
    for spec in list_specs():
        meta_path = models_root / spec.id / "metadata.json"
        if meta_path.exists():
            meta = json.loads(meta_path.read_text())
            status = (
                f"trained · {meta['model_display_name']} · "
                f"test ROC-AUC {meta['metrics']['roc_auc']:.3f}"
            )
        else:
            status = "not trained"
        print(f"{spec.id:<16} {spec.name:<16} {len(spec.features):>8}  {status}")
    return 0


def _selected_ids(args: argparse.Namespace) -> list[str]:
    from disease_prediction.registry import get_spec, list_specs

    if getattr(args, "all", False) or not args.disease:
        return [s.id for s in list_specs()]
    return [get_spec(d).id for d in args.disease]


def _cmd_download(args: argparse.Namespace) -> int:
    from disease_prediction.data import download
    from disease_prediction.registry import get_spec

    for disease_id in _selected_ids(args):
        download(get_spec(disease_id))
    return 0


def _cmd_train(args: argparse.Namespace) -> int:
    from disease_prediction.training import TrainConfig, train_all

    if not args.all and not args.disease:
        print("Specify --all or --disease ID", file=sys.stderr)
        return 2
    cfg = TrainConfig(
        n_iter=args.n_iter,
        cv_folds=args.cv_folds,
        random_state=args.seed,
        models=tuple(args.models) if args.models else None,
        threshold_strategy=args.threshold,
        n_jobs=args.jobs,
        make_plots=not args.no_plots,
    )
    if args.fast:
        cfg.n_iter, cfg.n_bootstrap, cfg.importance_repeats = 5, 200, 5
    results = train_all(cfg, _selected_ids(args))
    print()
    print(f"{'DISEASE':<16} {'MODEL':<22} {'ROC-AUC':>8} {'RECALL':>8} {'SPEC.':>8}")
    for r in results:
        t = r["test"]["at_tuned_threshold"]
        print(
            f"{r['disease']:<16} {r['model_display_name']:<22} {t['roc_auc']:>8.3f} "
            f"{t['recall']:>8.1%} {t['specificity']:>8.1%}"
        )
    print(f"\nModels -> {config.models_dir()}\nReports -> {config.reports_dir()}")
    return 0


def _cmd_predict(args: argparse.Namespace) -> int:
    import pandas as pd

    from disease_prediction.inference import DiseaseModel, ValidationError

    path = config.models_dir() / args.disease / "model.joblib"
    if not path.exists():
        print(
            f"No trained model at {path}. Run: disease-prediction train --disease {args.disease}",
            file=sys.stderr,
        )
        return 1
    model = DiseaseModel.load(path)

    source = Path(args.input)
    if source.suffix.lower() == ".json":
        payload = json.loads(source.read_text())
        records = payload if isinstance(payload, list) else [payload]
    else:
        frame = pd.read_csv(source)
        frame = frame[[c for c in frame.columns if c in model.feature_names]]
        records = [
            {k: (None if pd.isna(v) else v) for k, v in row.items()}
            for row in frame.to_dict(orient="records")
        ]
    try:
        results = model.predict(records, explain=args.explain, top_k=3)
    except ValidationError as exc:
        print("Invalid input:\n  - " + "\n  - ".join(exc.errors), file=sys.stderr)
        return 1

    if args.output:
        out = pd.DataFrame(records)
        out["probability"] = [r["probability"] for r in results]
        out["prediction"] = [r["prediction"] for r in results]
        out["risk_level"] = [r["risk_level"] for r in results]
        if args.explain:
            out["top_factors"] = [
                "; ".join(f"{f['label']} ({f['impact']:+.2f})" for f in r["factors"])
                for r in results
            ]
        out.to_csv(args.output, index=False)
        print(f"Wrote {len(results)} predictions to {args.output}")
    else:
        print(json.dumps(results if len(results) > 1 else results[0], indent=2))
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    uvicorn.run(
        "disease_prediction.api.app:create_app",
        factory=True,
        host=args.host,
        port=args.port,
        reload=args.reload,
        workers=None if args.reload else args.workers,
        log_level=args.log_level.lower(),
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="disease-prediction",
        description="Train, evaluate and serve disease risk prediction models.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("--log-level", default="INFO", help="DEBUG, INFO, WARNING, ERROR")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("list", help="List supported diseases and training status")
    p.set_defaults(func=_cmd_list)

    p = sub.add_parser("download", help="Download raw datasets")
    p.add_argument("--disease", nargs="+", help="Disease IDs (default: all)")
    p.set_defaults(func=_cmd_download)

    p = sub.add_parser("train", help="Tune, select, evaluate and save models")
    target = p.add_mutually_exclusive_group()
    target.add_argument("--all", action="store_true", help="Train every registered disease")
    target.add_argument("--disease", nargs="+", help="Disease IDs to train")
    p.add_argument("--n-iter", type=int, default=40, help="Random-search candidates per model")
    p.add_argument("--cv-folds", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--models", nargs="+", help="Subset of model families to try")
    p.add_argument(
        "--threshold",
        choices=["youden", "fbeta"],
        default="youden",
        help="How to choose the decision threshold",
    )
    p.add_argument("--jobs", type=int, default=-1, help="Parallel jobs (-1 = all cores)")
    p.add_argument("--no-plots", action="store_true", help="Skip figure generation")
    p.add_argument("--fast", action="store_true", help="Quick run for smoke tests")
    p.set_defaults(func=_cmd_train)

    p = sub.add_parser("predict", help="Score patients from a CSV or JSON file")
    p.add_argument("--disease", required=True)
    p.add_argument("--input", required=True, help="CSV with one row per patient, or JSON")
    p.add_argument("--output", help="Write results as CSV instead of printing JSON")
    p.add_argument("--no-explain", dest="explain", action="store_false")
    p.set_defaults(func=_cmd_predict)

    p = sub.add_parser("serve", help="Run the REST API and web app")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--reload", action="store_true", help="Auto-reload on code changes (dev)")
    p.set_defaults(func=_cmd_serve)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config.setup_logging(args.log_level)
    try:
        return args.func(args)
    except KeyError as exc:  # unknown disease id
        print(exc.args[0], file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
