"""Command-line interface: ``fscl <command>``."""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

from fscl.utils import setup_logging

log = logging.getLogger("fscl")


def _cmd_data(args: argparse.Namespace) -> None:
    from fscl.data.registry import load_dataset

    if args.action == "download":
        from fscl.data.download import (
            download_mvtec_defects,
            download_mvtec_normals,
            download_neu_cls,
        )
        from fscl.utils import data_dir

        root = data_dir() / "raw"
        fn: dict[str, Callable[..., dict[str, Any]]] = {
            "mvtec_ad": download_mvtec_defects,
            "mvtec_ad_normal": download_mvtec_normals,
            "neu_cls": download_neu_cls,
        }
        print(json.dumps(fn[args.dataset](root / args.dataset), indent=2))
    elif args.dataset == "mvtec_ad_normal":
        raise SystemExit("stats: mvtec_ad_normal is a reference image set, not a dataset")
    else:
        ds = load_dataset(args.dataset)
        print(
            json.dumps(
                {
                    **ds.statistics(),
                    "fingerprint": ds.fingerprint(),
                    "class_counts": ds.class_counts(),
                },
                indent=2,
            )
        )


def _cmd_run(args: argparse.Namespace) -> None:
    from fscl.config import ContinualConfig, FewShotConfig, SSLConfig, TuneConfig, load_config

    cfg = load_config(args.config)
    if isinstance(cfg, FewShotConfig):
        from fscl.experiments.fewshot import run_fewshot

        rec = run_fewshot(cfg)
    elif isinstance(cfg, ContinualConfig):
        from fscl.experiments.continual import run_continual

        rec = run_continual(cfg)
    elif isinstance(cfg, SSLConfig):
        from fscl.experiments.ssl import run_ssl

        rec = run_ssl(cfg)
    elif isinstance(cfg, TuneConfig):
        from fscl.experiments.tune import run_tuning

        summary = run_tuning(cfg)
        print(json.dumps({"best": summary["best"], "tuning": cfg.name}, indent=2))
        return
    print(json.dumps({"run_id": rec.run_id, "status": rec.status}, indent=2))


def _cmd_report(args: argparse.Namespace) -> None:
    from fscl.viz.report import build_report

    out = build_report(Path(args.out))
    print(f"wrote {out}")


def _cmd_api(args: argparse.Namespace) -> None:
    import uvicorn

    uvicorn.run("fscl.api.app:create_app", factory=True, host=args.host, port=args.port)


def _cmd_analyze(args: argparse.Namespace) -> None:
    """Raw per-seed CSV + descriptive statistics + paired tests -> results/analysis/<name>/."""
    from fscl import analysis as an
    from fscl.viz.report import latest

    out = Path(args.out) / args.name
    written: list[str] = []
    if args.kind == "fewshot":
        rec = latest("fewshot", args.name)
        if rec is None:
            raise SystemExit(f"no finished fewshot record named {args.name}")
        rows = an.fewshot_rows(rec)
        written.append(str(an.write_csv(rows, out / "per_seed.csv")))
        for metric in ("accuracy", "macro_f1", "ms_per_episode"):
            written.append(
                str(an.write_csv(an.summary_table(rows, metric), out / f"summary_{metric}.csv"))
            )
        written.append(
            str(
                an.write_csv(
                    an.paired_vs(rows, args.reference), out / f"paired_vs_{args.reference}.csv"
                )
            )
        )
    elif args.kind == "compare":
        var, base = latest("fewshot", args.name), latest("fewshot", args.base)
        if var is None or base is None:
            raise SystemExit("both fewshot records must exist and be finished")
        if var["split_ids"] != base["split_ids"]:
            raise SystemExit("the runs use different class splits; their episodes do not pair")
        out = Path(args.out) / f"{args.name}_vs_{args.base}"
        for metric in ("accuracy", "macro_f1"):
            res = an.paired_between(
                an.fewshot_rows(var), an.fewshot_rows(base), args.name, args.base, metric
            )
            written.append(str(an.write_csv(res, out / f"paired_{metric}.csv")))
    else:
        init, base = latest("continual", args.name), latest("continual", args.base)
        if init is None or base is None:
            raise SystemExit("both continual records must exist and be finished")
        ir, br = an.continual_rows(init), an.continual_rows(base)
        written.append(str(an.write_csv(ir + br, out / "per_seed.csv")))
        for metric in ("final_acc", "avg_incremental_acc", "forgetting"):
            res = an.checkpoint_effect(ir, br, metric)
            written.append(str(an.write_csv(res, out / f"h6_{metric}.csv")))
            (out / f"h6_{metric}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps({"written": written}, indent=2))


def _cmd_calibrate(args: argparse.Namespace) -> None:
    from fscl.experiments.calibrate import run_calibration

    res = run_calibration(args.backbone, episodes=args.episodes, device=args.device)
    keys = ("temperature", "ece_before", "ece_after", "heldout_validation", "novel_report_only")
    print(json.dumps({k: res[k] for k in keys}, indent=2))


def _cmd_predict(args: argparse.Namespace) -> None:
    """Episodic prediction from local files: ``--support DIR`` holds one folder per class."""
    from fscl.inference import InferenceEngine, decode_upload, validate_labels

    engine = InferenceEngine(backbone=args.backbone, device=args.device)
    support = [
        (cls_dir.name, f)
        for cls_dir in sorted(Path(args.support).iterdir())
        if cls_dir.is_dir()
        for f in sorted(cls_dir.iterdir())
        if f.is_file()
    ]
    labels = [lab for lab, _ in support]
    classes = validate_labels(labels, len(support))
    s_imgs = [decode_upload(f.read_bytes(), engine.resolution, str(f)) for _, f in support]
    q_imgs = [decode_upload(Path(q).read_bytes(), engine.resolution, q) for q in args.query]
    import torch
    import torch.nn.functional as F

    emb = engine.embed(s_imgs + q_imgs)
    s, q = emb[: len(s_imgs)], emb[len(s_imgs) :]
    y = torch.tensor([classes.index(lab) for lab in labels])
    protos = F.normalize(torch.stack([s[y == c].mean(0) for c in range(len(classes))]), dim=1)
    preds = engine.score(q, protos, classes)
    shots = sorted({labels.count(c) for c in classes})
    out = {
        "predictions": [{"query": qp, **pr} for qp, pr in zip(args.query, preds, strict=True)],
        "calibration": engine.calibration_info(len(classes), shots),
    }
    print(json.dumps(out, indent=2))


def _cmd_worker(args: argparse.Namespace) -> None:
    from fscl.worker import run_forever, run_once

    if args.once:
        print(json.dumps({"job_id": run_once()}))
    else:
        run_forever(args.poll)


def _cmd_db(args: argparse.Namespace) -> None:
    from fscl.db.session import ingest_results, init_db

    init_db()
    if args.action == "ingest":
        print(f"ingested {ingest_results()} run records")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="fscl", description=__doc__)
    parser.add_argument("--log-level", default="INFO")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("data", help="download or describe datasets")
    p.add_argument("action", choices=["download", "stats"])
    p.add_argument("dataset", choices=["mvtec_ad", "mvtec_ad_normal", "neu_cls"])
    p.set_defaults(func=_cmd_data)

    p = sub.add_parser("run", help="run an experiment from a YAML config")
    p.add_argument("config", type=Path)
    p.set_defaults(func=_cmd_run)

    p = sub.add_parser("report", help="generate figures and tables from results/runs")
    p.add_argument("--out", default="docs/figures")
    p.set_defaults(func=_cmd_report)

    p = sub.add_parser("api", help="serve the FastAPI backend")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.set_defaults(func=_cmd_api)

    p = sub.add_parser("analyze", help="per-seed CSV, statistics and paired tests of a run")
    p.add_argument("kind", choices=["fewshot", "compare", "h6"])
    p.add_argument(
        "name",
        help="run name (compare: the variant fewshot run; h6: the ProtoNet-initialised run)",
    )
    p.add_argument("--reference", default="finetune", help="fewshot: method to compare against")
    p.add_argument(
        "--base",
        default="continual_mvtec",
        help="compare: the fewshot run to pair against; h6: the ImageNet-initialised run",
    )
    p.add_argument("--out", default="results/analysis")
    p.set_defaults(func=_cmd_analyze)

    p = sub.add_parser("calibrate", help="fit the prediction temperature on validation classes")
    p.add_argument("--backbone", default="resnet18_imagenet")
    p.add_argument("--episodes", type=int, default=300)
    p.add_argument("--device", default="auto")
    p.set_defaults(func=_cmd_calibrate)

    p = sub.add_parser("predict", help="few-shot prediction for local images")
    p.add_argument("--support", required=True, help="directory with one sub-folder per class")
    p.add_argument("--query", nargs="+", required=True, help="query image files")
    p.add_argument("--backbone", default="resnet18_imagenet")
    p.add_argument("--device", default="auto")
    p.set_defaults(func=_cmd_predict)

    p = sub.add_parser("worker", help="run experiment jobs queued through the API")
    p.add_argument("--poll", type=float, default=2.0, help="seconds between queue polls")
    p.add_argument("--once", action="store_true", help="run at most one job, then exit")
    p.set_defaults(func=_cmd_worker)

    p = sub.add_parser("db", help="initialise database / ingest JSON run records")
    p.add_argument("action", choices=["init", "ingest"])
    p.set_defaults(func=_cmd_db)

    args = parser.parse_args(argv)
    setup_logging(args.log_level)
    args.func(args)


if __name__ == "__main__":
    main()
