"""Figures and Markdown tables generated *only* from recorded run JSON (results/runs).

Every figure title states the data split it shows (novel-class test episodes, or continual
test images). Nothing here is simulated or illustrative. The newest finished run of each
name is used.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from fscl.metrics import holm_adjust
from fscl.tracking import load_records
from fscl.utils import long_path

log = logging.getLogger(__name__)

# Validated categorical palette (fixed order; colour follows the entity, never its rank).
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
FEWSHOT_ORDER = [
    "protonet_frozen",
    "linear_probe",
    "finetune",
    "supervised_base",
    "protonet_meta",
    "maml",
    "fomaml",
    "anil",
]
CL_ORDER = ["ncm", "finetune", "replay", "ewc", "lwf", "replay_ewc", "adaptive", "joint"]
CL_EXTRA = {"random_select": "#9c9c9c", "oracle_greedy": "#191919"}
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def _color(order: list[str], name: str) -> str:
    if name in order:
        return PALETTE[order.index(name) % len(PALETTE)]
    return CL_EXTRA.get(name, "#9c9c9c")


def _marker(order: list[str], name: str) -> str:
    return MARKERS[order.index(name) % len(MARKERS)] if name in order else "o"


def _style(ax: Any, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_title(title, loc="left", fontsize=11, color=TEXT)
    ax.set_xlabel(xlabel, color=MUTED)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bbbbbb")
    ax.tick_params(colors=MUTED)


def latest(kind: str, name: str) -> dict[str, Any] | None:
    recs = [r for r in load_records(kind) if r["name"] == name and r["status"] == "finished"]
    return max(recs, key=lambda r: r["started_at"]) if recs else None


def _save(fig: Any, out: Path, name: str) -> Path:
    path = out / f"{name}.png"
    fig.tight_layout()
    fig.savefig(long_path(path), dpi=150)
    plt.close(fig)
    return path


# ---------------------------------------------------------------------- few-shot
def setting_order(key: str) -> tuple[str, int, int, int]:
    """Sort key for setting names: mixed ``{N}w{K}s`` before within-product ``wc{N}w{K}s``;
    cross-domain settings (``<dataset>:{N}w{K}s``) after all in-domain ones."""
    m = re.fullmatch(r"(?:([a-z_]+):)?(wc)?(\d+)w(\d+)s", key)
    if m is None:
        raise ValueError(f"unrecognised setting {key!r}")
    return (m.group(1) or "", 1 if m.group(2) else 0, int(m.group(3)), int(m.group(4)))


def fewshot_shots_figure(
    rec: dict[str, Any], out: Path, backbone: str, n_way: int, within: bool = False
) -> Path:
    agg = rec["metrics"][backbone]
    prefix = f"wc{n_way}w" if within else f"{n_way}w"
    keys = sorted([k for k in agg if k.startswith(prefix)], key=lambda k: int(k[len(prefix) : -1]))
    shots = [int(k[len(prefix) : -1]) for k in keys]
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    methods = [m for m in FEWSHOT_ORDER if any(m in agg[k] for k in keys)]
    for m in methods:
        xs = [s for s, k in zip(shots, keys, strict=True) if m in agg[k]]
        ys = [agg[k][m]["mean"] for k in keys if m in agg[k]]
        es = [np.nan_to_num(agg[k][m]["ci95"] or 0.0) for k in keys if m in agg[k]]
        ax.errorbar(
            xs,
            ys,
            yerr=es,
            color=_color(FEWSHOT_ORDER, m),
            marker=_marker(FEWSHOT_ORDER, m),
            markersize=7,
            linewidth=2,
            capsize=3,
            label=m,
        )
    ax.set_xscale("log", base=2)
    ax.set_xticks(shots, [str(s) for s in shots])
    _style(
        ax,
        f"{n_way}-way {'within-product ' if within else ''}accuracy vs shots per class"
        f" — {backbone}\nMVTec AD novel categories (test episodes), mean ± 95% t-CI over seeds",
        "shots per class (K)",
        "query accuracy",
    )
    ax.legend(frameon=False, fontsize=8, ncol=2)
    tag = f"within{n_way}way" if within else f"{n_way}way"
    return _save(fig, out, f"fewshot_shots_{backbone}_{tag}")


def fewshot_backbone_figure(rec: dict[str, Any], out: Path, setting: str) -> Path:
    backbones = list(rec["metrics"])
    methods = ["protonet_frozen", "linear_probe"]
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    width = 0.38
    x = np.arange(len(backbones))
    for i, m in enumerate(methods):
        vals = [
            rec["metrics"][b].get(setting, {}).get(m, {}).get("mean", np.nan) for b in backbones
        ]
        errs = [
            np.nan_to_num(rec["metrics"][b].get(setting, {}).get(m, {}).get("ci95") or 0)
            for b in backbones
        ]
        ax.bar(
            x + (i - 0.5) * width,
            vals,
            width - 0.02,
            yerr=errs,
            capsize=3,
            color=_color(FEWSHOT_ORDER, m),
            label=m,
            edgecolor="white",
            linewidth=1,
        )
    ax.set_xticks(x, backbones, rotation=15)
    _style(
        ax,
        f"Representation comparison, {setting} — MVTec AD novel categories (test)",
        "",
        "query accuracy",
    )
    ax.legend(frameon=False, fontsize=8)
    return _save(fig, out, f"fewshot_backbones_{setting}")


def fewshot_table(rec: dict[str, Any]) -> str:
    lines = []
    for bb, settings in rec["metrics"].items():
        keys = sorted(settings, key=setting_order)
        methods = [m for m in FEWSHOT_ORDER if any(m in settings[k] for k in keys)]
        lines += [
            f"\n**{bb}** — mean accuracy (%) ± 95% t-CI over {len(rec['seeds'])} seeds\n",
            "| method | " + " | ".join(keys) + " |",
            "|---|" + "---|" * len(keys),
        ]
        for m in methods:
            cells = []
            for k in keys:
                v = settings[k].get(m)
                cells.append(
                    "—" if v is None else f"{100 * v['mean']:.1f} ± {100 * (v['ci95'] or 0):.1f}"
                )
            lines.append(f"| {m} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def fewshot_timing_table(rec: dict[str, Any]) -> str:
    lines = [
        "| backbone | setting | method | ms / episode (mean over seeds) |",
        "|---|---|---|---|",
    ]
    for bb, res in rec["details"]["per_seed"].items():
        settings: dict[tuple[str, str], list[float]] = {}
        for seed_res in res["seeds"].values():
            for key, methods in seed_res.items():
                for m, v in methods.items():
                    settings.setdefault((key, m), []).append(v["ms_per_episode"])
        for (key, m), v in sorted(settings.items()):
            if key.endswith("5s") and key.startswith("5w"):
                lines.append(f"| {bb} | {key} | {m} | {np.mean(v):.1f} |")
    return "\n".join(lines)


# ---------------------------------------------------------------------- continual
def _mean_curves(rec: dict[str, Any]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Mean over seeds of (accuracy over seen tasks after each stage, session-0 accuracy)."""
    curves: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
    for runs in rec["details"]["per_seed"].values():
        for m, r in runs.items():
            R = np.array([[np.nan if v is None else v for v in row] for row in r["R"]])
            seen = np.array([np.nanmean(R[i, : i + 1]) for i in range(len(R))])
            curves.setdefault(m, []).append((seen, R[:, 0]))
    return {
        m: (np.mean([c[0] for c in v], 0), np.mean([c[1] for c in v], 0)) for m, v in curves.items()
    }


def continual_figures(rec: dict[str, Any], out: Path) -> list[Path]:
    curves = _mean_curves(rec)
    order = [m for m in [*CL_ORDER, *CL_EXTRA] if m in curves]
    paths = []
    for idx, (title, fname) in enumerate(
        [
            ("Average accuracy over all seen defect types after each session", "accuracy_vs_stage"),
            ("Accuracy on session-0 defect types (forgetting curve)", "forgetting_curve"),
        ]
    ):
        fig, ax = plt.subplots(figsize=(7.5, 4.5))
        for m in order:
            y = curves[m][idx]
            dashed = m in CL_EXTRA
            ax.plot(
                np.arange(len(y)),
                y,
                color=_color(CL_ORDER, m),
                marker=_marker(CL_ORDER, m),
                markersize=7,
                linewidth=2,
                linestyle="--" if dashed else "-",
                label=m,
            )
        T = len(next(iter(curves.values()))[0])
        ax.set_xticks(range(T))
        _style(
            ax,
            f"{title}\n{rec['name']}: test images, mean over {len(rec['seeds'])} seeds",
            "session",
            "accuracy",
        )
        ax.legend(frameon=False, fontsize=8, ncol=2)
        paths.append(_save(fig, out, f"{rec['name']}_{fname}"))

    agg = {m: v for m, v in rec["metrics"].items() if not m.startswith("_")}
    methods = [m for m in [*CL_ORDER, *CL_EXTRA] if m in agg]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.0))
    for ax, key, label in zip(
        axes,
        ["final_acc", "forgetting", "adapt_seconds_total"],
        ["final accuracy", "forgetting (lower is better)", "total adaptation time (s)"],
        strict=True,
    ):
        vals = [agg[m][key]["mean"] for m in methods]
        errs = [np.nan_to_num(agg[m][key]["ci95"] or 0) for m in methods]
        ax.barh(
            range(len(methods)),
            vals,
            xerr=errs,
            capsize=3,
            height=0.7,
            color=[_color(CL_ORDER, m) for m in methods],
            edgecolor="white",
        )
        ax.set_yticks(range(len(methods)), methods)
        ax.invert_yaxis()
        _style(ax, label, "", "")
    fig.suptitle(
        f"{rec['name']}: mean ± 95% t-CI over {len(rec['seeds'])} seeds (test images)",
        x=0.01,
        ha="left",
        fontsize=11,
        color=TEXT,
    )
    paths.append(_save(fig, out, f"{rec['name']}_summary"))
    return paths


def continual_table(rec: dict[str, Any]) -> str:
    agg = {m: v for m, v in rec["metrics"].items() if not m.startswith("_")}
    keys = [
        "final_acc",
        "avg_incremental_acc",
        "forgetting",
        "bwt",
        "fwt_probe",
        "adapt_seconds_total",
    ]
    lines = [
        f"\n**{rec['name']}** ({len(rec['seeds'])} seeds; mean ± 95% t-CI)\n",
        "| method | " + " | ".join(keys) + " |",
        "|---|" + "---|" * len(keys),
    ]
    for m in [x for x in [*CL_ORDER, *CL_EXTRA] if x in agg]:
        cells = []
        for k in keys:
            v = agg[m].get(k)
            if v is None or v["mean"] is None:
                cells.append("—")
            elif k == "adapt_seconds_total":
                cells.append(f"{v['mean']:.2f}")
            else:
                cells.append(f"{100 * v['mean']:.1f} ± {100 * (v['ci95'] or 0):.1f}")
        lines.append(f"| {m} | " + " | ".join(cells) + " |")
    tests = rec["metrics"].get("_paired_tests", {})
    if tests:
        lines += [
            "\nPaired Wilcoxon signed-rank tests on per-seed final accuracy. Holm-adjusted p "
            "controls the family-wise error over all tests of this run; ✓ = significant at "
            "0.05 after adjustment. `n/a`: the two methods made identical choices on every seed.\n",
            "| comparison | mean diff (pp) | wins/losses | p | Holm p | |",
            "|---|---|---|---|---|---|",
        ]
        adjusted = holm_adjust(
            {k: t["wilcoxon_p"] for k, t in tests.items() if t["wilcoxon_p"] is not None}
        )
        for name, t in tests.items():
            p, h = t["wilcoxon_p"], adjusted.get(name)
            lines.append(
                f"| {name} | {100 * t['mean_diff']:+.1f} | {t['wins']}/{t['losses']} | "
                f"{'n/a' if p is None else f'{p:.3g}'} | {'n/a' if h is None else f'{h:.3g}'} "
                f"| {'✓' if h is not None and h < 0.05 else ''} |"
            )
    return "\n".join(lines)


def paired_table(
    rec: dict[str, Any], pairs: list[tuple[str, str]], methods: list[str], by: str
) -> str:
    """Paired comparison over every (setting, seed) cell; episodes are shared within a cell.

    ``by="backbone"`` compares backbones for each listed method; ``by="method"`` compares the
    paired methods within each backbone. Reports how many cells favour the first entry and the
    mean/min/max difference: a sign-consistency check with no distributional assumption.
    """
    ps = rec["details"]["per_seed"]
    rows = [
        "| comparison | scope | cells favouring first | mean diff (pts) | min | max |",
        "|---|---|---|---|---|---|",
    ]
    for a, b in pairs:
        for scope in methods if by == "backbone" else list(ps):
            diffs: list[float] = []
            if by == "backbone":
                if a not in ps or b not in ps:
                    continue
                for sd, res in ps[a]["seeds"].items():
                    for key, ms in res.items():
                        other = ps[b]["seeds"].get(sd, {}).get(key, {})
                        if scope in ms and scope in other:
                            diffs.append(ms[scope]["mean"] - other[scope]["mean"])
            else:
                for res in ps[scope]["seeds"].values():
                    for ms in res.values():
                        if a in ms and b in ms:
                            diffs.append(ms[a]["mean"] - ms[b]["mean"])
            if not diffs:
                continue
            d = 100 * np.asarray(diffs)
            rows.append(
                f"| {a} − {b} | {scope} | {int((d > 0).sum())}/{len(d)} | {d.mean():+.1f} "
                f"| {d.min():+.1f} | {d.max():+.1f} |"
            )
    return "\n".join(rows)


def build_report(out: Path) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    sections = [
        "# Generated results\n",
        "Auto-generated by `fscl report` from `results/runs/*.json`. Do not edit.",
    ]
    main = latest("fewshot", "fewshot_main")
    if main:
        for bb in main["metrics"]:
            for way in (5, 10):
                if any(k.startswith(f"{way}w") for k in main["metrics"][bb]):
                    fewshot_shots_figure(main, out, bb, way)
            if any(k.startswith("wc4w") for k in main["metrics"][bb]):
                fewshot_shots_figure(main, out, bb, 4, within=True)
        sections += [
            "\n## Few-shot (fewshot_main)",
            fewshot_table(main),
            "\n### Adaptation cost",
            fewshot_timing_table(main),
            "\n### Paired method comparisons (every setting × seed cell)",
            paired_table(
                main,
                [(m, "protonet_frozen") for m in FEWSHOT_ORDER if m != "protonet_frozen"],
                [],
                by="method",
            ),
        ]
    reps = latest("fewshot", "fewshot_representations")
    if reps:
        for setting in ("5w1s", "5w5s", "wc4w5s"):
            if any(setting in v for v in reps["metrics"].values()):
                fewshot_backbone_figure(reps, out, setting)
        sections += [
            "\n## Representations (fewshot_representations)",
            fewshot_table(reps),
            "\n### Paired backbone comparisons (every setting × seed cell)",
            paired_table(
                reps,
                [
                    ("vits16_dino", "vits16_deit"),
                    ("resnet18_simclr", "resnet18_imagenet"),
                    ("resnet18_imagenet", "resnet18_random"),
                ],
                ["protonet_frozen", "linear_probe"],
                by="backbone",
            ),
        ]
    for name in (
        "continual_mvtec",
        "continual_neu",
        "continual_mvtec_1shot",
        "continual_mvtec_protoinit",
    ):
        rec = latest("continual", name)
        if rec:
            continual_figures(rec, out)
            sections += [f"\n## Continual ({name})", continual_table(rec)]
            sel = rec["details"].get("selector")
            if sel:
                sections += [
                    "\nSelector cross-validation on simulated base-category sessions:",
                    "```",
                    _fmt(sel["cv_report"]),
                    _fmt(sel["selection_quality"]),
                    "```",
                ]
    path = out / "RESULTS.md"
    long_path(path).write_text("\n".join(sections) + "\n", encoding="utf-8")
    return path


def _fmt(d: dict[str, Any]) -> str:
    import json

    return json.dumps(d, indent=1)
