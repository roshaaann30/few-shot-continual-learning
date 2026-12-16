"""Seed-level statistics used for every reported table."""

from __future__ import annotations

import numpy as np
import pytest

from fscl.analysis import checkpoint_effect, describe, paired_vs, wilcoxon_p


def test_describe_matches_numpy_and_t_interval():
    v = [0.5, 0.6, 0.7, 0.8]
    d = describe(v)
    assert d["n"] == 4 and d["mean"] == pytest.approx(0.65)
    assert d["std"] == pytest.approx(np.std(v, ddof=1))
    assert d["median"] == pytest.approx(0.65) and d["min"] == 0.5 and d["max"] == 0.8
    half = 3.182446 * np.std(v, ddof=1) / 2  # t(0.975, 3)
    assert d["ci95_high"] - d["mean"] == pytest.approx(half, rel=1e-5)


def test_wilcoxon_zero_differences_and_clear_effect():
    assert wilcoxon_p(np.zeros(5)) == 1.0
    assert wilcoxon_p(np.arange(1, 11, dtype=float)) < 0.01


def _rows(method: str, accs: list[float]) -> list[dict]:
    return [
        {"backbone": "b", "setting": "5w1s", "method": method, "seed": s, "accuracy": a}
        for s, a in enumerate(accs)
    ]


def test_paired_vs_counts_wins_and_holm_never_below_raw():
    ref = _rows("ref", [0.5] * 10)
    better = _rows("good", [0.6 + 0.001 * i for i in range(10)])
    same = _rows("same", [0.5 + (0.01 if i % 2 else -0.01) for i in range(10)])
    res = {r["method"]: r for r in paired_vs(ref + better + same, "ref")}
    assert res["good"]["wins"] == 10 and res["good"]["mean_diff"] > 0.09
    assert res["good"]["p_holm"] < 0.05 < res["same"]["p_holm"]
    for r in res.values():
        assert r["p_holm"] >= r["p_wilcoxon"]


def test_checkpoint_effect_uses_checkpoints_as_unit():
    base = [{"strategy": "ncm", "seed": s, "final_acc": 0.5} for s in range(6)]
    # checkpoint A helps (+0.1), checkpoint B hurts (-0.1): no consistent init effect
    init = [
        {
            "strategy": "ncm",
            "seed": s,
            "init_checkpoint": "A" if s < 3 else "B",
            "final_acc": 0.6 if s < 3 else 0.4,
        }
        for s in range(6)
    ]
    (r,) = checkpoint_effect(init, base)
    assert r["n_checkpoints"] == 2 and r["n_runs"] == 6
    assert r["mean_effect"] == pytest.approx(0.0)
    assert r["checkpoints_positive"] == 1
    assert r["per_checkpoint_mean"] == {"A": pytest.approx(0.1), "B": pytest.approx(-0.1)}
    assert r["within_checkpoint_ms"] == pytest.approx(0.0)
