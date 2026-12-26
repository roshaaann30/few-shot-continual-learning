"""Seed-level statistics used for every reported table."""

from __future__ import annotations

import numpy as np
import pytest

from fscl.analysis import checkpoint_effect, describe, paired_between, paired_vs, wilcoxon_p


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


def test_paired_between_pairs_same_method_across_runs_on_shared_seeds():
    base = _rows("m", [0.5] * 10) + _rows("other", [0.7] * 10)
    variant = [
        {**r, "backbone": "vit"}
        for r in _rows("m", [0.55] * 5) + _rows("other", [0.6] * 5) + _rows("only_here", [0.9] * 5)
    ]
    res = {r["method"]: r for r in paired_between(variant, base, "v", "b")}
    assert set(res) == {"m", "other"}  # methods in one run only are not compared
    assert res["m"]["n_seeds"] == 5 and res["m"]["wins"] == 5  # seeds 0-4 only
    assert res["m"]["mean_diff"] == pytest.approx(0.05)
    assert res["other"]["losses"] == 5 and res["other"]["mean_diff"] == pytest.approx(-0.1)
    for r in res.values():
        assert r["p_holm"] >= r["p_wilcoxon"]
    mixed = base + [{**r, "backbone": "x"} for r in _rows("m", [0.5] * 3)]
    with pytest.raises(ValueError, match="more than one backbone"):
        paired_between(variant, mixed, "v", "b")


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


def test_fold_level_test_uses_folds_not_seeds_as_the_unit():
    from scipy import stats as st

    from fscl.analysis import fold_level_test

    fold_effect = [0.02, 0.03, 0.01, 0.04, 0.025]
    pairs = {(f, s): fold_effect[f] + 0.001 * (s - 2) for f in range(5) for s in range(5)}
    r = fold_level_test(pairs)
    ref = st.ttest_1samp(fold_effect, 0.0)
    assert r["n_folds"] == 5 and r["n_pairs"] == 25
    assert r["t"] == pytest.approx(ref.statistic) and r["p_t"] == pytest.approx(ref.pvalue)
    assert r["p_signflip"] == pytest.approx(2 / 32)  # all folds positive: exact floor
    assert r["folds_favouring"] == 5 and r["worst_fold"] == pytest.approx(0.01)
    # more seeds per fold (pseudo-replication) must not change the inference
    many = {(f, s): fold_effect[f] for f in range(5) for s in range(50)}
    assert fold_level_test(many)["p_t"] == pytest.approx(ref.pvalue)
    t_crit = st.t.ppf(0.975, 4)
    assert r["mde_at_alpha"] == pytest.approx(t_crit * np.std(fold_effect, ddof=1) / np.sqrt(5))


def test_fold_level_test_null_and_holm_family():
    from fscl.analysis import fold_level_test, holm_family

    null = fold_level_test({(f, 0): d for f, d in enumerate([0.01, -0.01, 0.02, -0.02, 0.0])})
    assert null["p_t"] > 0.5 and null["p_signflip"] > 0.5
    fam = holm_family({"a": {"p_t": 0.01}, "b": {"p_t": 0.04}, "c": {"p_t": 0.5}})
    assert fam["a"]["p_holm"] == pytest.approx(0.03)
    assert fam["b"]["p_holm"] == pytest.approx(0.08)
    assert fam["c"]["p_holm"] == pytest.approx(0.5)
