import math

import numpy as np
import pytest

from fscl import metrics as M

NAN = float("nan")
# Hand-constructed 3-task accuracy matrix (rows: after stage i; cols: task j)
R = np.array(
    [
        [0.9, NAN, NAN],
        [0.6, 0.8, NAN],
        [0.5, 0.7, 0.9],
    ]
)


def test_final_average_accuracy():
    assert M.final_average_accuracy(R) == pytest.approx((0.5 + 0.7 + 0.9) / 3)


def test_average_incremental_accuracy():
    expected = (0.9 + (0.6 + 0.8) / 2 + (0.5 + 0.7 + 0.9) / 3) / 3
    assert M.average_incremental_accuracy(R) == pytest.approx(expected)


def test_forgetting_uses_max_over_previous_stages():
    # task0: max(0.9, 0.6) - 0.5 = 0.4 ; task1: max(0.8) - 0.7 = 0.1
    assert M.forgetting(R) == pytest.approx((0.4 + 0.1) / 2)


def test_forgetting_max_not_diagonal():
    # accuracy on task 0 *rises* after stage 1, then drops: forgetting uses the peak
    R2 = np.array([[0.5, NAN, NAN], [0.8, 0.9, NAN], [0.6, 0.9, 0.7]])
    assert M.forgetting(R2) == pytest.approx(((0.8 - 0.6) + (0.9 - 0.9)) / 2)
    # BWT compares with the diagonal instead
    assert M.backward_transfer(R2) == pytest.approx(((0.6 - 0.5) + (0.9 - 0.9)) / 2)


def test_backward_transfer():
    assert M.backward_transfer(R) == pytest.approx(((0.5 - 0.9) + (0.7 - 0.8)) / 2)


def test_no_forgetting_when_constant():
    R3 = np.array([[0.7, NAN], [0.7, 0.6]])
    assert M.forgetting(R3) == 0.0
    assert M.backward_transfer(R3) == 0.0


def test_single_task_degenerate_cases():
    R1 = np.array([[0.4]])
    assert M.forgetting(R1) == 0.0
    assert M.backward_transfer(R1) == 0.0
    assert M.average_incremental_accuracy(R1) == pytest.approx(0.4)


def test_forward_transfer():
    P = np.array([[0.9, 0.5, 0.4], [0.9, 0.8, 0.6], [0.9, 0.8, 0.9]])
    b = np.array([0.3, 0.45, 0.5])
    assert M.forward_transfer(P, b) == pytest.approx(((0.5 - 0.45) + (0.6 - 0.5)) / 2)


def test_matrix_validation():
    with pytest.raises(ValueError, match="square"):
        M.final_average_accuracy(np.zeros((2, 3)))
    bad = np.array([[0.5, NAN], [NAN, 0.4]])
    with pytest.raises(ValueError, match="NaN"):
        M.forgetting(bad)


def test_episode_summary_ci():
    accs = [0.5, 0.7, 0.6, 0.8]
    s = M.episode_summary(accs)
    assert s.mean == pytest.approx(0.65)
    assert s.ci95 == pytest.approx(1.96 * np.std(accs, ddof=1) / 2)
    with pytest.raises(ValueError):
        M.episode_summary([])


def test_seed_summary_uses_t_distribution():
    s = M.seed_summary([0.6, 0.7, 0.8])
    assert s.mean == pytest.approx(0.7)
    assert s.ci95 == pytest.approx(4.302653 * 0.1 / math.sqrt(3), rel=1e-4)
    assert math.isnan(M.seed_summary([0.5]).ci95)


def test_accuracy_and_label_efficiency():
    assert M.accuracy(np.array([1, 2, 3]), np.array([1, 0, 3])) == pytest.approx(2 / 3)
    with pytest.raises(ValueError):
        M.accuracy(np.array([1]), np.array([1, 2]))
    # constant accuracy -> normalised AUC equals that accuracy
    assert M.label_efficiency_auc([1, 5, 10], [0.7, 0.7, 0.7]) == pytest.approx(0.7)


def test_holm_adjust_matches_hand_computation():
    from fscl.metrics import holm_adjust

    # m = 4; sorted p = .01, .02, .03, .5 -> 4*.01=.04, 3*.02=.06, 2*.03=.06, 1*.5=.5
    adj = holm_adjust({"a": 0.02, "b": 0.01, "c": 0.5, "d": 0.03})
    assert adj == pytest.approx({"b": 0.04, "a": 0.06, "d": 0.06, "c": 0.5})
    assert holm_adjust({"x": 0.9, "y": 0.8}) == pytest.approx({"y": 1.0, "x": 1.0})
    assert holm_adjust({}) == {}
    with pytest.raises(ValueError, match="invalid"):
        holm_adjust({"z": 1.5})
