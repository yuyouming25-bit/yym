import importlib.util

import numpy as np
import pytest


def test_elastic_net_scores_new_histories_using_only_the_first_four_records():
    assert importlib.util.find_spec("run_elastic_net") is not None
    from run_elastic_net import ELASTIC_NET, fit_outer_fold

    rng = np.random.default_rng(12)
    histories = rng.normal(size=(70, 4, 3))
    levels = histories[:, 0, :] * 2.0 + histories[:, 3, :] * 1.5
    later = levels[:, None, :] + rng.normal(scale=0.15, size=(70, 8, 3))
    train = np.concatenate([histories[:54], later[:54]], axis=1)

    predictions, slope, parameters = fit_outer_fold(train, histories[54:], seed=23)

    actual = later[54:].mean(axis=1) - 4.5 * slope
    assert predictions[ELASTIC_NET].shape == (16, 3)
    assert np.mean(np.abs(predictions[ELASTIC_NET] - actual)) < 0.3
    assert len(parameters) == 3
    with pytest.raises(ValueError, match="four records"):
        fit_outer_fold(train, np.concatenate([histories[54:], later[54:]], axis=1), seed=23)


def test_rejects_patient_overlap_before_any_fitting():
    assert importlib.util.find_spec("run_elastic_net") is not None
    from run_elastic_net import evaluate_cohort

    cohort = {"sequences": {}, "splits": {"calendar_forward": (["same"], ["same"])}}
    with pytest.raises(ValueError, match="overlap"):
        evaluate_cohort(cohort, seed=23)
