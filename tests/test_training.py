from dataclasses import replace

import pytest

from ml.data import load_matches
from ml.model import Params
from ml.train import metrics, walk_forward


def test_predictions_never_use_the_result_being_predicted():
    matches = load_matches()[:120]
    before = walk_forward(matches, 110, 120, Params(newcomer=0.3))
    changed = [replace(m, hg=9, hst=20) if m.date >= matches[110].date else m for m in matches]
    after = walk_forward(changed, 110, 111, Params(newcomer=0.3))
    assert after[matches[110].id] == before[matches[110].id]


def test_metrics_on_a_known_case():
    result = metrics([[1, 0, 0], [0, 0, 1]], [0, 0])
    assert result["accuracy"] == 0.5
    assert result["rps"] == pytest.approx(0.5)  # perfect scores 0, worst possible scores 1
