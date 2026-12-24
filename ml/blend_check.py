"""Does mixing the model with bookmaker odds beat the odds alone?

    python -m ml.blend_check

The mix is chosen on 2021-24 and scored on later matches.
"""
import json

import numpy as np

from ml.data import load_matches
from ml.model import Params
from ml.train import ARTIFACT, TEST_FROM, TUNE_FROM, TUNE_TO, bookmaker, first_on, metrics, walk_forward


def main() -> None:
    matches = load_matches()
    params = Params(**json.loads(ARTIFACT.read_text(encoding="utf-8"))["params"])

    def block(start, stop):
        rows = [m for m in matches[start:stop] if m.odds]
        ours = walk_forward(matches, start, stop, params)
        return np.array([ours[m.id] for m in rows]), np.array([bookmaker(m) for m in rows]), [m.result for m in rows]

    def loss(data, share):
        ours, market, results = data
        mixed = ours ** (1 - share) * market**share
        return metrics(mixed / mixed.sum(1, keepdims=True), results)["log_loss"]

    tune = block(first_on(matches, TUNE_FROM), first_on(matches, TUNE_TO))
    test = block(first_on(matches, TEST_FROM), len(matches))
    best = min(np.linspace(0, 1, 11), key=lambda share: loss(tune, share))
    print(f"Best mix on 2021-24: {best:.0%} bookmaker, {1 - best:.0%} model")
    for name, share in (("Model", 0), ("Best mix", best), ("Bookmaker", 1)):
        print(f"{name:<10} log loss {loss(test, share):.4f}")


if __name__ == "__main__":
    main()
