"""Run matched player-fold comparisons. Outputs per-player errors to stdout."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from m16 import ACTIONS, HELD, component, load, residualize


def evaluate(frame):
    if frame[ACTIONS].isna().any().any() or set(frame.y) != set(range(2015, 2027)):
        raise ValueError("Require complete 2015–2026 profiles for matched experiments")
    frame = frame.loc[~frame.id.isin(HELD)].reset_index(drop=True)
    y = frame.y.to_numpy()
    for fold in range(5):
        held = frame.id.to_numpy() % 5 == fold
        # Independent within-season regressions. Each split withholds IDs across years.
        actions = residualize(frame, ~held)
        for year in sorted(set(y)):
            test = held & (y == year)
            train = ~held & (y <= year)
            current = frame.loc[test]
            actual = current.Y.to_numpy()
            high = (current.gp >= 15) & (current.f / current.gp >= 15)
            def result(model, start, window, weight, pred):
                return pd.DataFrame(dict(year=year, id=current.id, high=high,
                    model=model, start=start, window=window, weight=weight,
                    error=pred-actual))
            for label, design in [("M1.5", None), ("M1.6", actions)] + [
                    ("omit_" + name, np.delete(actions, j, axis=1))
                    for j, name in enumerate(ACTIONS)]:
                local = component(frame, train, test, year, False, design)
                for start in ([2015, 2017] if label == "M1.6" else [2015]):
                    if year < start:
                        continue
                    cache = {}
                    for window in ([0, 3, 5, 7] if label == "M1.6" else [0]):
                        first = max(start, year-window+1) if window else start
                        if first not in cache:
                            cache[first] = local if first == year else component(
                                frame, train & (y >= first), test, year, True, design)
                        weights = np.arange(0, 1.001, .05) if label == "M1.6" else [.75]
                        for weight in weights:
                            yield result(label, start, window, round(weight, 2),
                                         weight * local + (1-weight) * cache[first])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--as-of", required=True)
    args = parser.parse_args()
    pd.concat(evaluate(load(args.root, as_of=args.as_of))).to_csv(sys.stdout, index=False)
