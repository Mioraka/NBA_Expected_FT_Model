import unittest

import numpy as np
import pandas as pd

from m16 import ACTIONS, score, summarize


class TestM16(unittest.TestCase):
    def test_denominator(self):
        counts = {"1": {"cutting dunk shot|0": 2, "running dunk shot|0": 1,
                        "dunk shot|0": 3, "driving dunk shot|0": 4,
                        "driving floating bank jump shot|1": 1, "jump shot|3": 7}}
        row = summarize(counts, 2025).iloc[0]
        self.assertEqual((row.attempts, row.dunk, row.floater), (18, 6, 0))

    def test_holdout_and_fallback(self):
        rng = np.random.default_rng(18)
        rows = []
        for y in (2022, 2023):
            for pid in [*range(60), 2544, 201939]:
                rows.append(dict(y=y, id=pid, gp=20, f=210, Y=rng.poisson(40),
                                 x=[1, *rng.uniform(0, .25, 14)],
                                 **dict(zip(ACTIONS, rng.uniform(0, .1, 5)))))
        frame = pd.DataFrame(rows)
        frame.loc[frame.id == 2544, ACTIONS] = np.nan
        result = score(frame, 2023)
        self.assertEqual(result.model.tolist(), ["M1.5", "M1.6"])
        frame.loc[frame.id.isin([2544, 201939]), "Y"] = 900
        np.testing.assert_allclose(score(frame, 2023).expected, result.expected)
        frame.loc[frame.y == 2023, ACTIONS] = np.nan
        fallback = score(frame, 2023)
        self.assertTrue(fallback.model.eq("M1.5").all())
        self.assertAlmostEqual(result.expected.iloc[0], fallback.expected.iloc[0])
