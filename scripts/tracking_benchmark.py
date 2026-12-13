"""Regular-season shooting FTA benchmark. Pass the PBP Impact Stats data directory."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

HOLDOUT = {1628983: "SGA", 1629029: "Luka", 1641705: "Wemby", 201939: "Curry",
           201142: "Durant", 2544: "LeBron", 202710: "Butler", 201935: "Harden"}
ZONES = ["0_3_fga", "3_10_fga", "10_16_fga", "16_to_3p_fga", "arc_3_fga", "corner_3_fga"]


def shares(counts):
    return counts.div(counts.sum(axis=1), axis=0)


def fit(x, fga, actual, train):
    design = np.c_[np.ones(len(x)), x]
    t = design[train]
    y = actual[train].to_numpy()
    exposure = fga[train].to_numpy()

    def objective(b):
        h = t @ b
        m = exposure * np.exp(h)
        return ((m - y*h).sum() + 5 * (b[1:] @ b[1:]),
                t.T @ (m-y) + 10*np.r_[0, b[1:]])

    result = minimize(objective, np.zeros(t.shape[1]), jac=True, method="L-BFGS-B",
                      options={"ftol": 1e-13})
    if not result.success:
        raise RuntimeError(result.message)
    return fga * np.exp(design @ result.x)


def season(root, year, zones, plays, fold=None):
    label = f"{year}-{(year+1)%100:02d}"
    stem = label + "_RS"
    a = pd.read_parquet(root / "shooting_fta" / (stem + ".parquet")).set_index(
        "player_id", verify_integrity=True)
    fga = a.fg2a + a.fg3a
    attempts = fga / a.gp
    z = zones[(zones.season == label) & (zones.season_phase == "regular_season")]
    z = z.set_index("nba_player_id", verify_integrity=True)[ZONES]
    p = plays[(plays.season == label) & (plays.season_type == "Regular Season")
              & (plays.type_grouping == "Offensive")]
    p = p.pivot_table(index="player_id", columns="play_type", values="fga",
                      aggfunc="sum", fill_value=0)
    if p.shape[1] != 11:
        raise ValueError(f"Check playtype coverage for {label}")
    x = shares(z).rename_axis("player_id").join(shares(p), how="inner")
    base = list(x)

    def report(name):
        data = pd.read_csv(root / "player_tracking" / name / (stem + ".csv.gz"))
        return data[data.gp > 0].set_index("player_id", verify_integrity=True)

    d = report("Drives")
    adjusted = d.drives - d.drive_passes - d.drive_tov
    if (adjusted < 0).any():
        raise ValueError(f"Negative adjusted drives for {label}")
    x["raw"] = (d.drives / d.gp) / attempts
    x["adjusted"] = (adjusted / d.gp) / attempts
    for name, field in [("PullUpShot", "pull_up_fga"), ("CatchShoot", "catch_shoot_fga")]:
        shots = report(name)
        x[field] = (shots[field] / shots.gp) / attempts
    passes = report("Passing")
    for field in ["passes_made", "passes_received"]:
        x[field] = passes[field] / passes.gp / 50
    x = x.replace([np.inf, -np.inf], np.nan).dropna()
    x = x.loc[x.index.intersection(a.index[fga.gt(0) & a.shooting_fta.notna() & a.gp.gt(0)])]
    if fold is None:
        train = ~x.index.isin(HOLDOUT)
    else:
        x = x.loc[~x.index.isin(HOLDOUT)]
        train = x.index % 5 != fold
    out = a.loc[x.index[~train], ["gp", "shooting_fta"]].copy()
    out["season"] = label
    out["player"] = out.index.map(HOLDOUT)
    out["training_n"] = train.sum()
    out["adjusted_drives_pg"] = adjusted / d.gp
    for model, cols in {"base": base, "raw": base + ["raw"],
                        "adjusted": base + ["adjusted"], "full": list(x.drop(columns="raw"))}.items():
        out[model] = fit(x[cols], fga.loc[x.index], a.shooting_fta.loc[x.index], train)
    out["ratio"] = out.shooting_fta / out.full
    return out


if __name__ == "__main__":
    root = Path(sys.argv[1])
    zones = pd.read_csv(root / "nba-shotdetail-player-season-shot-zones.csv")
    plays = pd.read_csv(root / "nba_player_playtypes.csv.gz")
    if "--validate" in sys.argv:
        cv = pd.concat([season(root, y, zones, plays, k)
                        for k in range(5) for y in range(2022, 2027)])
        errors = cv[["base", "raw", "adjusted", "full"]].sub(cv.shooting_fta, axis=0)
        print(len(cv), errors.abs().mean())
    else:
        pd.concat([season(root, y, zones, plays) for y in range(2022, 2027)]).to_csv(sys.stdout)
