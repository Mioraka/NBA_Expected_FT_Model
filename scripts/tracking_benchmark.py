"""M1.6 regular-season shooting FTA benchmark. Pass the PBP Impact Stats data directory."""
import argparse
import sys
from scipy.linalg import helmert
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

HOLDOUT = {1628983: "SGA", 1629029: "Luka", 1641705: "Wemby", 201939: "Curry",
           201142: "Durant", 2544: "LeBron", 202710: "Butler", 201935: "Harden"}
ZONES = ["0_3_fga", "3_10_fga", "10_16_fga", "16_to_3p_fga", "arc_3_fga", "corner_3_fga"]


PLAY_FEATURES = ["Cut", "Handoff", "OffRebound", "PRBallHandler", "PRRollMan", "Postup"]


def m14_features(x):
    """Input shares use all six zones and all eleven playtypes as denominators."""
    features = pd.DataFrame(
        x[ZONES].to_numpy() @ helmert(6).T, index=x.index,
        columns=[f"zone_contrast_{i}" for i in range(1, 6)])
    features[PLAY_FEATURES] = x[PLAY_FEATURES]
    features["adjusted_drives"] = x.adjusted
    features["catch_minus_three"] = x.catch_shoot_fga - x.arc_3_fga - x.corner_3_fga
    features["net_passes_received"] = x.passes_received - x.passes_made
    return features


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


def season(root, year, zones, plays, fold=None, compare=False):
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
    reports = [("CatchShoot", "catch_shoot_fga")]
    if compare:
        reports.append(("PullUpShot", "pull_up_fga"))
    for name, field in reports:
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
    out["high_volume"] = (attempts >= 15) & (a.gp >= 15)
    target = a.shooting_fta.loc[x.index]
    out["m1_4"] = fit(m14_features(x), fga.loc[x.index], target, train)
    out["ratio"] = out.shooting_fta / out.m1_4
    if compare:
        for model, cols in {"base": base, "raw": base + ["raw"],
                            "adjusted": base + ["adjusted"],
                            "full": list(x.drop(columns="raw"))}.items():
            out[model] = fit(x[cols], fga.loc[x.index], target, train)
        out["full_ratio"] = out.shooting_fta / out.full
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--validate", action="store_true")
    parser.add_argument("--compare", action="store_true", help="Include legacy benchmarks on common rows")
    parser.add_argument("--model", choices=["1.4", "1.6"])
    parser.add_argument("--shot-folder", type=Path)
    parser.add_argument("--as-of", type=lambda s: pd.Timestamp(s).normalize())
    parser.add_argument("--start", type=int, default=2015)
    parser.add_argument("--end", type=int, default=2026)
    parser.add_argument("--window", type=int, choices=[0, 3, 5, 7], default=0)
    parser.add_argument("--weight", type=float, default=.75, help="Seasonal component weight")
    args = parser.parse_args()
    if args.compare and args.model == "1.6":
        parser.error("--compare is a legacy M1.4 option")
    if not args.compare and args.model != "1.4":
        from m16 import run
        run(args)
        raise SystemExit(0)
    root = args.root
    zones = pd.read_csv(root / "nba-shotdetail-player-season-shot-zones.csv")
    plays = pd.read_csv(root / "nba_player_playtypes.csv.gz")
    if args.validate:
        cv = pd.concat([season(root, y, zones, plays, k, args.compare)
                        for k in range(5) for y in range(2022, 2027)])
        models = ["m1_4"] + (["base", "raw", "adjusted", "full"] if args.compare else [])
        errors = cv[models].sub(cv.shooting_fta, axis=0)
        print(f"Player-seasons: {len(cv)}, high volume: {cv.high_volume.sum()}")
        print(pd.DataFrame({"MAE": errors.abs().mean(), "RMSE": (errors**2).mean()**0.5,
                            "high_volume_MAE": errors.loc[cv.high_volume].abs().mean()}))
    else:
        pd.concat([season(root, y, zones, plays, compare=args.compare) for y in range(2022, 2027)]).to_csv(sys.stdout)
