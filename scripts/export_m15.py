"""Export regular-season profiles for the M1.5 experiment to JSON on stdout."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from tracking_benchmark import ZONES, shares, m14_features


def season(root, year, zones, plays):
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

    def report(name):
        data = pd.read_csv(root / "player_tracking" / name / (stem + ".csv.gz"))
        return data[data.gp > 0].set_index("player_id", verify_integrity=True)

    d = report("Drives")
    adjusted = d.drives - d.drive_passes - d.drive_tov
    if (adjusted < 0).any():
        raise ValueError(f"Negative adjusted drives for {label}")
    x["adjusted"] = (adjusted / d.gp) / attempts
    shots = report("CatchShoot")
    x["catch_shoot_fga"] = (shots.catch_shoot_fga / shots.gp) / attempts
    passes = report("Passing")
    for field in ["passes_made", "passes_received"]:
        x[field] = passes[field] / passes.gp / 50
    x = x.replace([np.inf, -np.inf], np.nan).dropna()
    x = x.loc[x.index.intersection(a.index[fga.gt(0) & a.shooting_fta.notna() & a.gp.gt(0)])]
    features = m14_features(x)
    features.insert(0, "intercept", 1.0)
    out = pd.DataFrame(index=x.index)
    out["x"] = features.to_numpy().tolist()
    out["id"] = x.index
    out["y"] = year
    out["f"] = fga
    out["gp"] = a.gp
    out["Y"] = a.shooting_fta
    out["min"] = passes["min"] / passes.gp
    return out


if __name__ == "__main__":
    root = Path(sys.argv[1])
    zones = pd.read_csv(root / "nba-shotdetail-player-season-shot-zones.csv")
    plays = pd.read_csv(root / "nba_player_playtypes.csv.gz")
    rows = pd.concat([season(root, y, zones, plays) for y in range(2022, 2027)])
    print(rows.to_json(orient="records", double_precision=15))
