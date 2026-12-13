"""Prepare ShotDetail technique shares for the paired M1.5 experiment."""
import argparse
import json
import sys
import tarfile
from pathlib import Path

import pandas as pd
from export_m15 import season

FIELDS = ["GAME_ID", "GAME_EVENT_ID", "PLAYER_ID", "ACTION_TYPE", "SHOT_DISTANCE", "SHOT_TYPE"]


def read_year(folder, year):
    parquet = folder / f"{year}.parquet"
    if parquet.exists():
        shots = pd.read_parquet(parquet)
    else:
        with tarfile.open(folder / f"shotdetail_{year}.tar.xz", "r:xz") as archive:
            member, = [m for m in archive if m.isfile() and m.name.endswith(".csv")]
            with archive.extractfile(member) as stream:
                shots = pd.read_csv(stream, encoding="utf-8-sig", encoding_errors="replace")
    shots.columns = shots.columns.str.upper()
    shots = shots[FIELDS].copy()
    if shots.empty or shots.isna().any().any() or shots.duplicated(FIELDS[:2]).any():
        raise ValueError(f"{year}: missing shot data or duplicate game-event keys")
    games = shots.GAME_ID.astype("int64").astype(str).str.zfill(10)
    if not games.str.startswith(f"002{year%100:02d}").all():
        raise ValueError(f"{year}: use regular season events for the stated starting year")
    t = shots.ACTION_TYPE.str.strip().str.lower()
    if t.eq("").any() or not shots.SHOT_TYPE.isin(["2PT Field Goal", "3PT Field Goal"]).all():
        raise ValueError("Unexpected shot classification")
    z = shots.SHOT_DISTANCE.map(lambda d: 0 if d < 4 else 1 if d < 10 else 2)
    shots["label"] = t + "|" + z.mask(shots.SHOT_TYPE.eq("3PT Field Goal"), 3).astype(str)
    return {str(int(pid)): group.label.value_counts().to_dict()
            for pid, group in shots.groupby("PLAYER_ID")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("shot_folder", type=Path)
    parser.add_argument("--end", type=int, choices=range(2023, 2027), default=2025)
    args = parser.parse_args()
    zones = pd.read_csv(args.data / "nba-shotdetail-player-season-shot-zones.csv")
    plays = pd.read_csv(args.data / "nba_player_playtypes.csv.gz")
    counts, frames = {}, []
    for y in range(2022, args.end + 1):
        daily = args.data / "shotdetail" / "regular_season"
        folder = daily if (daily / f"{y}.parquet").is_file() else args.shot_folder
        counts[y] = read_year(folder, y)
        frame = season(args.data, y, zones, plays)
        z = zones[(zones.season_end_year == y+1) & (zones.season_phase == "regular_season")]
        frame["zone_fga"] = frame.id.map(z.set_index("nba_player_id").total_fga)
        for pid, expected in zip(frame.id, frame.zone_fga):
            if sum(counts[y].get(str(int(pid)), {}).values()) != expected:
                raise ValueError(f"Unmatched ShotDetail FGA {y}, {pid}. Check source cutoffs.")
        frames.append(frame)
    rows = json.loads(pd.concat(frames).to_json(orient="records", double_precision=15))
    json.dump({"rows": rows, "counts": counts}, sys.stdout, allow_nan=False)


if __name__ == "__main__":
    main()

