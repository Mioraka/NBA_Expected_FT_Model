"""Five-action expected shooting FTA model. Uses the M1.5 exposure and blend."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from export_m15 import season
from export_shot_types import read_year
from tracking_benchmark import HOLDOUT

HELD = {**HOLDOUT, 1630567: "Scottie Barnes"}
ACTIONS = ["turn_hook", "dunk", "layup", "finger", "floater"]
LABELS = {
    "turnaround hook shot": "turn_hook",
    "cutting dunk shot": "dunk", "running dunk shot": "dunk", "dunk shot": "dunk",
    "layup shot": "layup",
    "driving finger roll layup shot": "finger",
    "driving floating jump shot": "floater",
}
HISTORY = Path(__file__).resolve().parents[1] / "data/processed/action_counts_2015_25.csv"


def summarize(counts, year):
    rows = []
    for pid, labels in counts.items():
        row = dict.fromkeys(ACTIONS, 0)
        for key, n in labels.items():
            feature = LABELS.get(key.split("|")[0])
            if feature:
                row[feature] += n
        rows.append(dict(y=year, id=int(pid), attempts=sum(labels.values()), **row))
    return pd.DataFrame(rows)


def load(root, folder=None, as_of=None, start=2015, end=2026):
    zones = pd.read_csv(root / "nba-shotdetail-player-season-shot-zones.csv")
    plays = pd.read_csv(root / "nba_player_playtypes.csv.gz")
    history = (pd.read_csv(HISTORY) if HISTORY.exists() else
               pd.DataFrame(columns=["id", "y", "attempts", *ACTIONS]))
    daily = root / "shotdetail/regular_season"
    frames = []
    for year in range(start, end + 1):
        try:
            frame = season(root, year, zones, plays)
        except FileNotFoundError as exc:
            if year == end:
                raise
            print(f"Skipping {year}, missing core file {exc.filename}", file=sys.stderr)
            continue
        if frame.empty:
            raise ValueError(f"No eligible core profiles for {year}")
        counts = history[history.y == year]
        for source in (daily, folder):
            if source is None:
                continue
            path = source / f"{year}.parquet"
            if not (path.exists() or (source / f"shotdetail_{year}.tar.xz").exists()):
                continue
            if year == 2026:
                if not path.exists():
                    raise ValueError("Use dated 2026.parquet for the active season")
                dates = pd.read_parquet(path, columns=["GAME_DATE"]).GAME_DATE
                last = pd.to_datetime(dates.astype(str), format="%Y%m%d").max()
                ref = pd.Timestamp(as_of) if as_of else pd.Timestamp.now("America/Toronto").tz_localize(None).normalize()
                if pd.isna(last) or not 0 <= (ref - last).days <= 7:
                    print(f"ShotDetail through {last} outside seven-day window for {ref}", file=sys.stderr)
                    continue
            counts = summarize(read_year(source, year), year)
            break
        frame = frame.reset_index(drop=True).merge(counts, on=["y", "id"], how="left", validate="1:1")
        attempts = frame.attempts.astype(float)
        values = frame[ACTIONS].astype(float)
        valid = (attempts.gt(0) & values.ge(0).all(axis=1)
                 & values.sum(axis=1).le(attempts))
        frame[ACTIONS] = values.div(attempts.where(valid), axis=0)
        absent = set(HELD) - set(frame.id)
        if absent:
            print(f"{year}: no eligible core row for {sorted(absent)}", file=sys.stderr)
        missing = frame[ACTIONS].isna().any(axis=1).sum()
        if missing:
            print(f"{year}: {missing} profiles lack action data, using M1.5 for those players", file=sys.stderr)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def residualize(frame, train):
    # Only training players from the same season determine finishing tendencies.
    actions = frame[ACTIONS].to_numpy(copy=True)
    drives = np.stack(frame.x)[:, 12]
    design = np.c_[np.ones(len(frame)), drives, drives**2]
    for year in frame.y.unique():
        mask = frame.y.to_numpy() == year
        fit = mask & train
        if fit.any():
            beta = np.linalg.lstsq(design[fit], actions[fit, 3:], rcond=None)[0]
            actions[mask, 3:] -= design[mask] @ beta
    return actions


def component(frame, train, test, year, pooled, actions):
    years = np.unique(frame.y.to_numpy()[train & (frame.y.to_numpy() <= year)]) if pooled else np.array([year])
    x = np.stack(frame.x)
    exposure = frame.f.to_numpy()
    intercept = (frame.y.to_numpy()[:, None] == years).astype(float)
    design = np.c_[intercept, x[:, 1:14], x[:, 12]**2,
                   np.log(exposure / frame.gp.to_numpy() / 15) if pooled else x[:, 14]]
    penalty = np.r_[np.zeros(len(years)), np.ones(15)]
    if actions is not None:
        design = np.c_[design, actions]
        penalty = np.r_[penalty, np.full(actions.shape[1], .25)]
    penalty *= 10 * len(years)
    idx = train & intercept.any(axis=1)
    t, actual = design[idx], frame.Y.to_numpy()[idx]
    b = np.zeros(t.shape[1])
    b[:len(years)] = -1.5
    for _ in range(60):
        mu = exposure[idx] * np.exp(t @ b)
        h = t.T @ (mu[:, None] * t) + np.diag(penalty)
        step = np.linalg.solve(h, t.T @ (mu - actual) + penalty * b)
        size = np.max(np.abs(step))
        b -= step / max(1, size)
        if size < 1e-9:
            return exposure[test] * np.exp(design[test] @ b)
    raise RuntimeError("Poisson fit did not converge")


def score(frame, year, fold=None, window=0, weight=.75):
    held = frame.id.isin(HELD).to_numpy()
    selected = held if fold is None else (~held & (frame.id.to_numpy() % 5 == fold))
    train = ~held & ~selected & (frame.y.to_numpy() <= year)
    if window:
        train &= frame.y.to_numpy() > year - window
    test = selected & (frame.y.to_numpy() == year)
    available = frame[ACTIONS].notna().all(axis=1).to_numpy()
    complete = train & available
    if not (train & (frame.y.to_numpy() == year)).any():
        raise ValueError(f"No eligible training players for {year}")
    if not (complete & (frame.y.to_numpy() == year)).any():
        available[:] = False
    out = frame.loc[test, ["y", "id", "gp", "f", "Y"]].copy()
    for use_actions in (True, False):
        target = test & (available == use_actions)
        if not target.any():
            continue
        features = residualize(frame, complete) if use_actions else None
        fit = complete if use_actions else train
        local = component(frame, fit, target, year, False, features)
        has_history = (fit & (frame.y.to_numpy() < year)).any()
        pooled = component(frame, fit, target, year, True, features) if has_history else local
        idx = frame.index[target]
        out.loc[idx, "expected"] = weight * local + (1 - weight) * pooled
        out.loc[idx, "model"] = "M1.6" if use_actions else "M1.5"
        out.loc[idx, "pool_seasons"] = frame.loc[fit, "y"].nunique()
        out.loc[idx, "seasonal_weight"] = weight if has_history else 1.
    out["pool_seasons"] = out.pool_seasons.astype(int)
    out["ratio"] = out.Y / out.expected
    out["high_volume"] = (out.gp >= 15) & (out.f / out.gp >= 15)
    out["season"] = out.y.map(lambda y: f"{y}-{(y+1)%100:02d}")
    out["player"] = out.id.map(HELD)
    return out.rename(columns={"id": "player_id", "Y": "shooting_fta", "f": "fga"})


def run(args):
    if not 2015 <= args.start <= args.end <= 2026 or not 0 <= args.weight <= 1:
        raise ValueError("Expected 2015 <= start <= end <= 2026 and weight in [0,1]")
    frame = load(args.root, args.shot_folder, args.as_of, args.start, args.end)
    folds = range(5) if args.validate else [None]
    rows = pd.concat([score(frame, y, k, args.window, args.weight) for y in sorted(frame.y.unique()) for k in folds])
    if not args.validate:
        rows.drop(columns="y").to_csv(sys.stdout, index=False)
        return
    print("period,n,m15_fallback,mae,rmse,high_volume_mae")
    for period, group in [*rows.groupby("season"), ("all", rows)]:
        e = group.expected - group.shooting_fta
        print(period, len(e), (group.model == "M1.5").sum(), e.abs().mean(),
              np.sqrt((e**2).mean()), e[group.high_volume].abs().mean(), sep=",")
