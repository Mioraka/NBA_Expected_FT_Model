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
HISTORY = Path(__file__).resolve().parents[1] / "data/processed/action_counts_2022_25.csv"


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


def load(root, folder=None, as_of=None):
    zones = pd.read_csv(root / "nba-shotdetail-player-season-shot-zones.csv")
    plays = pd.read_csv(root / "nba_player_playtypes.csv.gz")
    history = pd.read_csv(HISTORY)
    daily = root / "shotdetail/regular_season"
    frames = []
    for year in range(2022, 2027):
        frame = season(root, year, zones, plays)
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
        frame[ACTIONS] = frame[ACTIONS].div(frame.attempts, axis=0)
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
    years = np.arange(2022 if pooled else year, year + 1)
    x = np.stack(frame.x)
    exposure = frame.f.to_numpy()
    intercept = (frame.y.to_numpy()[:, None] == years).astype(float)
    design = np.c_[intercept, x[:, 1:14], x[:, 12]**2,
                   np.log(exposure / frame.gp.to_numpy() / 15) if pooled else x[:, 14]]
    penalty = np.r_[np.zeros(len(years)), np.ones(15)]
    if actions is not None:
        design = np.c_[design, actions]
        penalty = np.r_[penalty, np.full(5, .25)]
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


def score(frame, year, fold=None):
    held = frame.id.isin(HELD).to_numpy()
    selected = held if fold is None else (~held & (frame.id.to_numpy() % 5 == fold))
    train = ~held & ~selected & (frame.y.to_numpy() <= year)
    test = selected & (frame.y.to_numpy() == year)
    available = frame[ACTIONS].notna().all(axis=1).to_numpy()
    complete = train & available
    if frame.loc[complete, "y"].nunique() != year - 2021:
        available[:] = False
    out = frame.loc[test, ["y", "id", "gp", "f", "Y"]].copy()
    for use_actions in (True, False):
        target = test & (available == use_actions)
        if not target.any():
            continue
        features = residualize(frame, complete) if use_actions else None
        fit = complete if use_actions else train
        local, pooled = [component(frame, fit, target, year, p, features) for p in (False, True)]
        idx = frame.index[target]
        out.loc[idx, "expected"] = .75 * local + .25 * pooled
        out.loc[idx, "model"] = "M1.6" if use_actions else "M1.5"
    out["ratio"] = out.Y / out.expected
    out["high_volume"] = (out.gp >= 15) & (out.f / out.gp >= 15)
    out["season"] = out.y.map(lambda y: f"{y}-{(y+1)%100:02d}")
    out["player"] = out.id.map(HELD)
    return out.rename(columns={"id": "player_id", "Y": "shooting_fta", "f": "fga"})


def run(args):
    frame = load(args.root, args.shot_folder, args.as_of)
    folds = range(5) if args.validate else [None]
    rows = pd.concat([score(frame, y, k) for y in range(2023, 2027) for k in folds])
    if not args.validate:
        rows.drop(columns="y").to_csv(sys.stdout, index=False)
        return
    print("period,n,m15_fallback,mae,rmse,high_volume_mae")
    for period, group in [*rows.groupby("season"), ("evaluation", rows[rows.y >= 2025])]:
        e = group.expected - group.shooting_fta
        print(period, len(e), (group.model == "M1.5").sum(), e.abs().mean(),
              np.sqrt((e**2).mean()), e[group.high_volume].abs().mean(), sep=",")
