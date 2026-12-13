# NBA_Expected_FT_Model

## M1.3 provenance correction

The six-zone regression described in commit e18500e was incorrectly labeled M1.3. It was a separate exploratory baseline. The original M1.3 implementation, feature list, training split and coefficients remain unverified. Do not publish results under that version until a dated source or saved model links the version to a reproducible specification and its predictions have been checked.

### Historical evidence

- The archived heldout_predictions(1).csv covers 2016–17 through 2024–25. It contains several variants including broad_neighbor_smoothed, broad_current_flags, baseline and shot_only. No column identifies M1.3. The accompanying model_findings.md describes five folds split by player, separate RS and PO estimation and resolved shooting FTA including and-ones.
- [The award-only experiment](https://github.com/Mioraka/NBA_Expected_FT_Model/pull/1) has distinct specifications. Recorded shot types, Synergy possession types and NBA tracking reports represent different information. Their availability does not establish which inputs M1.3 used.
- Historical labels can differ from the PBP Stats series. For example, LeBron James in 2023–24 has 348 shooting FTA in the archived held-out file and 362 in the player partition. Keep targets and predictions paired within a source.

### Adjusted drives and tracking benchmark, December 13, 2026

Use [the tracking script](scripts/tracking_benchmark.py) with Python, pandas, NumPy, SciPy and PyArrow. For the reported estimates use PBP Impact Stats revision 76a6ff45e23009c9e750984fd1c6c41870f80f28.

```bash
python scripts/tracking_benchmark.py ../pbp_impact_metrics/data > comparison.csv
python scripts/tracking_benchmark.py ../pbp_impact_metrics/data --validate
```

The primary **full** benchmark combines the zone and playtype features below with five tracking predictors. Load each report from `data/player_tracking/{report}/YYYY-YY_RS.csv.gz`. Use each report's own GP. FGA/G comes from (fg2a + fg3a) / gp in the shooting FTA partition.

- Drives. Adjusted drives = drives − drive_passes − drive_tov. This equals drives × (1 − pass fraction − turnover fraction) using unrounded fractions for positive drives. Use counts to avoid rounding and to handle zero drives. Divide adjusted drives per tracked game by FGA/G. These residual drives can include non-shot outcomes.
- PullUpShot and CatchShoot. Divide each report's FGA per game by FGA/G separately.
- Passing. Use passes made and received per game as separate features, each divided by 50 to set the scale under regularization. This scale is a modeling choice.
- Exclude drive free throws, fouls, scoring and efficiency metrics. Combine overlapping profiles as predictors without adding them to shot totals. Require complete features for all comparisons. Different game cutoffs and dependence between drive outcomes and fouls limit causal interpretation.

The script returns expected shooting FTA totals for four separate fits. **ratio** is actual divided by full expected. Validation holds out NBA player IDs modulo five within each season after excluding the eight comparison players. Mean absolute errors cover 2,058 player-seasons and measure same-season estimation, not future prediction.

| Output | Features added to base | MAE in shooting FTA |
|---|---|---:|
| base | None | 23.16 |
| raw | Raw drives per game divided by FGA/G | 23.07 |
| adjusted | Adjusted drive rate only | 21.97 |
| full | Adjusted drive rate plus shooting and passing profiles | 21.68 |

### Base specification shared by all four fits

For a descriptive regular-season comparison only, join the player partitions, ShotDetail and [Synergy](https://github.com/Mioraka/pbp_impact_metrics/blob/main/data/nba_player_playtypes.csv.gz) by NBA player ID, season and phase. Use shooting_fta (fta2 + fta3) as the response. Total box-score FTA includes other attempts and is unsuitable as a substitute.

For each season from 2022–23 through partial 2026–27, fit a Poisson log-link regression. Expected shooting FTA equals (fg2a + fg3a) times exp(intercept + Xβ). Minimize summed negative log likelihood plus 5 times the sum of squared slopes. The intercept is unpenalized. This penalty is a modeling choice without historical calibration.

- X includes six ShotDetail shares (0–3, 3–10, 10–16, 16 to three-point line, arc and corner threes), normalized by classified attempts.
- The other 11 features are FGA shares for Cut, Handoff, Isolation, Misc, OffRebound, OffScreen, PRBallHandler, PRRollMan, Postup, Spotup and Transition. Sum offensive FGA over team stints, fill absent categories with zero within reported profiles, and normalize by reported playtype FGA. Reporting thresholds may omit categories. The base fit excludes tracking. All fits exclude foul rates and foul coordinates.
- Require positive attempt volume and both profiles. Exclude NBA IDs 1628983, 1629029, 1641705, 201939, 201142, 2544, 202710 and 201935 from every fit. Training counts are 437, 424, 430, 431 and 336. Divide cumulative actual by cumulative expected for combined ratios. Missing seasons are excluded.
- Source cutoffs can differ. Shares scale the observed profiles to PBP Stats attempt volume without recovering missing games. Treat current-season results as provisional. Model differences cannot isolate the effect of playtypes because the estimator and training samples also changed.

### Data sources

Paths below are relative to [PBP Impact Stats](https://github.com/Mioraka/pbp_impact_metrics). Coverage was checked on 2026-12-13 at [76a6ff4](https://github.com/Mioraka/pbp_impact_metrics/tree/76a6ff45e23009c9e750984fd1c6c41870f80f28). The 2026–27 season is partial.

| Input | Source | Coverage and use |
| --- | --- | --- |
| Actual shooting FTA | [Player partitions](https://github.com/Mioraka/pbp_impact_metrics/tree/main/data/shooting_fta) in `data/shooting_fta/YYYY-YY_{RS,PO}.parquet` | RS 2000–01 through 2025–26 from the pinned NBA_FT_Dist_Player.xlsx workbook. PBP Stats supplies 2026–27 RS (493 players) and future refreshes. All 26 completed PO partitions were missing at audit. |
| Recorded FGA by zone | [NBA ShotDetail summary](https://github.com/Mioraka/pbp_impact_metrics/blob/main/data/nba-shotdetail-player-season-shot-zones.csv) | RS 1996–97 through 2026–27 (481 current rows). All 26 target playoff seasons from 2000–01 through 2025–26 are represented. Season presence alone does not establish completeness. |
| Validation | `data/nba_player_game_logs.parquet` and [refresh status](https://github.com/Mioraka/pbp_impact_metrics/blob/main/data/freshness.json) | Check games, FGA, total FTA and common cutoff. The December 12 ShotDetail refresh succeeded. The next attempt timed out. |
| Tracking inputs | [NBA tracking manifest](https://github.com/Mioraka/pbp_impact_metrics/blob/main/data/player_tracking/historical_manifest.csv) | Four reports across 13 playoff seasons, 2013–14 through 2025–26 (52 files), plus RS and a partial 2026–27 RS snapshot. Requiring tracking would shorten the historical sample. |

### Historical playoff readiness

In PBP Impact Stats, run the [missing-season collector](https://github.com/Mioraka/pbp_impact_metrics/blob/main/nba_hub/shooting_fta.py) for the 26 completed seasons.

```bash
python -m nba_hub.shooting_fta 2025 --phase Playoffs --from-year 2000
```

The collector works newest first and skips existing partitions on retry. After a timeout or HTTP 502, check which files were saved before resuming.

- Normalize phase labels and map ShotDetail's `nba_player_id` to `player_id`. Join on season, phase and NBA player ID. Check uniqueness before joining.
- Audit unmatched rows in both directions. Players with zero recorded FGA may still draw shooting fouls. Only fill zero attempts when game logs confirm them. Missing shooting FTA remains unknown.
- Reconcile the six zones plus `unclassified_fga` to `total_fga`. Flag unclassified attempts and reconcile player totals to logs. ShotDetail's `games_with_fga` can be lower than games played.
- Confirm matching game coverage and reconcile player and team shooting-foul counts, and-ones and FTA before fitting. Record exclusions and the source revision with each run.
