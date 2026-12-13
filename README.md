# NBA_Expected_FT_Model

## M1.6 — default regular-season shooting FTA model

Run with Python, NumPy, pandas, SciPy and PyArrow. Use the PBP Impact Stats data directory.

```bash
python scripts/tracking_benchmark.py ../pbp_impact_metrics/data > m16.csv
python scripts/tracking_benchmark.py ../pbp_impact_metrics/data --validate --as-of 2026-12-13
python -m unittest discover -s scripts -p test_m16.py
```

The default CSV scores the nine M1.5 holdouts starting in 2015–16. Read
`expected` for shooting FTA, `model` for the estimator used and `ratio` for
actual divided by expected. The legacy
eight-player schema remains available with `--model 1.4`. The `--compare`
flag selects the legacy benchmark.

M1.6 retains the 75% seasonal and 25% pooled M1.5 blend and its 15 core
slopes per component. Add five full-precision shares with one-quarter of
the core ridge penalty. Divide by all available ShotDetail attempts for
that player and season. PBP Stats supplies exposure and shooting FTA.
The two attempt totals may differ.

- Turnaround hook, standard layup and combined dunk (cutting, running and standard).
- Driving finger roll layup and driving floating jump shot, each residualized
  against an intercept, adjusted drive intensity and its square using
  ordinary least squares within each season and training fold.

The [historical counts](data/processed/action_counts_2015_25.csv) summarize
the 2015–25 regular-season files from the [NBA archive](https://github.com/shufinskiy/nba_data/tree/46488f0f8e1cab58fc1256511ea808166a443a15/datasets).
Rebuild each year with `m16.summarize(export_shot_types.read_year(folder, year), year)`
and concatenate in ascending year order. Daily files in
`data/shotdetail/regular_season` take priority over `--shot-folder`, then
bundled history. Supply dated 2026.parquet for the partial season.
The latest game must be within seven calendar days of the Toronto run date
or explicit snapshot date. This check measures feed freshness only.
Use a matching snapshot for historical analysis. Missing player profiles or
stale action feeds trigger M1.5 for affected predictions. Incomplete action
profiles are excluded from M1.6 training. Invalid or duplicate events fail validation.

### Historical coverage and missing inputs

The default uses all eligible seasons starting in 2015–16. With no earlier
training season it uses the seasonal component alone. The output reports
`pool_seasons` (including the scored season) and effective `seasonal_weight`.
For example, to reproduce a 2017 start with a rolling five-season window
and a 65% seasonal weight, run

```bash
python scripts/tracking_benchmark.py ../pbp_impact_metrics/data --validate --start 2017 --window 5 --weight .65 --as-of 2026-12-13
```

- **Missing or stale action events.** Use a validated daily parquet or pass
  `--shot-folder PATH` with YEAR.parquet or historical shotdetail_YEAR.tar.xz.
  If neither is usable, the runner checks bundled 2015–25 counts. The active
  season requires dated parquet. Restore a fresh feed or use the reported
  M1.5 predictions. Never change the snapshot date to disguise an old feed.
- **Missing player action profile.** M1.5 uses the same core inputs and
  exposure. Missing historical actions exclude those rows from M1.6 fitting.
  An empty action training season at the target date triggers M1.5. If a
  selected window contains no earlier usable rows, the seasonal weight is 1.
- **Missing core files.** Both models require player shooting FTA, shot zones,
  offensive playtypes, Drives, Passing and CatchShoot. Missing individual
  profiles are omitted. Missing per-season files before the requested end
  produce a warning and a skipped season. Restore files from the same PBP
  Impact Stats snapshot. Missing shared tables, an unavailable final season
  or invalid input stops scoring. To deliberately use only completed seasons
  pass `--end 2025`. Never treat missing data as zero or carry forward a
  player's prior-season result. Inspect stderr and the CSV model column.
- **Duplicate or malformed events.** Restore the affected raw file from a
  validated source before rerunning. Do not suppress validation failures.

### Historical validation

Use [PBP Impact Stats c02262c](https://github.com/Mioraka/pbp_impact_metrics/tree/c02262cab48419bb87aef2e4e4a21602e6ba6e3c)
with the bundled counts and the matching current feed.

```bash
OPENBLAS_NUM_THREADS=1 python scripts/history_m16.py ../pbp_impact_metrics/data --as-of 2026-12-13 > errors.csv
```

The matched experiment requires complete profiles and the full period.
Five folds exclude the same player IDs from training across all seasons.
The nine comparison players remain outside validation. All fits use data
through the scored season only. This measures same-season expected shooting
FTA, not a future-season forecast. See [aggregate results](data/processed/m16_validation.csv).
Years are starting years. Window zero uses all available seasons. Windows
3, 5 and 7 include the target year. Weight is the requested seasonal fraction,
tested in .05 steps. Signed error is expected minus actual. High volume
requires 15 games and 15 FGA per game. The first season uses only local fitting.

Across 4,655 completed player-seasons, M1.6 reduced MAE from 22.911 to
22.120 vs M1.5. The paired player-cluster bootstrap 95% interval for the
change was −1.186 to −0.417 shooting FTA. Partial 2026–27 is reported separately.
Across 3,466 shared 2018–19 to 2025–26 observations with historical pooling
available for both starts, 2015 vs 2017 yielded MAE 21.153 vs 21.181
(difference interval −0.069 to +0.011). With the 2015 start, 65/35 had
the lowest grid MAE at 21.145. Its difference from 75/25 was small
(interval −0.070 to +0.052), so the default remains 75/25. Intervals use
10,000 paired resamples of player IDs and do not adjust for model selection.

Action classifications shifted. Standard layups dropped from 8.73% of
attempts in 2015–16 to 1.44% in 2025–26, while driving floaters rose
from 1.06% to 5.79%. The data cannot isolate coding changes from style.
For the within-season top fifth by layup share, M1.6 mean signed errors
were +0.16, −0.79 and −1.49 over 2015–17, 2018–21 and 2022–25 starting
years. Dropping floaters improved completed-season MAE by 0.030 but worsened
partial 2026–27 MAE by 0.023. Retain the five features pending fresh evidence.
These comparisons reuse seasons involved in model selection.

## Experimental group-specific regularization

Use the ShotDetail input below. Run the following comparisons on the four-season snapshot ending in 2025–26.

```bash
OPENBLAS_NUM_THREADS=1 python scripts/tune_shot_types.py < shot_profiles.json
node scripts/shot_types.cjs --tuned < shot_profiles.json
node scripts/shot_types.cjs --tuned --players < shot_profiles.json
```

The tuned variant multiplies the original slope penalties by 1/64 for zones, 1 for playtypes, 1/64 for tracking (including squared adjusted drives) and 1/16 for individual action types. Pooled log volume keeps its original penalty and seasonal intercepts remain unpenalized. This changes shrinkage without changing the underlying feature correlations.

The initial grid used 0.25, 1, 4 and 16. After several minimum-boundary selections the second grid used 1/64, 1/16, 1/4 and 1, giving 496 distinct combinations overall. Select by 2023–24 and 2024–25 mean absolute error (MAE), holding out players across seasons. The prior evaluation season was inspected before extending the grid, so treat the results as exploratory.

On 430 player-seasons in 2025–26, individual-action MAE fell from 24.64 to 23.55 and RMSE from 37.15 to 34.99. The paired bootstrap interval for the MAE change was −2.17 to +0.05. With 20 alternative player-fold assignments, overall MAE improved in all 20. For the 37 high-volume players it improved in only three, with average MAE increasing from 46.42 to 48.84. Keep the original penalties for high-volume comparisons pending independent validation. These splits reuse the same players and do not provide 20 independent samples.

## ShotDetail action-type experiment

This section reproduces the earlier full-action experiment. Use the [NBA ShotDetail archive](https://github.com/shufinskiy/nba_data/tree/main/datasets) regular-season shotdetail_YEAR.tar.xz files for starting years 2022 through 2025, or equivalent individual YEAR.parquet files with NBA event columns. Use the same PBP Impact Stats data revision as below.

```bash
python scripts/export_shot_types.py ../pbp_impact_metrics/data ./shots > shot_profiles.json
OPENBLAS_NUM_THREADS=1 python scripts/audit_shot_types.py < shot_profiles.json
node scripts/shot_types.cjs --audit < shot_profiles.json
node scripts/shot_types.cjs --players < shot_profiles.json
```

The exporter checks game and event keys and reconciles player attempts against the ShotDetail zone table. Preserve the existing PBP Stats exposure and shooting-FTA response. Pass --end 2026 only with a matching raw file and snapshot. The current season was unavailable for this test. The Python reader reproduced all 582 player action profiles from the 2025–26 archive. The exporter checks data/shotdetail/regular_season/YEAR.parquet from the daily refresh before the external folder. The JavaScript comparison was run from the same event counts and model inputs.

Add each lowercased ACTION_TYPE count divided by all recorded FGA to both M1.5 components, without any shooting outcomes. The seed year 2022–23 defines 48 labels and an unseen-label bucket. Keep the existing ridge penalty. Shares sum to one, so interpret predictions rather than individual slopes. The grouped alternative uses 11 technique families. The cross alternative splits those families into two-point distance bands below 4, 4 to below 10 and 10+ feet, plus threes. Missed shots without an official FGA have no action label.

All 1,753 eligible player-seasons matched zone totals. Use identical folds and nine exclusions in every fit. Development MAE for 2023–24 and 2024–25 was 21.72 baseline, 21.15 grouped, 21.05 crossed and 20.91 individual. Reserve 2025–26 for the selected action encoding. M1.5 itself previously used that season during development. This is same-season held-out player estimation.

| Sample | N | Baseline MAE | Individual MAE | Baseline RMSE | Individual RMSE |
|---|---:|---:|---:|---:|---:|
| 2025–26 | 430 | 25.78 | 24.64 | 38.59 | 37.15 |
| All three scored years | 1,282 | 23.08 | 22.16 | 34.66 | 33.38 |

### Redundancy audit

The nine-player exclusion and player folds match M1.5. Use the Python audit for the seasonal design VIF and refit both components after each removal. Drop constant columns and use generic jump shot as the reference for VIF only. For each individual technique, merge its share with generic jump shots. For adjusted drives, remove the linear and squared terms together.

Across the three historical evaluation seasons, removing tracking raised MAE by 1.77, removing playtypes by 0.72 and removing zones by 0.39. Removing adjusted drives alone raised MAE by 1.10. Keep all three groups for prediction. Individual technique shares overlap heavily with zones and tracking. Maximum VIF was 110.2 for the fourth zone contrast. Interpret individual slopes cautiously. These diagnostics exclude the extra quadratic and log exposure terms and the season intercepts. Positive removal effects indicate higher error without the feature.

## M1.5 — experimental regular-season comparison

M1.5 combines **75% seasonal** and **25% pooled** expected shooting FTA counts. Both use the M1.4 features and penalty described below with these changes.

- Seasonal component adds squared adjusted drives per FGA alongside the linear rate.
- Pooled component adds the same quadratic term, drops net passing and adds log((FGA/G)/15). Fit common slopes from 2022–23 through the season being scored, with a separate unpenalized intercept for each season. Multiply the slope penalty by the number of seasons to keep comparable regularization. Fit the seasonal component independently for each year.
- Both use the observed attempt exposure. No shot-type records enter this experiment. The first season supplies history. Output starts in 2023–24. The comparison excludes the eight M1.4 players and Scottie Barnes (1630567) from both fits across all years. The M1.4 comparator therefore differs slightly from the legacy eight-player run.

Run with the M1.4 Python dependencies and Node.js 18+ from the repository root. Use the same PBP Impact Stats revision as M1.4.

```bash
python scripts/export_m15.py ../pbp_impact_metrics/data > profiles.json
node scripts/m15.cjs < profiles.json > m15.csv
node scripts/m15.cjs --validate < profiles.json
node scripts/m15.cjs --validate --audit < profiles.json
```

Year is the season start. The CSV reports counts, per-game estimates and actual divided by M1.5 expected. Validation uses NBA player ID modulo five, withholding the entire fold in all training seasons. Each scored season includes contemporaneous training players and no later seasons. High volume uses the M1.4 definition. The audit compares separate modifications to the pooled model, including passing per 36 minutes, per 15 attempts, bounded passing, stronger zone penalties and an omitted passing term.

| Sample | Player-seasons | M1.4 MAE | M1.5 MAE | M1.4 high-volume MAE | M1.5 high-volume MAE |
|---|---:|---:|---:|---:|---:|
| Development 2023–24 to 2025–26 | 1,282 | 23.23 | 23.08 | 46.27 | 45.94 |
| Partial 2026–27 | 335 | 10.58 | 10.46 | 21.32 | 20.51 |
| Combined | 1,617 | 20.61 | 20.47 | 41.58 | 41.17 |

The blend was selected on development folds before checking partial 2026–27. Current-season data had already informed earlier feature research. Errors are in season totals, so partial-season errors have a shorter exposure. Combined RMSE fell from 32.09 to 31.58. A paired player bootstrap for the combined MAE difference included zero. Reassess after a complete independent season before promoting this model.

## M1.4 — legacy regular-season shooting FTA model

Use [tracking_benchmark.py](scripts/tracking_benchmark.py) with Python, NumPy, pandas, SciPy and PyArrow. Supply the PBP Impact Stats data directory. Results below use [revision 76a6ff4](https://github.com/Mioraka/pbp_impact_metrics/tree/76a6ff45e23009c9e750984fd1c6c41870f80f28).

```bash
python scripts/tracking_benchmark.py ../pbp_impact_metrics/data --model 1.4 > m14.csv
python scripts/tracking_benchmark.py ../pbp_impact_metrics/data --model 1.4 --validate
python scripts/tracking_benchmark.py ../pbp_impact_metrics/data --model 1.4 --validate --compare
```

With --model 1.4 the script scores the eight held-out players for 2022–23 through partial 2026–27. **m1_4** is expected shooting FTA for the season. **ratio** now equals shooting_fta / m1_4, with 1.0 representing 100%. For multiple seasons use the ratio of sums. Add `--compare` to include the earlier benchmarks. Consumers of the previous ratio should use `full_ratio` in comparison mode. That mode additionally requires PullUpShot and restricts all fits to common complete rows.

### Fourteen predictors

Fit separately by season using the penalized Poisson model described below. The response includes shooting free throws and and-ones. Use the player's two-point plus three-point attempts as exposure. Exclude other FTA, foul counts and shooting percentages from predictors.

| Block | Count | Construction |
|---|---:|---|
| Shot location | 5 | Divide each zone by total classified FGA in this order — 0–3, 3–10, 10–16, 16 to arc, above-break three, corner three. Multiply the row by the transpose of SciPy helmert(6). This retains all relative shares and removes the sum constraint. |
| Offensive playtype | 6 | Cut, Handoff, OffRebound, PRBallHandler, PRRollMan and Postup FGA divided by all 11 reported playtype FGA combined. Isolation, Misc, OffScreen, Spotup and Transition share the reference effect. Keep them in the denominator. |
| Adjusted drives | 1 | (Drives − drive passes − drive turnovers) per tracked game divided by FGA per game. |
| Catch-and-shoot adjustment | 1 | CatchShoot FGA per tracked game divided by FGA per game, minus the combined above-break and corner three shares from ShotDetail. |
| Net passing | 1 | (Passes received − passes made) per Passing game divided by 50. |

Tracking reports use their own games played. The denominator FGA per game uses the shooting FTA partition. The last two features may be negative. Ratios summarize associations with shot mix and style. They cannot isolate officiating effects.

### Validation and selection

Five folds split players by NBA ID modulo five, excluding the eight comparison players throughout. High volume requires at least 15 FGA per game and 15 games. Errors are in shooting FTA per player-season.

| Model | MAE (2,058) | RMSE | High-volume MAE (217) |
|---|---:|---:|---:|
| M1.4 | 21.34 | 33.54 | 45.79 |
| Previous full model | 21.68 | 34.58 | 47.40 |

The maximum pooled variance inflation factor was 7.1 for M1.4 versus 59.4 for the previous specification after dropping one reference column per share block. VIF depends on encoding. These folds informed feature selection, so these estimates are exploratory. Independent validation on later seasons remains outstanding. The executable covers regular seasons only.

## M1.3 provenance correction

The six-zone regression described in commit e18500e was incorrectly labeled M1.3. It was a separate exploratory baseline. The original M1.3 implementation, feature list, training split and coefficients remain unverified. Do not publish results under that version until a dated source or saved model links the version to a reproducible specification and its predictions have been checked.

### Historical evidence

- The archived heldout_predictions(1).csv covers 2016–17 through 2024–25. It contains several variants including broad_neighbor_smoothed, broad_current_flags, baseline and shot_only. No column identifies M1.3. The accompanying model_findings.md describes five folds split by player, separate RS and PO estimation and resolved shooting FTA including and-ones.
- [The award-only experiment](https://github.com/Mioraka/NBA_Expected_FT_Model/pull/1) has distinct specifications. Recorded shot types, Synergy possession types and NBA tracking reports represent different information. Their availability does not establish which inputs M1.3 used.
- Historical labels can differ from the PBP Stats series. For example, LeBron James in 2023–24 has 348 shooting FTA in the archived held-out file and 362 in the player partition. Keep targets and predictions paired within a source.

## Legacy comparison models

Use [the tracking script](scripts/tracking_benchmark.py) with Python, pandas, NumPy, SciPy and PyArrow. For the reported estimates use PBP Impact Stats revision 76a6ff45e23009c9e750984fd1c6c41870f80f28.

```bash
python scripts/tracking_benchmark.py ../pbp_impact_metrics/data --model 1.4 --compare > comparison.csv
python scripts/tracking_benchmark.py ../pbp_impact_metrics/data --model 1.4 --validate --compare
```

The previous **full** benchmark combines the zone and playtype features below with five tracking predictors. Load each report from `data/player_tracking/{report}/YYYY-YY_RS.csv.gz`. Use each report's own GP. FGA/G comes from (fg2a + fg3a) / gp in the shooting FTA partition.

- Drives. Adjusted drives = drives − drive_passes − drive_tov. This equals drives × (1 − pass fraction − turnover fraction) using unrounded fractions for positive drives. Use counts to avoid rounding and to handle zero drives. Divide adjusted drives per tracked game by FGA/G. These residual drives can include non-shot outcomes.
- PullUpShot and CatchShoot. Divide each report's FGA per game by FGA/G separately.
- Passing. Use passes made and received per game as separate features, each divided by 50 to set the scale under regularization. This scale is a modeling choice.
- Exclude drive free throws, fouls, scoring and efficiency metrics. Combine overlapping profiles as predictors without adding them to shot totals. Require complete features for all comparisons. Different game cutoffs and dependence between drive outcomes and fouls limit causal interpretation.

Comparison mode adds four legacy fits. **full_ratio** is actual divided by full expected. Validation holds out NBA player IDs modulo five within each season after excluding the eight comparison players. Mean absolute errors cover 2,058 player-seasons and measure same-season estimation, not future prediction.

| Output | Features added to base | MAE in shooting FTA |
|---|---|---:|
| base | None | 23.16 |
| raw | Raw drives per game divided by FGA/G | 23.07 |
| adjusted | Adjusted drive rate only | 21.97 |
| full | Adjusted drive rate plus shooting and passing profiles | 21.68 |

### Shared estimation and legacy feature definitions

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



## Current-season ESPN sensitivity check

Use the daily ESPN count file in the PBP repository for a separate seasonal test. No ESPN labels enter the pooled NBA action model. Run from the model repository with the latest daily counts and the reference profile sources.

```bash
python scripts/export_m15.py ../pbp_impact_metrics/data > profiles.json
OPENBLAS_NUM_THREADS=1 python scripts/espn_sensitivity.py ../pbp_impact_metrics/data < profiles.json
```

Through December 12, 2026 the ESPN report contained 64,132 shots over 364 games. Use unique normalized names and exact FGA matches to the shooting-FTA table. Equal counts alone cannot guarantee identical game coverage. The nine-player exclusion remains fixed. Over 283 matched player-seasons (25 high volume), adding ESPN type shares only to the seasonal component changed MAE from 9.940 to 9.929, RMSE from 14.100 to 14.196 and high-volume MAE from 18.89 to 18.45. Treat these as provisional sensitivity results. Keep the raw NBA and supplemental ESPN paths separate.

The historical 2022–23 through 2025–26 ingestion was also tested end to end with the Python exporter and reproduced the paired historical results. Within individual seasons, including the quadratic drive term, maximum VIF ranged from 134.6 to 210.1 after reference coding. Ridge stabilization is important even when held-out prediction error improves.
