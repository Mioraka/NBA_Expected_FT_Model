# NBA_Expected_FT_Model

## M1.3 — Expected shooting free throws

M1.3 estimates how many shooting free throws a player would be expected to attempt given the volume and distribution of their recorded field goal attempts (FGA). Use one row per NBA player, season and competition phase, combining team stints. Keep regular season (RS) and playoffs (PO) separate.

This page specifies the aggregate approach for historical analysis. The exact fitted coefficients, additional features and training settings have not been verified against a versioned M1.3 implementation.

### Data sources

Paths below are relative to [PBP Impact Stats](https://github.com/Mioraka/pbp_impact_metrics). Coverage was checked on 2026-12-13 at [76a6ff4](https://github.com/Mioraka/pbp_impact_metrics/tree/76a6ff45e23009c9e750984fd1c6c41870f80f28). The 2026–27 season is partial.

| Input | Source | Coverage and use |
| --- | --- | --- |
| Actual shooting FTA | [Player partitions](https://github.com/Mioraka/pbp_impact_metrics/tree/main/data/shooting_fta) in `data/shooting_fta/YYYY-YY_{RS,PO}.parquet` | RS 2000–01 through 2025–26 from the pinned NBA_FT_Dist_Player.xlsx workbook. PBP Stats supplies 2026–27 RS (493 players) and future refreshes. All 26 completed PO partitions were missing at audit. |
| Recorded FGA by zone | [NBA ShotDetail summary](https://github.com/Mioraka/pbp_impact_metrics/blob/main/data/nba-shotdetail-player-season-shot-zones.csv) | RS 1996–97 through 2026–27 (481 current rows). All 26 target playoff seasons from 2000–01 through 2025–26 are represented. Season presence alone does not establish completeness. |
| Validation | `data/nba_player_game_logs.parquet` and [refresh status](https://github.com/Mioraka/pbp_impact_metrics/blob/main/data/freshness.json) | Check games, FGA, total FTA and common cutoff. The December 12 ShotDetail refresh succeeded. The next attempt timed out. |
| Optional tracking | [NBA tracking manifest](https://github.com/Mioraka/pbp_impact_metrics/blob/main/data/player_tracking/historical_manifest.csv) | Four reports across 13 playoff seasons, 2013–14 through 2025–26 (52 files), plus RS and a partial 2026–27 RS snapshot. Requiring tracking would shorten the historical sample. |

### Aggregate methodology

1. **Target.** Use `shooting_fta = fta2 + fta3`. Include one attempt for each and-one. The source already accounts for these attempts. Exclude `other_fta` and retain negative residuals for audit. Box-score FTA includes other foul types and cannot substitute for the target.
2. **Predictors.** Use official attempt counts in `0_3_fga`, `3_10_fga`, `10_16_fga`, `16_to_3p_fga`, `arc_3_fga` and `corner_3_fga` for the available six-zone specification. Check the zone definitions against the fitted model before applying saved coefficients. Finer boundaries require individual shot records. Do not distribute coarse counts across finer zones by assumption.
3. **Estimation.** For each season and phase, regress observed player shooting FTA on zone attempt counts across players. The baseline expectation is the sum of attempts times fitted coefficients.

$$
\widehat{\mathrm{ShootingFTA}}_{i,s,p}
= \sum_z \mathrm{FGA}_{i,s,p,z}\,\widehat{\beta}_{s,p,z}
$$

Here i identifies the player, s the season, p the phase and z the zone. Each coefficient estimates the change in expected shooting FTA per additional recorded attempt in that zone, holding other zone counts fixed. These coefficients describe associations across players. They do not measure the observed probability of a foul at a particular location.

**Shooting-foul locations are optional.** The regression uses each player's total shooting FTA as the response. A missed shot that draws free throws can contribute to the response without appearing as an official FGA. No foul coordinates or reconstructed attempts are required. Event locations can independently validate the estimates.

4. **Evaluation.** Report actual minus expected shooting FTA. Positive values indicate more shooting attempts at the line than predicted. For predictive evaluation, hold out players from training and report sample sizes and error separately by phase. Label any RS coefficients applied to PO as an RS benchmark. Estimating PO coefficients and evaluating PO residuals both require actual playoff shooting FTA.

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
