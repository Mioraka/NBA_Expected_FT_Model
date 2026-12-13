"""Current-season ESPN-only technique test. Keep pooled M1.5 slopes unchanged."""
import json
import sys
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
from audit_shot_types import BASE, HELD, predict


def key(name):
    return ''.join(c for c in unicodedata.normalize('NFKD',str(name).lower()) if c.isalnum())


def unique_ids(df, id_col):
    return df[df.groupby('key')[id_col].transform('nunique') == 1]


def main():
    root = Path(sys.argv[1])
    rows = pd.DataFrame(json.load(sys.stdin))
    y = rows.y.max()
    espn = pd.read_csv(root/'shot_types_espn'/f'{y}.csv.gz')
    espn = espn[espn.season_phase.eq('regular_season') & espn.player.notna()].copy()
    espn['key'] = espn.player.map(key)
    counts = unique_ids(espn,'athlete_id_1').pivot_table(index='key',columns='type_text',
                                                       values='fga',aggfunc='sum',fill_value=0)
    zones = pd.read_csv(root/'nba-shotdetail-player-season-shot-zones.csv')
    z = zones[zones.season_phase.eq('regular_season') & zones.season_end_year.eq(y+1)].copy()
    z['key'] = z.player.map(key)
    names = unique_ids(z,'nba_player_id').set_index('nba_player_id').key
    totals = counts.sum(axis=1)
    match = rows.id.map(names)
    keep = ~rows.id.isin(HELD) & (rows.y.lt(y) | rows.f.eq(match.map(totals)))
    d = rows.loc[keep].copy()
    d[BASE] = np.array(d.pop('x').tolist())[:,1:]
    shares = counts.div(totals,axis=0).add_prefix('espn_')
    test = d.y.eq(y)
    extra = shares.reindex(match.loc[d.index]).set_axis(d.index).fillna(0)
    extra.loc[~test] = 0
    pooled = predict(d,y,True,[])
    targets = d.loc[test]
    high = (targets.f/targets.gp>=15)&(targets.gp>=15)
    print('matched and high volume',len(targets),high.sum())
    for name, inputs in [('M1.5',d),('M1.5 + ESPN seasonal',pd.concat([d,extra],axis=1))]:
        e = .25*pooled + .75*predict(inputs,y,False,[]) - targets.Y
        print(name,e.abs().mean(),np.sqrt((e**2).mean()),e[high].abs().mean())


if __name__ == '__main__':
    main()
