"""Player-fold penalty comparison. Pipe export_shot_types.py JSON into this script."""
import itertools
import json
import sys

import numpy as np
from audit_shot_types import BASE, PLAY, design, predict


def errors(d, actions, weights, years):
    # Apply group weights to ridge penalties in the original feature units.
    # The drive group includes its quadratic term. Volume stays fixed.
    groups = (BASE[:5], PLAY, BASE[11:]+['squared'], actions)
    mult = {name: value for names, value in zip(groups, weights) for name in names}
    return np.concatenate([
        .75*predict(d,y,False,[],mult) + .25*predict(d,y,True,[],mult)
        - d.loc[d.y.eq(y),'Y'].to_numpy() for y in years
    ])


def scores(d, e, years):
    rows = d[d.y.isin(years)].sort_values('y',kind='stable')
    high = (rows.f/rows.gp>=15)&(rows.gp>=15)
    return np.array([np.mean(abs(e)), np.mean(e**2)**.5, np.mean(abs(e[high]))])


def bootstrap(e, ref):
    delta = abs(e)-abs(ref)
    rng = np.random.default_rng(42)
    means = rng.choice(delta,(5000,len(e))).mean(axis=1)
    return np.quantile(means,[.025,.975])


def run(payload):
    d, actions = design(payload)
    dev = [2023,2024]
    test = [2025]
    baseline = (1,)*4
    grid = (.015625,.0625,.25,1,4,16)
    results = {}
    for weights in sorted(set(itertools.product(grid[:4], repeat=4)) | set(itertools.product(grid[2:], repeat=4))):
        results[weights] = scores(d, errors(d,actions,weights,dev),dev)
    best = min(results,key=lambda w:results[w][0])
    uniform = min((w for w in results if len(set(w))==1),key=lambda w:results[w][0])
    print('Weights: zones, playtypes, tracking, actions. Scores: MAE, RMSE, high-volume MAE')
    ref = errors(d,actions,baseline,test)
    for name,w in [('default',baseline),('uniform',uniform),('grouped',best)]:
        e = errors(d,actions,w,test)
        print(name,w,'development',results[w],'2025-26',scores(d,e,test),'MAE change CI',bootstrap(e,ref))
    repeats = []
    ids = np.unique(d.id)
    for seed in range(20):
        r = d.copy()
        # Only the fold allocator uses id after design() excludes the nine players.
        r.id = r.id.map(dict(zip(ids,np.random.default_rng(seed).permutation(len(ids)))))
        repeats.append([scores(r, errors(r,actions,w,test),test) for w in (baseline,best)])
    repeats = np.array(repeats)
    print('Repeat means', repeats.mean(axis=0), 'wins', (repeats[:,1]<repeats[:,0]).sum(axis=0))
    for i in range(4):
        w = min((w for w in results if all(v==1 for j,v in enumerate(w) if j!=i)),
                key=lambda w:results[w][0])
        print('single group',i,w,results[w])


if __name__ == '__main__':
    run(json.load(sys.stdin))
