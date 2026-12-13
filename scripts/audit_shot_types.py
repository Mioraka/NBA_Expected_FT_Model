"""Paired action-type ablations for export_shot_types.py JSON. Use OPENBLAS_NUM_THREADS=1."""
import json
import sys
import numpy as np
import pandas as pd
from scipy.linalg import solve

HELD = {201935,202710,1629029,201142,201939,1641705,1628983,2544,1630567}
BASE = ['zone'+str(i) for i in range(1,6)] + [
    'cut','handoff','off_rebound','handler','roller','post','drives','catch','passing']
PLAY = BASE[5:11]


def design(payload):
    counts = payload['counts']
    keys = sorted({k.split('|')[0] for r in counts['2022'].values() for k in r})
    rows = []
    for r in payload['rows']:
        if r['id'] in HELD:
            continue
        shots = counts[str(r['y'])][str(r['id'])]
        total = sum(shots.values())
        if not total or total != r.get('zone_fga',total):
            raise ValueError('ShotDetail attempt mismatch')
        shares = dict.fromkeys(keys+['unseen'],0.)
        for label,n in shots.items():
            t = label.split('|')[0]
            shares[t if t in shares else 'unseen'] += n/total
        rows.append({**r, **dict(zip(BASE,r['x'][1:],strict=True)),**shares})
    return pd.DataFrame(rows),keys+['unseen']


def diagnostics(d,actions):
    # Remove constant categories and the most frequent reference for diagnostics only.
    ref = d[actions].mean().idxmax()
    x = d[BASE+actions].drop(columns=ref)
    x = x.loc[:,x.std()>1e-12]
    corr = x.corr()
    print('reference',ref,'rank',np.linalg.matrix_rank(corr),'of',len(x.columns))
    print('largest absolute correlations')
    print(corr.where(np.triu(np.ones(corr.shape),1).astype(bool)).stack().abs().nlargest(8))
    if np.linalg.matrix_rank(corr)==len(corr):
        print('VIF',pd.Series(np.diag(np.linalg.inv(corr)),index=x.columns).nlargest(12))


def predict(d,year,pooled,drop,multipliers=None):
    season = d.y.to_numpy()
    first = 2022 if pooled else year
    ns = year-first+1
    features = d.drop(columns=list(drop)).copy()
    if 'drives' in features:
        features['squared'] = features.drives**2
    if pooled:
        features['volume'] = np.log(d.f/d.gp/15)
    cols = [k for k in features if k not in ('x','id','y','f','gp','min','Y','zone_fga','passing' if pooled else '')]
    X = np.column_stack([season[:,None]==np.arange(first,year+1), features[cols].to_numpy(float)])
    penalty = np.diag(np.r_[np.zeros(ns),[10*ns*(multipliers or {}).get(k,1.) for k in cols]])
    out = np.zeros(len(d))
    for k in range(5):
        test = d.id.to_numpy()%5==k
        train = ~test & (season>=first) & (season<=year)
        t = X[train]
        f = d.f.to_numpy()[train]
        actual = d.Y.to_numpy()[train]
        b = np.r_[np.full(ns,-1.5),np.zeros(len(cols))]
        for _ in range(60):
            m = f*np.exp(t@b)
            step = solve(t.T@(m[:,None]*t)+penalty,t.T@(m-actual)+penalty@b,assume_a='pos')
            b -= step/max(1,np.abs(step).max())
            if np.abs(step).max()<1e-9:
                break
        else:
            raise RuntimeError('No convergence')
        idx = test & (season==year)
        out[idx] = d.f.to_numpy()[idx]*np.exp(X[idx]@b)
    return out[season==year]


def audit(d,actions):
    years = sorted(d.y.unique())[1:]
    score = d[d.y>2022].sort_values('y',kind='stable')
    high = (score.f/score.gp>=15)&(score.gp>=15)
    def error(drop):
        return np.concatenate([.75*predict(d,y,False,drop)+.25*predict(d,y,True,drop)
                               for y in years])-score.Y.to_numpy()
    ref = error([])
    print('Full MAE RMSE high',np.abs(ref).mean(),np.sqrt(np.mean(ref**2)),np.abs(ref[high]).mean())
    tests = {'all actions':actions,'all playtypes':PLAY,'all tracking':BASE[-3:],'zones':BASE[:5],
             'tracking and playtypes':BASE[5:],'catch and passing':BASE[-2:]}
    tests.update({k:[k] for k in BASE[5:]})
    # Merge each action with generic jump shots to test its distinct contribution.
    result = []
    for name in list(tests)+[k for k in actions if k not in ('jump shot','unseen')]:
        if name in tests:
            e = error(tests[name])
        else:
            old = d['jump shot'].copy()
            d['jump shot'] = old+d[name]
            e = error([name])
            d['jump shot'] = old
        diff = np.abs(e)-np.abs(ref)
        result.append([name,diff.mean(),diff[high].mean(),*[diff[score.y==y].mean() for y in years]])
    print(pd.DataFrame(result,columns=['removed','delta','high',*years]).round(4).to_string(index=False))


if __name__ == '__main__':
    data, labels = design(json.load(sys.stdin))
    diagnostics(data,labels)
    audit(data,labels)
