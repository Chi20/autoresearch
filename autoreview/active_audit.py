# AutoReview • 04 | Active selection for an offline, fixed-budget review audit
# Source of diverse_top_k: LLM-AutoSciLab, autoscilab/al/selector.py
# https://github.com/scientific-discovery/LLM-AutoSciLab/blob/467fa184ba537d26b2228ee3f3a8c052d9bfca58/autoscilab/al/selector.py
# Adaptation: standalone function. Use finite shortlist predictions, no equation fitting.
"""
MIT License

Copyright (c) 2026 LLM-AutoSciLab authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

"""
import numpy as np
import pandas as pd
from replay import MODELS, get_inputs, read_archive
from policy import shortlists

def diverse_top_k(
    candidates: np.ndarray,
    scores: np.ndarray,
    k: int,
) -> list[int]:
    """
    Select k diverse high-scoring candidates.
    Uses a greedy approach: pick best, then pick next-best that's
    sufficiently different (L2 distance in normalized space > threshold).
    """
    sorted_idx = np.argsort(scores)[::-1]
    selected = [int(sorted_idx[0])]
    if k == 1:
        return selected

    # Normalize candidates for distance comparison
    c_min = candidates.min(axis=0)
    c_max = candidates.max(axis=0) + 1e-12
    c_norm = (candidates - c_min) / (c_max - c_min)

    for idx in sorted_idx[1:]:
        if len(selected) >= k:
            break
        c = c_norm[idx]
        # Check minimum distance to already-selected points
        dists = [np.linalg.norm(c - c_norm[s]) for s in selected]
        if min(dists) > 0.05:  # 5% of normalized range
            selected.append(int(idx))

    # If not enough diverse points, just fill with top remaining
    if len(selected) < k:
        for idx in sorted_idx:
            if int(idx) not in selected:
                selected.append(int(idx))
            if len(selected) >= k:
                break

    return selected[:k]

METHODS=['overlap','reserve_one','severity_one','severity_all']
def make_design(records):
    """Every column represents one decision rule. Ignore labels, paper IDs and outcomes."""
    rank=shortlists(records,k=5)[0]
    return np.array([[int(i in rank[m]) for m in METHODS] for i in range(len(records))])

def learn(design, ask, *, active, seed, batches=3, batch_size=3):
    # Training unit: one reviewer finding. Each inspected item costs one label.
    # A policy that would surface a hit gets one credit. Unmatched items are not
    # classified as false positives. Compare equal numbers of label lookups.
    rng=np.random.default_rng(seed)
    available=np.flatnonzero(design.any(axis=1))
    credits=np.zeros(len(METHODS))
    log=[]
    for step in range(batches):
        a=design[available]
        if len(a)<batch_size:raise ValueError('insufficient remaining candidates')
        w=np.exp(credits-credits.max()); w/=w.sum()
        p=a@w
        if active:
            # Weighted variance of four binary predictions, with random tie breaks.
            score=p*(1-p)+rng.random(len(p))*1e-9
            pick=available[diverse_top_k(a,score,batch_size)]
        else:
            pick=rng.choice(available,batch_size,replace=False)
        obs=np.array([ask(int(j)) for j in pick],dtype=int)
        credits+=obs@design[pick]
        log.append(dict(step=step,queried=pick.tolist(),observations=obs.tolist(),
                        weights_before=w.round(5).tolist(),credits_after=credits.tolist()))
        available=available[~np.isin(available,pick)]
    winner=int(rng.choice(np.flatnonzero(credits==credits.max())))
    return winner,log

def run_active(read, seeds=100):
    designs=[];targets=[];coverage=[]
    for pid in range(1,11):
        notes,labels=get_inputs(read,MODELS,pid)
        d=make_design(notes)
        designs.append(d)
        targets.append([bool(y) for y in labels])
        coverage.append([len(set().union(*(labels[i] for i in np.flatnonzero(col)))) for col in d.T])
    rows=[]; history=[]
    for held in range(10):
        train=[j for j in range(10) if j!=held]
        # Only pass the nine training papers to the selector.
        D=np.vstack([designs[j] for j in train])
        y=np.concatenate([targets[j] for j in train])
        row={'paper':held+1,**dict(zip(METHODS,coverage[held]))}
        for active in [False,True]:
            name='active' if active else 'random'
            scores=[]
            for seed in range(seeds):
                pick,log=learn(D,y.__getitem__,active=active,seed=seed)
                assert len(set(i for record in log for i in record['queried']))==9
                scores.append(coverage[held][pick])
                if seed==0:history.append(dict(held_out=held+1,selection=name,winner=METHODS[pick],rounds=log))
            row[name]=np.mean(scores)
        rows.append(row)
    table=pd.DataFrame(rows)
    table.to_csv('active_audit.csv',index=False)
    import json
    from pathlib import Path
    Path('audit_trace_seed0.json').write_text(json.dumps(history,indent=2))
    print('LOPO | 9 training queries / fold | 5 findings / test paper | mean total hits / 100')
    print(table.drop(columns='paper').sum().round(2).to_string())
    return table

if __name__=='__main__':
    audit=run_active(read_archive())

