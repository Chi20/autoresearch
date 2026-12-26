# AutoReview • 07 | Dropped vs recovered human-raised points
from panel import panel_tables
import numpy as np
import pandas as pd

def paired_flows(t, strict=False):
    x=t.isin(['specific'] if strict else ['specific','partial'])
    n=x['first'].sum(axis=1)
    plain=x['plain_revision'].any(axis=1)
    disc=x['discussion'].any(axis=1)
    d=disc.astype(int)-plain.astype(int)
    one=n==1
    multiple=n>=2
    gap=(d[one].groupby(level=0).mean()-d[multiple].groupby(level=0).mean()).dropna()
    rng=np.random.default_rng(20261226)
    bounds=np.percentile(rng.choice(gap.values,(5000,len(gap))).mean(1)*100,[2.5,97.5])
    by_paper=d.groupby(level=0).mean()*100
    return dict(papers=len(by_paper),points=len(t),one=int(one.sum()),
                plain_only=int((one&plain&~disc).sum()),disc_only=int((one&disc&~plain).sum()),
                gap_papers=len(gap),gap_pp=round(float(gap.mean()*100),2),
                gap_low=round(float(bounds[0]),2),gap_high=round(float(bounds[1]),2),
                all_delta_pp=round(float(by_paper.mean()),2))

def all_flows():
    records=[]
    for venue in ['iclr2021','iclr2022','neurips2022']:
        t=panel_tables(venue)
        for strict in [False,True]:
            records.append(dict(venue=venue, strict=strict, **paired_flows(t,strict)))
    result=pd.DataFrame(records)
    print(result.to_string(index=False))
    result.to_csv('panel_flows.csv',index=False)
    return result
if __name__=='__main__':
    flow=all_flows()
