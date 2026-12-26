"""Run offline checks with python tests.py. Pass --source to audit the public raw data."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from panel import transition, PANEL
from replay import read_archive, get_inputs, MODELS, replay
from policy import shortlists
from diagnose import X
def unit():
    t=pd.DataFrame([['absent']*24 for _ in range(4)],columns=pd.MultiIndex.from_product(
      [['first','plain_revision','discussion'],PANEL]),index=pd.MultiIndex.from_tuples(
      [('P1','A'),('P1','B'),('P2','C'),('P2','D')]))
    t.iloc[0,[0,8,16,17]]='specific'
    t.iloc[1,[0,1,8,16]]='specific'
    t.iloc[2,[1,17]]='partial'
    t.iloc[3,[12]]='specific'
    assert transition(t).delta_pp.tolist()==[50,0,-100]
    assert transition(t,True).delta_pp.tolist()==[0,0,-50]
    from active_audit import learn
    x=np.tile(np.eye(4,dtype=int),(4,1))
    for active in [True,False]:
        seen=[]
        winner,hist=learn(x,lambda i:seen.append(i) or i%4==1,active=active,seed=0)
        assert len(seen)==len(set(seen))==9 and len(hist)==3 and 0<=winner<4
    print('Offline checks passed')
def verify_source(read):
    models=[m+s for m in MODELS[:2] for s in ['', '_run2','_run3']]+[MODELS[-1]]
    for p in range(1,11):
        keys=lambda m,typ: read(f'benchmark/results/{m}/paper_{p}_{typ}.json')
        master=keys(models[0],'matched')
        for j,m in enumerate(models):
            raw=keys(m,'matched')
            assert [k['ground_truth'] for k in raw]==[k['ground_truth'] for k in master]
            assert [int(k['matched']) for k in raw]==X[p-1,j].tolist()
        assert all(keys(MODELS[2]+s,'review')['issues']==keys(MODELS[2],'review')['issues']
                   for s in ['_run2','_run3'])
        notes,_=get_inputs(read,MODELS,p)
        for k in [3,5,10]:
            ranks,_,_=shortlists(notes,k)
            assert all(len(set(ids))==k for ids in ranks.values())
            assert ranks['overlap'][:-1]==ranks['reserve_one'][:-1]==ranks['severity_one'][:-1]
    a=replay(read,5)
    assert a['unique_hits_of_100']['all']==76
    print('Source checks passed')
if __name__=='__main__':
    unit()
    if '--source' in sys.argv:verify_source(read_archive())
