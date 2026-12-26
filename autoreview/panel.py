# AutoReview • 03 | ICLR 2022：对仅一位模型提及的人类弱点，讨论是促进传播还是导致遗失？
# Wei et al., Second Opinions or Echoes? https://huggingface.co/datasets/stanjsx/llm-review-panels
# 只下载三张公开内容表，不载入论文全文，也不重新调用模型。
import pandas as pd
import numpy as np
from pathlib import Path
import urllib.request
PANEL=["gpt-5.6-terra","gemini-3.1-pro","claude-sonnet-5","deepseek-v4-flash-0731",
       "glm-5.2","qwen3.8-2.4t-a95b","grok-4.7","kimi-k3"]
def panel_tables(venue):
    assert venue in ['iclr2021','iclr2022','neurips2022']
    base='https://huggingface.co/datasets/stanjsx/llm-review-panels/resolve/main/results/'+venue+'/'
    def read(part):
        dest=Path('cached-'+venue+'-'+part.replace('/','-'))
        if not dest.exists():
            with urllib.request.urlopen(base+part,timeout=60) as r:
                dest.write_bytes(r.read())
        return dest
    w=pd.read_json(read('content/human_points.jsonl'),lines=True,dtype={'paper_id':str,'id':str})
    def labels(stage):
        return pd.read_csv(read(stage+'/coverage_labels.csv'),dtype={'paper_id':str,'id':str})
    a=labels('content')
    b=labels('discussion')
    a=a.loc[a['run'].eq(0)].assign(arm='first')
    b=b.loc[b.arm.isin(['plain_revision','discussion'])]
    keys=['paper_id','id']
    weak=w.loc[w.polarity.eq('weakness'),keys].drop_duplicates()
    z=pd.concat([a,b],ignore_index=True)
    z=z.loc[z.model.isin(PANEL)&z.recognition.isin(['specific','partial','absent'])]
    z=z.merge(weak,on=keys,validate='many_to_one')
    assert not z.duplicated(keys+['model','arm']).any(), 'ambiguous labels'
    return z.pivot(index=keys,columns=['arm','model'],values='recognition').reindex(
        columns=pd.MultiIndex.from_product([['first','plain_revision','discussion'],PANEL])).dropna()

def transition(t,strict=False):
    hit=t.isin(['specific'] if strict else ['specific','partial'])
    first=hit['first']
    n=first.sum(axis=1)
    rows=[]
    for label,idx in [('single',n==1),('multiple',n>=2),('unseen',n==0)]:
        vals={}
        for arm in ['plain_revision','discussion']:
            after=hit[arm]
            vals[arm]=after.any(axis=1)
            if label=='single':
                vals[arm+'_origin']=(after&first).any(axis=1)
                vals[arm+'_other']=(after&~first).any(axis=1)
        pts=pd.DataFrame(vals).loc[idx]
        if not len(pts):continue
        paper=pts.groupby(level=0).mean()
        delta=(paper.discussion-paper.plain_revision).to_numpy()*100
        ci=np.percentile(np.random.default_rng(20261226).choice(delta,(5000,len(delta))).mean(1),[2.5,97.5])
        rows.append(dict(group=label,n_papers=len(paper),n_points=len(pts),
                         **(paper.mean()*100).round(2).to_dict(),delta_pp=round(float(delta.mean()),2),
                         low=round(float(ci[0]),2),high=round(float(ci[1]),2)))
    return pd.DataFrame(rows)

def run_venue(venue='iclr2022'):
    t=panel_tables(venue)
    assert len(t)>0, 'no complete paired labels'
    print(venue,'complete papers',t.index.get_level_values(0).nunique(),'weaknesses',len(t))
    out=pd.concat([transition(t,strict).assign(strict=strict) for strict in [False,True]],ignore_index=True)
    out.to_csv(venue+'_transition.csv',index=False)
    print(out.round(2).to_string(index=False))
    return out
if __name__=='__main__':
    transitions=run_venue()
