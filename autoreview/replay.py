# AutoReview • 02b | 固定每篇 k 条，按公开匹配结果离线核算命中了多少个不同的植入错误
import json, io, zipfile, urllib.request, itertools, os
from pathlib import Path
import numpy as np
from policy import shortlists
REVISION='3d9188343eebd4312d3bfbde6822cfa4eaf32fb4'
REPO='Dawes-Institute/ai-peer-review-benchmark'
MODELS=["openai_gpt54_no_reasoning","claude_opus_no_thinking","gemini_pro"]

def read_archive():
    cached=Path('dawes-'+REVISION+'.zip')
    if not cached.exists():
        url=f'https://codeload.github.com/{REPO}/zip/{REVISION}'
        with urllib.request.urlopen(url,timeout=90) as r: data=r.read()
        if not zipfile.is_zipfile(io.BytesIO(data)): raise ValueError('Expected a GitHub zip')
        cached.write_bytes(data)
    z=zipfile.ZipFile(cached)
    root='ai-peer-review-benchmark-'+REVISION+'/'
    return lambda path:json.loads(z.read(root+path))

def get_inputs(read,models,paper):
    notes=[]; keys=[]; truth=None
    for owner,model in enumerate(models):
        prefix=f'benchmark/results/{model}/paper_{paper}_'
        issues=read(prefix+'review.json')['issues']
        matched=read(prefix+'matched.json')
        gt=[m['ground_truth'] for m in matched]
        assert len(gt)==10 and (truth is None or truth==gt)
        truth=gt
        local=[set() for _ in issues]
        for j,m in enumerate(matched):
            if m['matched']:
                assert m['matched_finding'] in issues
                for i,x in enumerate(issues):
                    if x==m['matched_finding']:local[i].add(j)
        notes.extend((owner,x) for x in issues)
        keys.extend(local)
    return notes,keys

def replay(read,k,models=MODELS):
    rows=[]
    for p in range(1,11):
        notes,keys=get_inputs(read,models,p)
        ranks,pool,rare=shortlists(notes,k)
        def hit(ids):return set().union(*(keys[i] for i in ids))
        scores={method:len(hit(ids)) for method,ids in ranks.items()}
        prefix=ranks['overlap'][:-1]
        for name,choices in [('random_one',pool),('random_rare',rare or pool)]:
            scores[name]=float(np.mean([len(hit(prefix+[i])) for i in choices]))
        scores['gain']=len(hit(ranks['reserve_one'])-hit(ranks['overlap']))
        scores['loss']=len(hit(ranks['overlap'])-hit(ranks['reserve_one']))
        scores['all']=len(hit(range(len(notes))))
        rows.append(scores)
    totals={key:round(sum(r[key] for r in rows),3) for key in rows[0]}
    delta=np.array([r['reserve_one']-r['overlap'] for r in rows])
    rng=np.random.default_rng(20261226)
    ci=np.percentile(rng.choice(delta,(20000,10)).sum(1),[2.5,97.5]).tolist()
    return dict(k=k,unique_hits_of_100=totals,paired_ci_pp=ci,papers=rows)

def run_replay(reader):
    output=[replay(reader,k) for k in (5,3,10)]
    for a in output:
        print('k =',a['k'],a['unique_hits_of_100'],'95% interval (pp)',a['paired_ci_pp'])
    Path('shortlist_audit.json').write_text(json.dumps(output,indent=2))
    return output

if __name__=='__main__':
    results=run_replay(read_archive())
