"""AutoReview • 02a | 只读取审稿意见。候选排序不能读取标准答案。"""
import re
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

def shortlists(records, k=5):
    # records consists of (reviewer_index, finding) pairs. No labels or paper ID.
    owners=np.array([j for j,_ in records])
    notes=[x for _,x in records]
    v=TfidfVectorizer(stop_words='english',ngram_range=(1,2),sublinear_tf=True)
    a=v.fit_transform([(x.get('description') or '')+' '+(x.get('quote') or '') for x in notes])
    sim=(a@a.T).toarray()
    # Similarity here measures lexical overlap, not semantic agreement.
    support=np.array([np.mean([sim[i,owners==j].max() for j in set(owners) if j!=own])
                      for i,own in enumerate(owners)])
    sev={'critical':3,'major':2,'moderate':1,'minor':0}
    levels=[sev.get(x.get('severity'),0) for x in notes]
    def trace(i):
        q=(notes[i].get('quote') or '').strip()
        return (levels[i],int(bool(re.search(r'\d',q))),int(len(q)>=40))
    def fill(order,chosen=()):
        out=list(chosen)
        for j in order:
            if len(out)==k: break
            if j not in out and all(sim[j,h]<.55 for h in out): out.append(j)
        assert len(out)==k
        return out
    order=sorted(range(len(notes)),key=lambda i:(support[i],levels[i]),reverse=True)
    base=fill(order)
    prefix=base[:k-1]
    pool=[j for j in order if j not in prefix and all(sim[j,h]<.55 for h in prefix)]
    rare=[j for j in pool if support[j] <= np.median(support)]
    dissent=sorted(rare,key=lambda j:(trace(j),support[j]),reverse=True)
    serious=sorted(order,key=lambda j:(trace(j),support[j]),reverse=True)
    return {'overlap':base,'reserve_one':fill(dissent+order,prefix),
            'severity_one':fill(serious,prefix),'severity_all':fill(serious)},pool,rare
