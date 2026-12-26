# AutoReview • 01 | 已知错误的票数诊断，严禁把这些真值用于意见排序
# 数据源 https://github.com/Dawes-Institute/ai-peer-review-benchmark
# 仅重放公开的 _matched.json，不发起模型调用。每行一篇、每列一次审稿、每位一个植入错误。
import itertools as it
import numpy as np
import json
from pathlib import Path
SOURCE = '3d9188343eebd4312d3bfbde6822cfa4eaf32fb4'
NAMES = ['GPT-5.4 no reasoning', 'Opus 4.6 no thinking', 'Gemini 3.1 Pro']
MATRIX = [
    ["1111111101","0110111111","0011111001","0111101011","1011111011","1111111011","1111111001"],
    ["0101111110","0101111000","0111110000","0101110100","0101110100","0101111100","0000111000"],
    ["0000011010","0000011010","0010001010","0100101010","0101101010","0110011010","0010001001"],
    ["1110011011","1110110011","1110111111","1010110111","1010110110","1010110110","1010000111"],
    ["1101000111","1101000111","1101001101","0100001011","0100001010","0101001011","1000000010"],
    ["1100111101","1100110101","1100111101","1100111101","1100111101","1101111101","1100110001"],
    ["1010010101","0010010111","1010000101","1010110101","1010110101","1010110101","0010100001"],
    ["0111010110","0111110110","1111110110","1111110111","0101100110","0111000110","0111000110"],
    ["1110110001","1110100101","1110100001","1111100000","1101110010","1111100001","1100100011"],
    ["1110000100","1111001100","1111000100","1101100100","1101100100","1111100100","1011000000"],
]
X = np.array([[[int(x) for x in v] for v in row] for row in MATRIX])
assert X.shape==(10,7,10) and X.sum(axis=(0,2)).tolist()==[60,59,58,59,56,62,42]
def panel_stats(panel):
    votes=X[:,list(panel),:].sum(axis=1)
    return np.column_stack([(votes>=1).mean(1), (votes>=2).mean(1), (votes==1).mean(1)])*100
def paired_paper_ci(diffs):
    rng=np.random.default_rng(20261226)
    return np.percentile(rng.choice(diffs,(20000,len(diffs))).mean(1),[2.5,97.5])
same=[(0,1,2),(3,4,5)]
mix=[a for a in it.combinations(range(6),3) if a not in same]
# 各次审稿在两组的边际出现概率均为 1/2，委员会数不作为独立样本数。
assert len(mix)==18 and all(sum(i in p for p in mix)==9 for i in range(6))
H=np.mean([panel_stats(p) for p in same],axis=0)
M=np.mean([panel_stats(p) for p in mix],axis=0)
T=panel_stats((0,3,6))
print('每组 3 份审稿 | ≥1 票覆盖、≥2 票覆盖、仅 1 票覆盖 (%)')
summary={}
for name,a in [('同模型三次取组均值',H),('两模型混合取组均值',M),('三模型各取首次',T)]:
    print(name, np.round(a.mean(0),2))
    summary[name]=a.mean(0).round(4).tolist()
for j,name in enumerate(['≥1','≥2','仅1']):
    d=(M-H)[:,j]
    print(name,'混合减同模型 (pp)',round(d.mean(),2),'按论文重抽样 95% 区间',paired_paper_ci(d).round(2))
    summary[name]={'difference_pp':round(float(d.mean()),4),'by_paper':d.round(3).tolist(),
                   'ci':paired_paper_ci(d).round(3).tolist()}
print('注意：只统计命中已知错误。没有误报、耗时或人类效用标签。')
Path('vote_audit.json').write_text(json.dumps({'source':SOURCE,'summary':summary},ensure_ascii=False,indent=2))
