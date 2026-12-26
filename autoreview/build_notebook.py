"""Compile a source-only, portable notebook from the review experiment modules."""
from pathlib import Path
import json
root=Path(__file__).parent
cells=[]
def add(text,code=False):
    c=dict(id=f'replay-{len(cells):02d}',cell_type='code' if code else 'markdown',
           metadata={},source=(text.rstrip()+'\n').splitlines(keepends=True))
    if code:
        c.update(execution_count=None,outputs=[])
        compile(text,c['id'],'exec')
    cells.append(c)
def source(file):
    s=(root/file).read_text()
    return '\n'.join(line for line in s.splitlines()
                     if not line.startswith(('from replay import','from policy import','from panel import')))+'\n'
add("""# AutoReview | Committee replay
Run on a CPU in Colab, in order. The notebook analyzes released records only. No API keys, login tokens, Drive mount or GPU are required for the computations. The GitHub snapshot and the public Hugging Face tables are downloaded as data, not executed.

The key question is what survives aggregation under a fixed budget. The two data sources measure different outcomes. A match to a planted error is not the same as a mention of a human concern. An unmatched finding is not automatically a false alarm.
""")
add("""## 1 · Votes on known errors
The first six runs form two repeated-model panels and 18 mixed panels with the same marginal weighting over runs. The separate three-model panel uses the first run of each model. Its majority count is an oracle diagnostic. Each paper contributes ten errors. Resample papers, not groups of votes.""")
add(source('diagnose.py'),True)
add("""## 2 · Shortlists without access to answers
The primary budget is five findings per paper. Each method removes near-duplicates. Cross-review TF-IDF similarity proxies overlap. The reserved last slot uses low overlap, severity and quote features. The baseline severity feature also uses quote features as tie-breakers. For random last slots we compute exact expectations. One released matched finding per reviewer and error may undercount equivalent phrasings. Only the evaluator sees the matched-error key.""")
add(source('policy.py')+'\n'+source('replay.py'),True)
add("""## 3 · Revisions of human-raised weaknesses
Use the first review from run zero, then compare independent revision and discussion on exactly the same weaknesses. Keep points with complete labels for all eight models across all three stages. For each group, average within each paper first. The confidence interval resamples papers. Primary labels include specific and partial recognition. Strict results require specific recognition at all stages, so group membership can change. Origin is the original proposer, other means at least one of the remaining seven. These events can overlap.""")
add(source('panel.py'),True)
add("""## 4 · Choosing the next audit
This adaptation of [LLM-AutoSciLab](https://github.com/scientific-discovery/LLM-AutoSciLab) replaces continuous experiments with binary recommendations from four policies. Batch selection uses weighted prediction variance and the upstream diverse top-k procedure. The fixed alternative is uniform sampling in the same union of candidate findings. Both methods query nine labels on the training papers. Policy selection is repeated across ten held-out papers and 100 seeds. This is exploratory, not an independent confirmation or a reproduction of the full original system.""")
add(source('active_audit.py'),True)
add("""## 5 · Cross-venue checks
Apply the same method to two additional venues. If a download fails, rerun this cell after network access returns.""")
add("""for dataset in ['iclr2021','neurips2022']:
    check=run_venue(dataset)""",True)
add("""## 6 · Sensitivity to reviewer sampling
Vary the GPT and Opus runs. Keep Gemini Pro fixed because its three sets of issue lists are identical in this snapshot. The nine combinations reuse the same papers and are not independent observations.""")
add(source('sensitivity.py'),True)
add('''## 7 · Gains and losses
For first-round singleton points, count points retained only after independent revision or only after discussion. Compare changes in retention across singleton and multi-proposer points on the same papers, with a paper-cluster bootstrap. This is a descriptive difference between groups with different starting support. All-delta reports the net change across all human weaknesses, including those previously missed.''')
add(source('flows.py'),True)
add((root/'NOTICE.md').read_text())
doc=dict(nbformat=4,nbformat_minor=5,cells=cells,metadata={'kernelspec':{'name':'python3','display_name':'Python 3','language':'python'},'language_info':{'name':'python'}})
(root/'AutoReview_Committee_Replay.ipynb').write_text(json.dumps(doc,ensure_ascii=False,indent=1)+'\n')
