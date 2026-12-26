# AutoReview · Offline committee replay

[Open the notebook in Colab](https://colab.research.google.com/github/Chi20/autoresearch/blob/autoreview-replay-20261226/autoreview/AutoReview_Committee_Replay.ipynb) · [Inspect the source](AutoReview_Committee_Replay.ipynb) · [Iteration instructions](program.md)

Run the notebook on a CPU. No model key or Drive mount is needed. This directory does not use the nanochat training setup in the parent repository.

1. The vote audit counts detected errors using a fixed, attributed 10-paper matrix.
2. The budget audit downloads pinned data, builds shortlists from the original findings without labels, then counts distinct planted errors matched by the selected findings.
3. The panel analysis compares two conditions on identical human-raised weaknesses. A mention is not a correctness verdict.
4. Active selection adapts the NeurIPS 2026 [LLM-AutoSciLab](https://github.com/scientific-discovery/LLM-AutoSciLab) variance criterion and its diverse top-k implementation. Nine training labels across three rounds choose a rule for a held-out paper. Findings outside the planted-error key are not counted as false positives.

From this directory in an isolated Python 3.11+ environment run `python -m pip install -r requirements.txt`, then `python diagnose.py`, `python replay.py`, `python active_audit.py`, `python sensitivity.py` and optionally `python panel.py` and `python flows.py`. See [NOTICE.md](NOTICE.md) for attribution.

This is an exploratory adaptation. The ten papers are the statistical units. Seeds and correlated replays do not enlarge that sample. Cross-review lexical overlap is a ranking feature, not a vote or a verified fact.

## Verification

Run `python tests.py` offline for unit checks. Run `python tests.py --source` to verify the hit matrix against its inputs. Regenerate the portable notebook with `python build_notebook.py` after source edits.

## Data assumptions

- The Dawes GitHub revision is pinned. The released match table associates a planted error to a particular finding. Equivalent findings can be undercounted if a different phrasing was matched.
- The public LLM Review Panels files are downloaded from the dataset's main revision and cached per venue. For a new snapshot use a fresh directory. The notebook uses eight models and pairs only complete (paper, weakness) records across the three stages.
- Discussion exposes the seven other first reviews with scores. Independent revision sees the paper and the reviewer's own first review. Neither condition supplies correctness labels. The paired gap is descriptive. Weaknesses with different amounts of initial support are not exchangeable.
- The procedure in `active_audit.py` adapts the public selector. A point is a finding in the union of four policies. A query reveals whether it was matched to at least one planted error. Training credits accumulate on matches. Test coverage counts distinct error IDs. These objectives can diverge.

## Outputs

Local outputs include per-paper audits, per-venue transition tables, a seed-zero active-learning trace and cross-sample sensitivity. The committed notebook is output-free. The upstream datasets and model responses are not bundled.
