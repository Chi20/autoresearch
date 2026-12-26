# Iterating on a fixed review budget

For one round, propose one falsifiable mechanism, one alternative explanation and a prediction on a held-out set. Use the most recent paired differences and the failures of prior rounds. Keep a dated record of all trials, including losses. Make one change per branch.

1. Read the current branch and record its commit. Keep the default branch intact. Modify only the candidate policy in `policy.py` and regenerate the notebook. Keep evaluator, source revision, splits, seeds and budgets fixed.
2. The policy receives only reviewer indices and findings. Do not inspect the answer key, match records, paper IDs, outcomes or local result files inside it. Retain existing comparator definitions. Return exactly five nonduplicate indices per paper for the primary comparison. Use three and ten only to assess sensitivity.
3. Run all tests and experiments in Google Colab using a CPU runtime. Keep the saved notebook outputs as the execution record. If a source fetch fails, record the failure. Do not fabricate missing results. Store the run ID, source commit, policy diff, paired gains and losses, confidence interval, exceptions, and next question. Send only aggregate public results back to the planning model.
4. Treat higher planted-error coverage as a development signal. These controls do not measure false accusations or time saved. Before making a quality claim, use separate papers and blinded checks of evidence, unsupported criticism, severity and time. Do not tune on that final holdout.

The active audit chooses which labels to inspect during development. Its disagreement scores are not a deployment rule for automatically accepting or rejecting papers.

## Execution and round selection

Use a conversation to find literature, propose falsifiable hypotheses, critique a design and interpret saved outputs. Never execute or simulate an experiment in a conversation. Run every experiment and replication in Colab, including additional samples, ablations and stopping diagnostics. Only call an experiment complete after its Colab cell has finished and the output is saved. Report unavailable experiments as pending.

[Run the round audit in Colab](https://colab.research.google.com/github/Chi20/autoresearch/blob/723b4b3e3f1e2368a78e74b92af1a44d3eafc13e/autoreview/AutoReview_Stance_Audit.ipynb). Save a copy, select CPU, then run all eight code cells in order. Save the notebook with its outputs. The final cell creates AutoReview_results.zip in the runtime file pane. Download it before disconnecting if the per-seed records are needed.

- The existing replay simulates the choice of which development labels to query. In the growing-budget run one update uses three new labels per training fold. In the fixed-budget run compare one batch of nine, three batches of three and nine batches of one. A scoring plateau can coexist with worse coverage. Check fixed policies, random selection, ties and switching.
- A discussion round needs a new revision of the same evidence. The released independent-revision and peer-discussion arms are parallel alternatives. They do not constitute two consecutive discussion rounds.
- For a future pilot compare a zero-discussion control with one, two and three revision rounds at matched inference and human-review budgets. Keep independent resampling and a changed prompt as controls. Track verified distinct issues, false accusations, and review time. Freeze a rule on development papers before validating it on fresh papers.
