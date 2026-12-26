# Iterating on a fixed review budget

For one round, propose one falsifiable mechanism, one alternative explanation and a prediction on a held-out set. Use the most recent paired differences and the failures of prior rounds. Keep a dated record of all trials, including losses. Make one change per branch.

1. Read the current branch and record its commit. Keep the default branch intact. Modify only the candidate policy in `policy.py` and regenerate the notebook. Keep evaluator, source revision, splits, seeds and budgets fixed.
2. The policy receives only reviewer indices and findings. Do not inspect the answer key, match records, paper IDs, outcomes or local result files inside it. Retain existing comparator definitions. Return exactly five nonduplicate indices per paper for the primary comparison. Use three and ten only to assess sensitivity.
3. Run tests and the notebook on CPU. If a source fetch fails, record the failure. Do not fabricate missing results. Store the run ID, source commit, policy diff, paired gains and losses, confidence interval, exceptions, and next question. Send only aggregate public results back to the planning model.
4. Treat higher planted-error coverage as a development signal. These controls do not measure false accusations or time saved. Before making a quality claim, use separate papers and blinded checks of evidence, unsupported criticism, severity and time. Do not tune on that final holdout.

The active audit chooses which labels to inspect during development. Its disagreement scores are not a deployment rule for automatically accepting or rejecting papers.
