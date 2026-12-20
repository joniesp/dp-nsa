# Results

`paper/` holds the per-seed results behind every table and figure of the paper: one row per dataset, method, configuration and seed (100–104). They are the input of `scripts/reproduce.py` and the reference of the tests.

Re-running an experiment writes to `runs/` (or to `$DPNSA_RESULTS`), never to `paper/`.

`revision/` holds the result set of the revised manuscript (December 2026), assembled by
`analysis/build_revision_results.py` from the frozen revision runs (`frozen_20261204`,
archived on Zenodo with its SHA256 sums), and `revision/r2/` the runs added for
reviewers 2 and 3 (`config/r2_jobs.txt`), with `SHA256SUMS`. `paper/` is left as
submitted.
