# AGENTS.md

Notes for coding agents and contributors. [README.md](README.md) is the overview and [docs/findings.md](docs/findings.md)
the results (§23-§25); read the findings before making a claim about a unit.

## Boundaries

- A standalone repository (`stdlogits/relict-experiment`), checked out beside a checkout of neuron-lens (its sibling
  directory, `../neuron-lens`). It depends on the [neuron-lens](https://github.com/stdlogits/neuron-lens) package for the
  catalog (`neuron_lens.catalog`: tables, documents, kept tokens, from that checkout's local copy), the residual's
  metric, a layer's poles and named weights. The one path into the checkout itself is `secondary_modes.in_edges`, which
  runs its `scripts/16_edges.py` (`NEURON_LENS_ROOT`, by default the sibling). It imports no other experiment and reads none
  of their runtime artifacts, which is what keeps it standalone.
- §23-§25 keep neuron-lens's global section numbers: its code, figures and Hub cards cite "findings §N", and its findings
  index says these sections live here. A new result folds into its section or takes the next free number of that
  index, never a reused one. Findings record what was measured (setup, results with controls, limits), without dates,
  run costs or earlier versions.
- §23's scripts read the released lenses at a pinned revision (`RS_LENSES`, the lenses §23 used). Move the pin only
  with a rerun and the findings updated to match. A read vector for the R-lens comes from `neuron_lens.mlp_neurons.poles`
  with the lens (`J=`) or from `metric.read_metric`, as the catalog's `read_R` does.
- Compact results in `data/summary/`; everything else under `data/` is ignored. `data/relict-baseball/` and
  `data/polysemantic-colorado/` hold §23's exploratory scripts and outputs (untracked, with paths into a neuron-lens
  checkout); the formal checks are `scripts/baseball_glucose.py` and `scripts/colorado_tornado.py`.
- README, docs and comments name people only by the credit handles, and no hosts, machines or local paths: the
  repository may be published.

## Runtime

Scripts run from the repository root. The parts that load a model run in its half dtype on CUDA or MPS, one GPU process
per GPU; on a shared machine a job you didn't start isn't yours to stop or run beside. The long parts
(`secondary_modes.py measure`, `relict.py step`, `mixed_units.py probe`) save as they go or per checkpoint and skip what
is done when rerun: run them detached, logging to `logs/`. The judges spend Batch API money; `test` runs a few cards
synchronously before a `submit`.
