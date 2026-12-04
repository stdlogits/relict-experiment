# relict-experiment

Mixed units: neurons that serve two jobs sharing no feature. Where the mixing enters a unit, how common such second
jobs are, and how they arise over training: Qwen3-14B's Colorado and Tornado unit (Qwen3-32B's well-known Colorado
neuron, traced to its parent) and its baseball and blood glucose unit; a census of weight-wired second jobs across
Qwen3-8B; and the same census, and every mixed pole of OLMo 3 7B, followed through Pythia's and OLMo 3's training
checkpoints. Built on the [neuron-lens](https://github.com/stdlogits/neuron-lens) catalog (its reads, edges, labels,
top firings and activation statistics) and its lenses.

The findings are [docs/findings.md](docs/findings.md), under the section numbers neuron-lens's findings cite (§23-§25).
Read them before making a claim.

## Findings

**23. Two mixed units and their fossils: relict generalization.** Qwen3-32B is Qwen3-14B grown, its layers matching
the 14B's neuron for neuron, and its well-known Colorado neuron, which also fires on code using the Tornado web
framework, is the 14B's L31 n11703, Tornado mode included. The mode enters at L11, in a unit that fires as hard on
Tornado code as on Bolivia's Altiplano; the Colorado units after it read its write as a plateau signal and inherit a
weaker copy. That unit keeps fossils of MongoDB (its read still predicts ` bson`, 6th of 124k, and Motor, MongoDB's
driver for Tornado, drives it), yet MongoDB code doesn't drive it and removing MongoDB's directions leaves its Tornado
firing intact. This suggests relict generalization: a chain of related steps (Tornado, MongoDB, Mongolia, high
plateaus) whose middle training pruned, leaving the ends joined. A second 14B unit, L33 n4648, fires on baseball and on
blood glucose and nothing between. One of its inputs, a baseball unit at L29, fires as hard on SSH and reads a halo of
baseball's other senses (brewing, banks, `bash`, credentials), and the glucose units' reads carry the same credentials;
only SSH, and weakly yeast, still drive anything. Qwen3-8B has none of these mixes. The two cases suggest a limited
superposition: unrelated concepts that each stay legible, left side by side when later training cuts the steps between
([§23](docs/findings.md#23-two-mixed-units-and-their-fossils-relict-generalization)).

**24. Secondary modes: weights propose, contexts check.** For 2,000 of Qwen3-8B's poles, each pole's strongest weight
inputs were checked on those inputs' own top contexts and a judge said whether what they share is the pole's job. 13% of
proposed inputs drive their pole, at a median 0.35 of its peak, below its top firings. 15-33% of poles by band have an
input the judge calls unrelated (10-22% net of its false calls), 2-4% one that drives them to half their peak, and such
modes rarely spread to the units that share the pole's job. No weight-only score tells unrelated inputs from related ones
(AUROC 0.52-0.61), but the similarity of the two units' catalog labels does (0.74)
([§24](docs/findings.md#24-secondary-modes-weights-propose-contexts-check)).

**25. Secondary modes over training: Pythia and OLMo 3 7B.** On four Pythia sizes (160M-6.9B) and 13 checkpoints of
three of them, a judge calls about half of the confirmed inputs unrelated to the neuron's main job at the end (59% at
160M, 50% at 1.4B and 6.9B), most of them unrelated when the link formed too, with no net drift; the verdicts are noisy,
most of all early, so these numbers need manual review. OLMo 3 7B keeps a checkpoint every 1,000 steps. 1,268 of its
704,508 firing poles have top documents in two unrelated groups, and the two jobs reach the top 64 one at a time far more
often than two halves of one topic do. Fixed documents run at every checkpoint show neither job above chance at initialization,
both by step 1k, and the second, weaker, strengthening steadily until it reaches the top: its arrival is mostly a change in
prominence. No shared token or string falls away around it; the one trace of a common root is that a topic pole's two
groups share slightly more firing tokens in the first 8k steps than at the end. A relict path could still hide before
step 1k ([§25](docs/findings.md#25-secondary-modes-over-training-pythia-and-olmo-3-7b)).

## Layout

- `scripts/colorado_tornado.py` (§23): Qwen3-32B's L55 n11703 traced to its Qwen3-14B parent: the lineage from the
  weights, the chain's units on hand-written texts (`colorado_tornado_texts.json`) and on code files, exact splits of
  an activation over its sources, weight-only reads of the chain, and what ties the Tornado units to the bridge.
- `scripts/baseball_glucose.py` (§23): Qwen3-14B's L33 n4648 and its baseball input L29 n16174+, on
  `baseball_glucose_texts.json`, code files and random documents; the token families in their reads; and `scan`, the
  same search for mixed poles on any catalog model.
- `scripts/secondary_modes.py` (§24): the census. Weights propose each pole's inputs, the inputs' own contexts check
  them, and a judge (`secondary_modes_judge.md`, the Batch API) says whether what they share is the pole's job; then
  weight-only and label-based scores against the judge.
- `scripts/relict.py` (§25): the census across training checkpoints: top documents, context matrices, embeddings and
  a judge (`relict_judge.md`) at each checkpoint, and when each link formed.
- `scripts/mixed_units.py` (§23, §25): poles whose top documents fall into two unrelated topics, found by embedding
  them, then followed over OLMo 3 7B's checkpoints (history, a fixed panel, the writes).
- `scripts/olmo3_batches.py` (§25): OLMo 3 7B's stage-1 batches rebuilt from OLMo-core's recipe, and a check that a
  checkpoint saw them.
- `data/summary/`: the compact outputs the findings cite (logs). Bulk data goes to `data/<script>/<model>/` and is not
  tracked.

## Running

Python 3.12 or later, with a [neuron-lens](https://github.com/stdlogits/neuron-lens) checkout beside this one, installed
editable, and in it a local copy of the catalog of the model under study (`data/catalog/<model>/`, from the
[`stdlogits/neuron-lens`](https://huggingface.co/datasets/stdlogits/neuron-lens) dataset) and its activation corpora
(`data/corpus/`, `05_act_corpus.py`).

```bash
uv pip install -e ../neuron-lens
uv pip install -r pyproject.toml
```

Scripts run from this repository's root. `NEURON_LENS_MODEL` picks the model, as in neuron-lens; each part writes its
log to `data/summary/`. The parts that load a model run in its half dtype on CUDA or MPS; the judges need
`ANTHROPIC_API_KEY`.

```bash
python scripts/colorado_tornado.py lineage|probe|files|split|wiring|mongo                  # §23, Qwen3-14B
python scripts/baseball_glucose.py lineage|probe|files|routes|reads|sweep                  # §23, Qwen3-14B
NEURON_LENS_MODEL=Qwen/Qwen3-8B python scripts/baseball_glucose.py scan                     # §23, the comparison
NEURON_LENS_MODEL=Qwen/Qwen3-8B python scripts/secondary_modes.py measure                   # §24; then cards, submit,
                                                                                           # collect, score, inherit,
                                                                                           # weights, labels
NEURON_LENS_MODEL=EleutherAI/pythia-160m python scripts/secondary_modes.py measure --floor 3  # §25, Pythia
NEURON_LENS_MODEL=EleutherAI/pythia-160m python scripts/relict.py census                    # then step, embed, score
NEURON_LENS_MODEL=allenai/Olmo-3-1025-7B python scripts/mixed_units.py embed                # §25, OLMo 3; then scan,
                                                                                           # history, panel, probe, live
python scripts/olmo3_batches.py index                                                      # then batch, check
```

Each script's docstring lists its parts and what they write.

## Depends on

- The `neuron_lens` package, for the catalog's tables and documents, the kept tokens, the residual's metric, a layer's
  neurons as poles and named weights read without loading a model.
- neuron-lens's `scripts/16_edges.py`, which `secondary_modes.py measure --floor` runs to recompute the weight edges at
  a lower floor (Pythia's census, which `relict.py census` reads). It is found in the checkout at `NEURON_LENS_ROOT`,
  by default `../neuron-lens`.
- The released lenses ([`stdlogits/rs-lenses`](https://huggingface.co/stdlogits/rs-lenses)): §23's scripts read them at
  a pinned revision (`RS_LENSES`), the one §23 used; `secondary_modes.py weights` reads the lens of record
  (`neuron_lens.arch.fits`).
- Models from the Hugging Face Hub: Qwen3-14B, Qwen3-14B-Base, Qwen3-32B (weights only), Qwen3-8B, Pythia's and OLMo 3
  7B's training checkpoints, and Qwen3-Embedding-0.6B for the embeddings; OLMo 3's training data over HTTP.
- The Anthropic API (Batch) for the judges.

## Credits

By [@_a9lim](https://x.com/_a9lim) and [@treetowntree](https://x.com/treetowntree), with Claude. The code is
[MIT](LICENSE).
