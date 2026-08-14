# DSRP — Delayed Shadow Reference Promotion

Reproducibility materials for the manuscript:

**Safety-Aware Delayed Shadow Reference Promotion After Quarantine in Open-Set Electrical Fault Diagnosis**

Author: Alexandre Giacomelli Leal  
Affiliation: Independent Researcher, Brazil

## Archived release

Zenodo DOI: https://doi.org/10.5281/zenodo.21938913

## Scope

DSRP addresses what happens **after** an adaptive diagnostic reference candidate has already been quarantined because its immediate commitment is considered unsafe.

The quarantined candidate is maintained as a non-operative shadow state. Subsequent causal evidence produces one of three outcomes:

- **PROMOTE** — accept the shadow state as the new active reference.
- **RETAIN** — keep the safe active reference and reject promotion.
- **WAIT** — evidence remains contradictory; the shadow state stays non-operative.

The frozen decision uses two interpretable cues:

1. normalized shadow-reference displacement;
2. temporal slope of diagnostic evidence under the shadow state.

## Frozen configuration

- causal block: 1 h
- earliest temporal decision: 2 shadow blocks
- maximum observation horizon: 4 shadow blocks
- calibration: source stations only
- outcomes: PROMOTE / RETAIN / WAIT

## Benchmark

Public benchmark DOI:

https://doi.org/10.5281/zenodo.20565892

The repository does **not** redistribute the benchmark data. Download the benchmark from Zenodo.

## Main controlled result

On held-out stations S2 and S3, where both qualifying benign and persistent-fault post-quarantine episodes are represented:

- benign-regime promotion `P_R = 0.909`
- persistent-fault safety `S_R = 0.909`
- safety–plasticity harmonic score `H_SP = 0.909`

These values are controlled benchmark results, not universal performance claims.

## Repository layout

```text
scripts/
  paper4_step0_quarantine_logging.py
  paper4_step3_shadow_features.py
  paper4_step4_dsrp_decision.py
  paper4_step7_metrics.py

results/
  frozen intermediate and final CSV results

figures/
  manuscript figures

docs/
  DATA_AVAILABILITY.md
  REPRODUCIBILITY_NOTES.md
  ZENODO_METADATA.md
```

## Important reproducibility note

The original executable used for the earlier persistent-fault stress study was unavailable when this work was prepared. The persistent-fault stress used here follows the published mathematical construction and preserved incipient-event identities and is therefore described as a **method-faithful reconstruction**, not a byte-identical rerun.

## Environment

Python 3.11+ recommended.

Install:

```bash
pip install -r requirements.txt
```

## License

Code is released under the MIT License. Dataset usage remains subject to the benchmark's own license and terms.

## Manuscript availability

The manuscript itself is not distributed in this repository before journal submission.
This public repository is limited to code, frozen result tables, figures, and reproducibility documentation.
