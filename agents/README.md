# SNIPED AI Agents & Shadow Players

SNIPED owns all arena AI player / shadow runner clients here. Foundation model repositories (`orion-microfm`, `orion-mesofm`) only train models and export frozen artifacts (`.pt`, `.npz`, manifests).

## Layout
- `microfm-v1/` — MicroFM v1–v4 SNIPED player, horizon/lifecycle evaluation scripts and reports (migrated from `/work/dev/sniped-microfm-player`).
- `mesofm-v2/` — MesoFM+MicroFM coupled v2 SNIPED player and SDK (synced from `/work/dev/orion-mesofm/sniped_v2_player`).

## Weights & Data Contract
- Do not commit model weights (`*.pt`, `*.npz`), live logs, or SQLite state into this repository.
- Point runners at frozen model artifacts under `/hot/orion-research/`.
