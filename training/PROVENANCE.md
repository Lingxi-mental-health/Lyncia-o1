# R19 release provenance

The reference recipe is [r19-train/11](recipes/r19.json). C1 starts at S6 SFT
iteration 335. The six stages have 50, 100, 100, 200, 200 and 200 updates.
C6-S199 is the last zero-based update. DR Tulu starts at C6 index 100.

## Release changes

- Public engine preparation uses the [upstream commit and two patches](THIRD_PARTY.md).
  The expected Git tree after applying both patches is pinned in
  [the engine specification](patches/relax/r19-difficulty.json).
  The historical S199 job's provider manifest has not been verified.
  An earlier engine revision used a different refill order. The published patch
  uses deterministic prioritization. Exact engine parity with that job remains unconfirmed.
- The standalone training path validates user-supplied data, deployment and checkpoints.
  The archived recipe retains its data hashes and original launch gate.
  The retired 90-update pilot recipes and their cross-run recovery exceptions were removed.
- Release fingerprints cover the changed launch, scoring transport, engine and local input code.
  The original training implementation hash started with `0d1687dbc629b73d`.
  The current full digest is in `patient_reward.implementation_sha256` in `recipes/r19.json`.
  Changing this digest alone does not establish behavioral equivalence.
- This release excludes all v1–v7 rubric assets, including the v5 crisis prompt,
  v6 metric index, v7 calibration profile and shared scoring rules. The recipe
  retains its original references and hashes for use with a separately supplied bundle.
  Historical evaluation source snapshots, product services and Emotion Gold
  preparation scripts are also excluded.
- The repository provides offline tests. No GPU result or external service
  acceptance is implied by a dry-run or by a successful package build.
