# R19 v7 training rubrics

The [release recipe](../../recipes/r19.json) defines the 850-update schedule.
The frozen scoring candidate has its own identity in [candidate_lock.json](candidate_lock.json).
The candidate status records the original rubric freeze, independently of training runs.

- [Capabilities](capabilities.json) and [clusters](clusters.json) define item selection and scoring.
- [Mapping](MAPPING.md) and [source manifest](source_manifest.json) document how 200 v6 items map to v7.
- [Safety](safety.json) defines 74 checks. [Calibration](calibration_profile.json) records
  the scoring model, request budget and limitations of the single-case calibration.
- [Cluster definitions](CLUSTERS.zh-CN.md) give Chinese descriptions.

The release verifies the v6 capabilities, v7 source text and implementation hashes.
Run the offline tests in [the training guide](../../README.md) after any changes.
