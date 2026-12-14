# Experiment evidence

`historical_observations.csv` transcribes aggregate saved outputs from the original notebooks. Every row identifies its source commit/cell and evidence status. Printed precision is retained; missing values stay empty. It is an audit ledger, not a verified leaderboard.

One new [validation-only ResNet18 run](recorded_runs/resnet18-head_only-s42-20261214T104224Z/README.md) is recorded on supplied course data; [recorded_runs.csv](recorded_runs.csv) is its aggregate index. No new test score or architecture ranking is claimed. New execution artifacts are written to the ignored `runs/<run_id>/` directory. Publish reviewed aggregate findings only after recording source, input fingerprint, environment, code revision, selection policy and checkpoint identity. Do not publish patient-level prediction files.
