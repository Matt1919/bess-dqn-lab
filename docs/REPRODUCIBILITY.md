# Reproducibility

Reference Python: 3.11.15. Exact library versions are in `requirements.txt` and
`requirements-train.txt`. Default training runs on CPU with one Torch thread.

```bash
python -m pip install -r requirements-train.txt
python -m unittest discover -s tests -v
python -m dqnlab.cli train --seeds 7 19 42 --output runs/reproduce
python scripts/verify_release.py --training-run runs/reproduce --output runs/verification.json
```

For inference-only verification, omit `--training-run`. The script checks the
frozen file hashes and all nine original pooled metrics with absolute tolerance
1e−7. The training check compares model parameters and histories exactly and
fails on any mismatch. Platform-dependent float results are possible; do not
silently loosen this check when claiming exact reproduction.

The release keeps original code bytes for `core`, `agent`, `data`, `evaluation`,
`replay_learning`, `train_factorial` and the package initializer. The source
research commit is recorded in `models/n3/baseline_manifest.json`. New data and
UI helpers are outside that frozen manifest and are covered by release tests.

GitHub Actions checks app/data behavior on Linux and Windows and runs training
reproduction on Linux. A configured workflow is not itself evidence of a pass;
inspect the run for the current commit. The training verification is uploaded as
a CI artifact. Earlier negative experiments remain in the versioned research
archive, not overwritten by release training runs.
