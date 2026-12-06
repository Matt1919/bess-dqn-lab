# Reproducibility

Reference environment: Windows, Python 3.11.15, PyTorch 2.11.0+cu128,
NumPy 2.4.4 and pandas 3.0.3. Training still runs on **CPU**, with one Torch
thread; the wheel's CUDA suffix describes its build, not the training device.
Base versions are in `requirements.txt` and `requirements-train.txt`. For the
reference Torch build, install from `https://download.pytorch.org/whl/cu128`:

```bash
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
```

The smaller CPU-only wheel can run training, but is not the exact reference build.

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

GitHub Actions checks app/data behavior on Linux and Windows and runs strict
training reproduction on Windows, the original experiment platform. A configured workflow is not itself evidence of a pass;
inspect the run for the current commit. The training verification is uploaded as
a CI artifact. Earlier negative experiments remain in the versioned research
archive, not overwritten by release training runs.

The first Linux CI run completed custom-data training and all three default runs,
but the exact-weight/history check failed (seed 7); sampled dates, scalers, chosen
episode and update budget matched. The failed run is retained in GitHub Actions:
https://github.com/Matt1919/bess-dqn-lab/actions/runs/47662530000 . No tolerance was
relaxed and no weights were replaced. Cross-platform training is functional,
but exact new weights are not guaranteed. Fixed-model inference passed on both
operating systems and in the browser.

The hosted Windows runner also completed training but did not reproduce all
weights/history byte-for-byte, even using the same Torch build. Its Python build
and hardware differ from the original machine. This audit remains strict: it
still fails on a mismatch and uploads the comparison report and new models for
inspection. No numerical tolerance or acceptance rule was relaxed. The exact
source of the training divergence has not been isolated.

Use the bundled models for the published baseline results. Retraining is a real
new run whose output can differ on another machine. The application does not
automatically replace or promote the bundled weights. The release's fixed-model
inference, constraints, CSV flows and local reference retraining are separately
verified; an exact cross-machine training guarantee is not part of this release.
