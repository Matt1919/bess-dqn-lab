# Quick start / 快速开始

Use Python 3.11. Clone or download the repository, then open a terminal there.
The commands do not depend on the author's Conda environment or a fixed drive.

```bash
git clone https://github.com/Matt1919/bess-dqn-lab.git
cd bess-dqn-lab
python -m venv .venv
```

Activate on Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

If script activation is unavailable, invoke `.venv\Scripts\python.exe` directly
instead of changing machine security settings. On macOS/Linux:

```bash
source .venv/bin/activate
```

Install and start:

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The Demo page works immediately with bundled weights and data. Change language in
the sidebar. Select a seed and period, inspect one day, expand Q values, and
download the result ZIP. No retraining is needed for a first demonstration.

To train, install PyTorch:

```bash
python -m pip install -r requirements-train.txt
```

For CPU-only installation, install the base requirements first, then:

```bash
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
```

Restart Streamlit after adding PyTorch. Open Train, keep the default data and
single seed, then click Start training. After completion, download the trained
models and full results. The app reports measured elapsed time; training time
depends on the machine. Three-seed reproduction is also available.

## Upload walkthrough / 上传流程

1. Download the example CSV from Upload and upload it unchanged once.
2. Check the validation message: seven days are accepted, six analyzed.
3. Click Run analysis. Inspect the physical schedule and download results.
4. Replace the example with your own compatible data. See [Data format](DATA_FORMAT.md).
5. To fit new weights, choose Upload CSV on Train. Supply at least 90 complete days.

网页“上传分析”直接使用已有模型，“训练”才生成新权重。两个流程有明确标识。
每次训练使用独立临时目录，完成后可下载；不要依赖在线服务保存结果。

## Common issues

- **Missing package:** run pip using the same Python executable as Streamlit.
- **Port in use:** add `--server.port 8502` to the launch command.
- **Missing/irregular intervals:** fix the source CSV; the app deliberately refuses
  to interpolate gaps or infer time zones.
- **Training already running:** wait for the current job; one training process is
  allowed per server. The CLI is available for local batch runs.
- **Training timeout:** the UI stops jobs after 15 minutes and cleans temporary
  files. Use the local CLI for a slower machine; it has no UI timeout.
- **Output exists:** choose a new output directory or ZIP filename. Existing
  results are never overwritten by the CLI.
- **Hosted Train page shows install instructions:** the hosted environment has no
  PyTorch. Clone the project and install the training requirements locally.

## What to download

Analysis ZIP: dispatch CSV, metric JSON, run metadata and the used bundled model.
Training ZIP: newly trained models, per-seed validation histories, evaluated
dispatch, metrics and exact split/hash metadata. No original user CSV is included
as a separate file, but dispatch results necessarily contain evaluated prices.
