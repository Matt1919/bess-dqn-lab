# Deployment

## Public browser demo: GitHub Pages

The published demo is https://matt1919.github.io/bess-dqn-lab/ . The Pages workflow
builds `site/` from `web/` and copies the original Python modules, model weights
and data unchanged. A Web Worker runs Pyodide 0.29.5 with its NumPy/pandas builds;
there is no JavaScript rewrite of the policy or battery equations. Downloaded
project files are verified against SHA-256 values before Python imports them.

The browser demo provides default inference, CSV analysis, Q values, interactive
charts, ZIP downloads and a three-seed baseline verification button. Uploaded
prices stay in the browser. It does not run PyTorch training; the Train locally
page links to the complete local interface and CLI. It needs access to jsDelivr
for Pyodide and to Plotly's CDN for charts.

```bash
python scripts/build_web.py
python -m http.server 8512 --directory site
```

For publication, enable GitHub Pages with **GitHub Actions** as the source. The
`Publish demo` workflow uploads `site/` and deploys it. The private browser profile
and authentication state used to publish are never part of this repository.

## Full Python app: self-host or Streamlit

The same `app.py` runs locally and on Streamlit Community Cloud. GitHub hosts the
source; Streamlit hosts the Python process. Community Cloud deployment uses:

```text
Repository: Matt1919/bess-dqn-lab
Branch: main
Entrypoint: app.py
Python: 3.11
```

The base requirements provide inference and upload analysis. To enable training
on another host, also install `requirements-train.txt`. CPU-only Torch reduces
installation size. The UI admits one training job per server; each job has a
15-minute timeout, uses one Torch thread and a separate temporary directory.
Do not expose unbounded training concurrency. Public hosting is a demonstration
service, not durable storage or an uptime guarantee.

For a container deployment, build the provided Dockerfile. It includes CPU
training. The exposed port is 8501. Do not add user uploads or secrets to Git.

Official guide:
https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy
