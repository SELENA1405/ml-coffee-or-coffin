# Setup

Run commands from the repository root, where `docker-compose.yml` and `dataset/` are located.

## Docker Compose

1. Install Docker Desktop and make sure its Linux container engine is running.
2. Start both services:

   ```sh
   docker compose up --build
   ```

3. Open the Streamlit app at [http://localhost:8080](http://localhost:8080) and JupyterLab at [http://localhost:8081](http://localhost:8081).
4. If Jupyter asks for a token, find it in the `ml-training` service logs:

   ```sh
   docker compose logs ml-training
   ```

Stop the services with `Ctrl+C`, or run `docker compose down` in another terminal.

## Run locally

Use Python 3.11 or newer. In PowerShell, create and activate a virtual environment, then install the project dependencies:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install jupyterlab "matplotlib>=3.9" numpy pandas scikit-learn scipy streamlit seaborn
```

From the repository root, start the notebook:

```powershell
jupyter lab --ip=0.0.0.0 --port=8081
```

In a second terminal with the environment activated, start the dashboard:

```powershell
streamlit run app.py --server.address=0.0.0.0 --server.port=8080
```

The first time you open the *Models*, *Interpretation*, *Severity* or *Try a prediction* page, the app trains the models (about 30–60 seconds). After that, results are cached and pages load instantly.

The notebook reads `dataset/synthetic_coffee_health.csv` using a path relative to the repository root. The dashboard also expects to be started from that root.