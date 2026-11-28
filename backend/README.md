# FEEDER-24 local inference service

The control room reads station-scoped planning outputs over REST. Python loads data and trusted model bundles from the laptop and runs the repository's inference functions and optimizer in memory. The service never trains a model. Use one Uvicorn worker so model loading, caches and request limits are shared.

## Install and run

From the repository root on Windows PowerShell:

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
$env:FEEDER_OPERATOR_TOKEN = Read-Host "Enter a long random operator token" -MaskInput
.\start_backend.bat
```

The masked input example requires PowerShell 7. On Windows PowerShell 5.1, set the environment variable through your local secret manager or use the following in place of the masked input command:

```powershell
$credential = Get-Credential -UserName operator -Message "Enter the scenario token as the password"
$env:FEEDER_OPERATOR_TOKEN = $credential.GetNetworkCredential().Password
```

On Linux with Python 3.11–3.13 and Bash:

```bash
cd backend
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
read -rs -p 'Operator token: ' FEEDER_OPERATOR_TOKEN; echo
export FEEDER_OPERATOR_TOKEN
sh start_backend.sh
```

Open [health](http://127.0.0.1:8000/health) or [Swagger UI](http://127.0.0.1:8000/docs) after startup finishes. Missing packages on some Linux installations include the Python venv module and the OpenMP runtime used by LightGBM. Installation is operator-managed. Keep both trained bundles in their repository locations. Set `FEEDER_DATA_DIR` in the backend process environment to select a different trusted local test folder in the contract layout; restart to load it. No API accepts a filesystem path.

## Connect a Vercel frontend

1. Set `FEEDER_ORIGINS` before starting the API to a comma-separated list of exact browser origins, including your assigned Vercel production domain. For example, use `http://127.0.0.1:5173,http://localhost:5173,https://YOUR-PROJECT.vercel.app`. Include a preview origin explicitly if needed. Restart after changing environment variables.
2. Install cloudflared manually. On Windows, use the official Windows installer or `winget install --id Cloudflare.cloudflared`. On Linux, choose the matching architecture and distribution package from Cloudflare. For a downloaded Debian amd64 package, run `sudo apt install ./cloudflared-linux-amd64.deb`. For an RPM system, install the matching downloaded RPM with `sudo dnf install ./<downloaded-package>.rpm`. Confirm with `cloudflared --version`. [Official downloads](https://developers.cloudflare.com/cloudflare-one/networks/connectors/cloudflare-tunnel/downloads/) · [Linux package repository](https://pkg.cloudflare.com/)
3. In a second terminal run `start_tunnel.bat` on Windows or `sh start_tunnel.sh` on Linux. Both execute the following command:

   ```sh
   cloudflared tunnel --url http://127.0.0.1:8000
   ```

4. In the frontend header, open **Backend settings**, enter the generated HTTPS origin, and choose **Verify and save**. Keep the laptop, API and tunnel running throughout evaluation. Re-enter the new address after restarting a quick tunnel. Cloudflare describes quick tunnels as temporary testing endpoints. [Quick Tunnels](https://developers.cloudflare.com/tunnel/get-started/quick-tunnels/)

The tunnel routes to the loopback FastAPI port only. Read endpoints, including Swagger and model summaries, are public to anyone who has the tunnel address. CORS controls browser reads from allowed origins. The scenario endpoint requires `Authorization: Bearer <token>` and disables itself when no operator token is configured. Enter that token in the scenario form for the current session. Use a strong random value and share it privately with evaluators. A process-wide limit allows 360 requests per rolling minute. One scenario can run at a time, with a bounded result cache. Stop cloudflared to end public access.

## API and provenance

| Route | Output |
| --- | --- |
| GET /health | Service identity, API version and component availability |
| GET /metadata | Available target dates, window IDs and grid station IDs |
| GET /stations/{station}/windows/{window} | Selected station’s feeder metadata, hourly baseline demand and supply in MW, six-hour trip probabilities and flags, and hourly scheduled shedding |
| GET /models | Recorded validation metrics from the checked-in MODEL_CARD, actual bundle threshold, and split-gain importance computed from the fitted boosters |
| POST /scenarios | Authenticated rerun of Task C with a 50–150% supply multiplier, returning feeder-hour switching decisions |

POST body example: `{"window":0,"station":"GS1","supply_pct":80}`. The 100% scenario uses original station supply. Model scores describe the documented held-out cohorts and are not recomputed on an unlabeled test day. Station topology is schematic. Animated edges describe planned energization. The API does not expose telemetry, raw-file downloads, training data, or model files.

## Integration notes

`core/demand.py` and `task_a/model.py` currently load their bundle inside each prediction call. The backend binds the original prediction function to startup-local loader references, leaving its bytecode, feature transformations, clipping, thresholds and row alignment intact. This avoids process-wide monkey patches and preserves read-only ownership. It checks the demand bundle before inference to avoid presenting the core fallback as trained-model output. A future upstream improvement would be optional preloaded-model parameters in those two functions. No change is required for this adapter to work.

Failures appear in the local server log, with safe component messages in the API. An unavailable model produces an empty result series and an error reason. Task C requires demand but operates independently of trip classification. Restart the service after replacing trusted inputs or model bundles. Never load untrusted pickle files.

## Integration verification

Install `requirements-dev.txt` in the backend venv and run `python -B verify.py` from this directory. The check calls the unmodified repository pipeline on the local test folder, compares all output IDs and values, checks authentication and allowed origins, and exercises baseline and stressed scenarios. The test executes inference twice in memory, without writing submissions. The startup scripts disable bytecode writes into shared module directories.
