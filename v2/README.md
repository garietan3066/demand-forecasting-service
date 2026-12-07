# v2

This is the working copy for the service implementation. It contains the forecasting library, the API skeleton, the project scope, and the tests that do not depend on the experiment notebooks.

The dataset, experiment scripts, and reports stay in `../v1`. The selected model package is in `artifacts/releases/`. The shared virtual environment is `../venv`.

From this directory:

```powershell
..\venv\Scripts\python.exe -m pytest -q
```

`DEVELOPMENT.md` is the remaining implementation sequence: prediction API, database, container, and deployment.
