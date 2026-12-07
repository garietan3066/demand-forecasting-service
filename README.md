# Demand forecasting service

The project is split into two working directories.

| Directory | What it is |
| --- | --- |
| `v1/` | The full current project: dataset, experiment notebooks, reports, and the selected model. |
| `v2/` | The lean copy for the next implementation: forecasting library, API skeleton, scope, and the tests for that code. |

The virtual environment stays here, at `venv/`. The dataset stays in `v1/data` and is not copied.

From `v1` or `v2`:

```powershell
..\venv\Scripts\python.exe -m pytest -q
```

New work happens in `v2`. `v1` stays runnable as the backup of the modeling work.
