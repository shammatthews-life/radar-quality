# Radar Quality

**A reusable Python library that turns local tabular data into a standalone,
interactive HTML analytics report.** Configure a dataset path in a short Python
script, call `generate_dashboard_report()`, and open the resulting file in a
browser. No upload workflow, Streamlit server, or internet connection is
required to view the generated report.

![Interactive Radar Quality HTML report preview](assets/report-preview.png)

Radar Quality can generate either a multi-page analytics report or a separate
data-quality profile from a Pandas DataFrame or local CSV, TSV, Parquet, or
Excel file. The profiler report embeds its Plotly charts and does not embed
source rows. Correlations and distribution signals are descriptive, not causal
findings or proof of bias.

## Generate the standalone HTML analytics report

Install the package and its optional model dependencies in a virtual
environment. From this repository in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[report]"
```

Edit the data path and column mappings at the top of
[`examples/generate_html_report.py`](examples/generate_html_report.py), then
run:

```powershell
.\.venv\Scripts\python.exe .\examples\generate_html_report.py
```

The script writes `output/analytics-report.html` and opens it in your default
browser. The file is self-contained, so you can share or archive it and open
it offline. Change `DATA_PATH` to your own CSV, TSV, Parquet, or XLSX file;
update or set unused column mappings to `None` when your schema differs. The
input must be a local file no larger than 256 MB.

The same API can be called from any Python script:

```python
from radar_quality import generate_dashboard_report

report_path = generate_dashboard_report(
    r"D:\data\orders.csv",
    r"D:\reports\orders-analytics.html",
    title="Order Analytics",
    target_column="is_late",
    positive_value=1,
    date_column="purchased_at",
    latitude_column="latitude",
    longitude_column="longitude",
    model_features=["order_value", "item_count", "region"],
)
print(f"Open this report: {report_path}")
```

The report contains six sections: operations overview, risk queue, model lab,
locations and drivers, analyst workbench, and data quality. It trains
exploratory logistic-regression and random-forest baselines only when a valid
binary target and features are configured; map and score sections require the
corresponding columns. These are analytical aids, not production predictions.
By default, up to 500 ranked queue records are embedded in the HTML. Set
`include_queue_records=False` for sensitive data. The separate `profile()`
API below creates a four-section quality profile without record-level rows.

## Optional Streamlit app

The optional dashboard recreates the interactive, browser-based workflow with
generic columns rather than assuming the Olist schema. It contains **Operations
overview**, **Risk queue**, **Model lab**, **Locations & drivers**, **Analyst
workbench**, and **Data Quality Studio**. Upload a dataset in the app, or enter
a local path. Mapping an outcome, positive class, score, date, and coordinate
fields is optional and is done in the sidebar.

Install the dashboard extra in the active environment:

```powershell
python -m pip install -e ".[dashboard]"
```

Then launch the app from this repository:

```powershell
python -m streamlit run .\radar_quality\streamlit_app.py
```

No PowerShell activation is required. If this workspace's original Olist app
is already using port 8501, choose another port:

```powershell
python -m streamlit run .\radar_quality\streamlit_app.py --server.port 8502
```

The **Model lab** evaluates a supplied score or, when requested, trains
logistic-regression and random-forest baselines using the selected binary
outcome and features. Choose a time column for a chronological train,
validation, and test split. Only use fields available at prediction time;
results are exploratory, not production recommendations. **Locations & drivers**
requires latitude and longitude columns and maps rounded coordinate aggregates,
not individual addresses. The dashboard loads data into memory and supports
local-path files up to 256 MB. Browser uploads follow Streamlit's upload limit
(200 MB by default); use `profile()` for larger local files.

To embed the dashboard in your own Streamlit app:

```python
import pandas as pd
import streamlit as st

from radar_quality import render_dashboard

orders = pd.read_csv(r"D:\data\orders.csv")
render_dashboard(orders, title="Order Operations")
```

`render_dashboard()` must be called from a Streamlit script. The standalone
app and the dashboard feature extra are optional; the core HTML profiler does
not require Streamlit or scikit-learn.

### Run the reusable dashboard with your own dataset

The bundled example is a small Streamlit entry point that calls the library;
it does not contain or require the Olist sample used for the screenshots:

```powershell
Set-Location "D:\path\to\radar-quality"
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dashboard]"
.\.venv\Scripts\python.exe -m streamlit run .\examples\library_dashboard.py --server.port 8502
```

Open `http://localhost:8502`, enter the full path to a local CSV, TSV,
Parquet, or XLSX file, and press Enter. The app infers likely date, category,
numeric, target, and coordinate columns; verify those selections in the
sidebar before interpreting results. Map latitude and longitude, the binary
outcome and positive class, and an existing score there when those fields are
available. These mappings are optional.

The example accepts a file path; the standalone app at
`radar_quality/streamlit_app.py` also accepts a browser upload. Both dashboard
entry points load the full dataset into memory and are intended for files up
to 256 MB (uploads have Streamlit's separate 200 MB default limit). For larger
local CSV, TSV, or Parquet files, use `profile(path)` to scan with DuckDB
instead of opening the interactive dashboard.

## Generated HTML report pages

The report is schema-agnostic: it does not assume Olist field names. These
screenshots were captured from the standalone HTML generated by
`generate_dashboard_report()` using a local 18,000-row Olist-derived delivery
sample; that sample is intentionally not included in this repository. Metrics
and model performance will change with your data, field mappings, filters, and
model settings.

**Operations overview** summarizes row count, field count, completeness, and
missing cells, then provides time trends, group comparisons, and a field
quality snapshot.

![Operations overview](assets/dashboard-pages/operations-overview.png)

**Risk queue** ranks records using a supplied score or a trained baseline,
lets analysts filter by categories, select columns, and download the resulting
queue. The default queue is a review-capacity slice; a risk score is not
automatically a calibrated probability.

![Risk queue](assets/dashboard-pages/risk-queue.png)

**Model lab** evaluates a supplied score or trains logistic-regression and
random-forest baselines. When a date field is selected, it uses chronological
training, validation, and test partitions. Review the positive-class recall,
precision at review capacity, false positives, missed positives, and confusion
matrix. Only include features available at the intended prediction time;
the library cannot determine whether a feature leaks future information.

![Model lab](assets/dashboard-pages/model-lab.png)

**Locations & drivers** requires mapped latitude and longitude fields. It
rounds and aggregates coordinate cells before mapping, with controls for
aggregation detail, cell limits, and the displayed measure. It does not plot
individual records or prove that a location causes an outcome.

![Locations and drivers](assets/dashboard-pages/locations-drivers.png)

**Analyst workbench** supports category and date filtering, group breakdowns,
top-group ranking, numeric measures, and a filtered numeric relationship
explorer. Grouped results can be downloaded as CSV. Correlation is descriptive,
not causal.

![Analyst workbench](assets/dashboard-pages/analyst-workbench.png)

**Data Quality Studio** reports completeness, nulls/blanks, duplicate rows,
column types, distinct-value estimates, and missingness. Inspect a field's
distribution, download the profile, or preview text trimming, blank-to-null
conversion, and duplicate removal before downloading a separate cleaned copy.
The source dataset is not modified.

![Data Quality Studio](assets/dashboard-pages/data-quality-studio.png)

## Install

Python 3.10 or later is required. From this repository:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -e .
```

You do not need to activate the virtual environment, so this also works when
PowerShell script activation is restricted. Always use the environment's
`python.exe` for both installation and running the demo. Editable installation
is useful while developing. For a normal local install, use
`.\.venv\Scripts\python.exe -m pip install .`. Dependencies and package
metadata are defined in [`pyproject.toml`](pyproject.toml).

## Run the LinkedIn screen-recording demo

Run [`linkedin_demo.py`](linkedin_demo.py) to profile the Olist products CSV
from the neighboring project data folder, print measured findings, and create
standalone HTML and aggregate JSON reports:

```powershell
.\.venv\Scripts\python.exe .\linkedin_demo.py
```

By default, the reports are saved to `output/radar-quality-linkedin-demo.html`
and `output/radar-quality-linkedin-demo.json`. The HTML report opens in your
browser. To profile a different supported dataset:

```powershell
.\.venv\Scripts\python.exe .\linkedin_demo.py `
  --data "D:\data\your-file.csv" `
  --output "D:\reports\your-file-quality.html"
```

The JSON path defaults to the same name as the HTML file with a `.json`
extension; override it with `--json-output`. Use `--no-open` to save reports
without launching a browser. The `output/` folder is local and Git-ignored.
`demo.py` remains available as a backward-compatible alias.

If you are using the parent `day 1` workspace's existing virtual environment,
install and run the library from that interpreter instead:

```powershell
Set-Location "D:\linked in\day 1"
.\.venv\Scripts\python.exe -m pip install -e .\radar-quality
.\.venv\Scripts\python.exe .\radar-quality\linkedin_demo.py
```

### Example findings for a LinkedIn post

The included Olist products file contains 32,951 rows and 9 columns. A local
run reported 99.2% cell completeness and 2,448 missing or blank cells. The
profiler also counted four zero numeric values and no negative numeric values;
zeros are signals to investigate, not automatically errors. Exact duplicate
counting is opt-in and was not run for this example.

Use findings from your own run in your post, and describe them as profile
signals rather than confirmed business defects. For example:

> I built Radar Quality, a Python profiler that creates interactive,
> self-contained HTML reports from local datasets. On the Olist products data,
> it scanned 32,951 rows across 9 columns, found 99.2% completeness, and
> surfaced 2,448 missing or blank cells for review. The report helps analysts
> investigate data before modelling; it does not decide whether a value is
> wrong. Built with Python, Pandas, DuckDB, and Plotly.

Do not upload private datasets or reports containing sensitive metadata to
LinkedIn. The generated profile contains aggregate statistics and column
names, not source rows.

## Use with a DataFrame

```python
import pandas as pd
from radar_quality import profile

orders = pd.read_csv(r"D:\data\orders.csv")
report = profile(orders, title="Orders quality profile")

print(report.summary)
print(report.columns)
report.to_file(r"D:\reports\orders-quality.html")
report.to_file(r"D:\reports\orders-quality.json")
```

`report.summary` provides row/column counts, completeness, missing-cell count,
duplicate-check status, and input format. `report.columns` is a Pandas
DataFrame with per-column types, missingness, approximate distinct counts,
numeric summaries, and review flags.

## Use directly on files

For larger local CSV, TSV, and Parquet files, pass the path directly. DuckDB
scans the source without first loading the full dataset into Pandas:

```python
from radar_quality import profile

report = profile(
    r"D:\data\orders.parquet",
    title="Orders quality profile",
    include_correlations=False,  # optional: skip the extra correlation scan
)
report.to_file(r"D:\reports\orders-quality.html")
```

Supported inputs:

| Input | Behavior / limit |
|---|---|
| CSV, TSV, Parquet | Scanned locally by DuckDB; maximum file size 1 GB |
| XLSX | First worksheet only; maximum file size 128 MB |
| Pandas DataFrame | In-memory input; bounded by available RAM and DuckDB's configured 4 GB limit |

`profile()` calculates correlations by default, bounded to 20 numeric columns.
For speed, set `include_correlations=False`. Exact duplicates are deliberately
separate and opt-in because wide or large datasets can make that check costly:

```python
from radar_quality import count_duplicate_rows, profile_column

duplicates = count_duplicate_rows(r"D:\data\orders.parquet")
region_detail = profile_column(r"D:\data\orders.parquet", "customer_state")
print(duplicates)
print(region_detail)
```

For datasets with latitude and longitude columns, the reusable
`geographic_grid()` helper validates coordinate ranges and returns rounded,
aggregated cells for mapping—rather than individual location records:

```python
from radar_quality import geographic_grid

cells = geographic_grid(
    r"D:\data\locations.csv",
    latitude_column="latitude",
    longitude_column="longitude",
    precision=2,
    max_cells=3000,
)
print(cells.head())
```

`precision` controls coordinate rounding (0–5 decimal places); only valid
latitude/longitude pairs are included. `max_cells` bounds the returned result.

## Cleaning

Cleaning is opt-in and writes a new CSV or Parquet file; the source is never
overwritten. Missing values are not automatically imputed.

```python
from radar_quality import clean_dataset

result = clean_dataset(
    r"D:\data\orders.csv",
    r"D:\reports\orders-cleaned.parquet",
    trim_text=True,
    blanks_to_null=True,
    drop_duplicates=False,
)
print(result)
```

## Use from another project

Install directly from this public GitHub repository:

```powershell
python -m pip install "radar-quality[report] @ git+https://github.com/shammatthews-life/radar-quality.git"
```

The `report` extra includes scikit-learn for optional baseline model
evaluation. For the optional Streamlit app instead, install its extra:

```powershell
python -m pip install "radar-quality[dashboard] @ git+https://github.com/shammatthews-life/radar-quality.git"
```

The package can also be built as a wheel:

```powershell
python -m pip install build
python -m build
python -m pip install .\dist\radar_quality-0.1.0-py3-none-any.whl
```

To publish to PyPI, first confirm the package name is available and configure
your own PyPI account and credentials. This repository does not publish to
PyPI automatically.

## Performance sample

Indicative one-run measurements on the included Olist tables; profiling
includes the default bounded correlation calculation. Exact duplicate
counting is excluded.

| Input | Rows × columns | Size | Profile time |
|---|---:|---:|---:|
| Products CSV | 32,951 × 9 | 2.27 MB | 0.43 s |
| Orders CSV | 99,441 × 8 | 16.84 MB | 0.65 s |
| Order items CSV | 112,650 × 7 | 14.72 MB | 0.86 s |
| Geolocation CSV | 1,000,163 × 5 | 58.44 MB | 1.25 s |
| Order items Parquet | 112,650 × 7 | 7.24 MB | 0.55 s |
| Order items DataFrame | 112,650 × 7 | 14.72 MB source CSV | 0.64 s* |

`*` Reading the CSV into Pandas took a further 0.39 s and the resulting
DataFrame used about 36 MB. Standalone HTML output was approximately 4.64 MB
because Plotly is embedded for offline viewing; JSON profiles were 2.5–6.3
KB. First HTML rendering paid a one-time Plotly import cost. These are local,
single-run measurements, not a 1 GB production guarantee—benchmark your own
schema and deployment machine.

## Optional local Qwen summary

The package can request a concise narrative from Qwen through a local Ollama
service. It sends aggregate profile statistics only, not source rows. Install
Ollama and pull `qwen3:8b` separately if you want this optional feature.
Hosted applications need their own reachable Ollama service; your local model
is not automatically available in the cloud.

## Tests

```powershell
python -m unittest discover -s tests -v
```

The tests cover file and DataFrame profiling, HTML/JSON exports, cleaning,
numeric/categorical column details, duplicate counting, and correlations.

## Current scope

Radar Quality profiles one dataset at a time. Train/test drift comparisons
(Sweetviz-style) and D-Tale-style interactive table editing are not included.

## License

No license is included. Public visibility does not grant permission to reuse,
modify, or redistribute this project; obtain permission from the repository
owner before doing so.
