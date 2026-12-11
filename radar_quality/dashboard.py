"""Reusable Streamlit analytics dashboard for tabular datasets."""

from __future__ import annotations

import re
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from .core import validate_dataset_path
from .report import profile


MAX_INTERACTIVE_FILE_BYTES = 256 * 1024**2
_DATE_NAME = re.compile(r"(date|time|timestamp|created|updated|purchase)", re.I)
_ID_NAME = re.compile(r"(^id$|_id$|identifier|uuid)", re.I)
_LAT_NAME = re.compile(r"(^lat$|latitude$)", re.I)
_LON_NAME = re.compile(r"(^lon$|^lng$|longitude$)", re.I)
_STYLE = """
<style>
.stApp { background: #F5F8FC; color: #102A43; }
header[data-testid="stHeader"] { background: #F5F8FC; }
[data-testid="stSidebar"] { background: #102A43; }
[data-testid="stSidebar"] * { color: #EAF1F8 !important; }
[data-testid="stMain"] [data-testid="stWidgetLabel"],
[data-testid="stMain"] [data-testid="stWidgetLabel"] *,
[data-testid="stMain"] [data-testid="stCaptionContainer"] {
  color: #475569 !important;
}
h1, h2, h3 { letter-spacing: -.025em; }
[data-testid="stMetric"] {
  background: #FFFFFF; border: 1px solid #E5EDF5; padding: 14px 12px;
  border-radius: 14px; box-shadow: 0 3px 14px rgba(16,42,67,.035);
}
[data-testid="stMetricLabel"] {
  color: #64748B !important; font-size: .72rem !important;
}
[data-testid="stMetricValue"] {
  color: #102A43 !important; font-size: clamp(1.1rem, 2.1vw, 1.8rem) !important;
}
.radar-hero {
  background: linear-gradient(115deg, #102A43 0%, #15486B 58%, #167D8D 100%);
  border-radius: 20px; padding: 28px 32px; margin: 0 0 22px;
  color: #F8FAFC; box-shadow: 0 12px 30px rgba(16,42,67,.14);
}
.radar-hero .eyebrow {
  color: #5EEAD4; font-weight: 700; font-size: .75rem;
  text-transform: uppercase; letter-spacing: .12em;
}
.radar-hero h1 { color: #FFFFFF; margin: 5px 0; }
.radar-hero p { color: #D7E8F4; margin: 0; }
div[data-testid="stTabs"] button,
div[data-testid="stTabs"] button * { color: #64748B !important; }
div[data-testid="stTabs"] button:not([aria-selected="true"]) {
  opacity: 1 !important;
}
div[data-testid="stTabs"] button[aria-selected="true"],
div[data-testid="stTabs"] button[aria-selected="true"] * { color: #0F766E !important; }
</style>
"""


def _inject_styles(st: Any) -> None:
    st.markdown(_STYLE, unsafe_allow_html=True)


def _read_file(path: str | Path) -> pd.DataFrame:
    source = validate_dataset_path(path)
    if source.stat().st_size > MAX_INTERACTIVE_FILE_BYTES:
        raise ValueError(
            "The interactive dashboard loads data into memory and supports "
            "files up to 256 MB. Use the profiler API for larger files."
        )
    suffix = source.suffix.lower()
    if suffix == ".csv":
        frame = pd.read_csv(source, low_memory=False)
    elif suffix == ".tsv":
        frame = pd.read_csv(source, sep="\t", low_memory=False)
    elif suffix == ".parquet":
        import duckdb

        with duckdb.connect(":memory:") as connection:
            frame = connection.read_parquet(str(source)).df()
    else:
        frame = pd.read_excel(source, sheet_name=0, engine="openpyxl")
    return frame


def _read_upload(name: str, content: bytes) -> pd.DataFrame:
    suffix = Path(name).suffix.lower()
    if suffix not in {".csv", ".tsv", ".parquet", ".xlsx"}:
        raise ValueError("Choose a CSV, TSV, Parquet, or XLSX file.")
    if len(content) > MAX_INTERACTIVE_FILE_BYTES:
        raise ValueError("Interactive uploads are limited to 256 MB.")
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as temporary:
        temporary.write(content)
        temporary_path = Path(temporary.name)
    try:
        return _read_file(temporary_path)
    finally:
        temporary_path.unlink(missing_ok=True)


def _prepare_frame(data: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(data, pd.DataFrame):
        raise TypeError("Dashboard data must be a pandas DataFrame.")
    if data.empty:
        raise ValueError("The selected dataset has no rows.")
    frame = data.copy()
    names = [str(column) for column in frame.columns]
    if not names or any(not name for name in names) or len(set(names)) != len(names):
        raise ValueError("Dataset columns must have unique, non-empty names.")
    frame.columns = names
    frame = frame.reset_index(drop=True)
    for column in frame.columns:
        if pd.api.types.is_object_dtype(frame[column].dtype):
            if _DATE_NAME.search(column):
                parsed = pd.to_datetime(frame[column], errors="coerce")
                if parsed.notna().mean() >= 0.7:
                    frame[column] = parsed
    return frame


def _date_columns(frame: pd.DataFrame) -> list[str]:
    return [
        column
        for column in frame.columns
        if pd.api.types.is_datetime64_any_dtype(frame[column])
    ]


def _numeric_columns(frame: pd.DataFrame) -> list[str]:
    return [
        column
        for column in frame.columns
        if pd.api.types.is_numeric_dtype(frame[column])
        and not pd.api.types.is_bool_dtype(frame[column])
    ]


def _category_columns(frame: pd.DataFrame, maximum_values: int = 100) -> list[str]:
    return [
        column
        for column in frame.columns
        if (
            pd.api.types.is_object_dtype(frame[column])
            or pd.api.types.is_string_dtype(frame[column])
            or pd.api.types.is_bool_dtype(frame[column])
            or isinstance(frame[column].dtype, pd.CategoricalDtype)
        )
        and 1 < frame[column].nunique(dropna=True) <= maximum_values
    ]


def _suggest_column(columns: list[str], pattern: re.Pattern[str]) -> str | None:
    return next((column for column in columns if pattern.search(column)), None)


def _target_values(frame: pd.DataFrame, column: str | None) -> list[str]:
    if not column:
        return []
    return frame[column].dropna().astype(str).value_counts().index.tolist()[:100]


def aggregate_coordinates(
    frame: pd.DataFrame,
    latitude_column: str,
    longitude_column: str,
    *,
    precision: int = 2,
    max_cells: int = 3000,
    target_column: str | None = None,
    positive_value: str | None = None,
    score_column: str | None = None,
) -> pd.DataFrame:
    """Return rounded, counted coordinate cells with optional outcome metrics."""
    if not 0 <= precision <= 5:
        raise ValueError("precision must be between 0 and 5.")
    if not 1 <= max_cells <= 10000:
        raise ValueError("max_cells must be between 1 and 10000.")
    for column in (latitude_column, longitude_column):
        if column not in frame.columns:
            raise ValueError(f"Coordinate column not found: {column}")

    coordinates = pd.DataFrame(
        {
            "latitude": pd.to_numeric(frame[latitude_column], errors="coerce"),
            "longitude": pd.to_numeric(frame[longitude_column], errors="coerce"),
        },
        index=frame.index,
    )
    valid = (
        coordinates["latitude"].between(-90, 90)
        & coordinates["longitude"].between(-180, 180)
    )
    selected = frame.loc[valid].copy()
    coordinates = coordinates.loc[valid]
    if selected.empty:
        return pd.DataFrame(
            columns=["latitude", "longitude", "observations", "positive_rate", "average_score"]
        )
    selected["_latitude_cell"] = coordinates["latitude"].round(precision)
    selected["_longitude_cell"] = coordinates["longitude"].round(precision)
    aggregations: dict[str, tuple[str, str]] = {
        "observations": ("_latitude_cell", "size")
    }
    if target_column and positive_value is not None:
        if target_column not in selected.columns:
            raise ValueError(f"Target column not found: {target_column}")
        selected["_positive"] = (
            selected[target_column].astype("string").eq(positive_value).astype(float)
        )
        aggregations["positive_rate"] = ("_positive", "mean")
    if score_column:
        if score_column not in selected.columns:
            raise ValueError(f"Score column not found: {score_column}")
        selected["_score"] = pd.to_numeric(selected[score_column], errors="coerce")
        aggregations["average_score"] = ("_score", "mean")
    cells = (
        selected.groupby(
            ["_latitude_cell", "_longitude_cell"], dropna=False, observed=True
        )
        .agg(**aggregations)
        .reset_index()
        .rename(
            columns={
                "_latitude_cell": "latitude",
                "_longitude_cell": "longitude",
            }
        )
        .sort_values("observations", ascending=False)
        .head(max_cells)
        .reset_index(drop=True)
    )
    return cells


def _threshold_metrics(
    labels: pd.Series | np.ndarray,
    scores: pd.Series | np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    from sklearn.metrics import average_precision_score, roc_auc_score

    y = np.asarray(labels, dtype=int)
    values = np.asarray(scores, dtype=float)
    predicted = values >= threshold
    true_positive = int(np.sum((y == 1) & predicted))
    false_positive = int(np.sum((y == 0) & predicted))
    false_negative = int(np.sum((y == 1) & ~predicted))
    true_negative = int(np.sum((y == 0) & ~predicted))
    precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
    recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    both_classes = np.unique(y).size == 2
    return {
        "threshold": float(threshold),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "roc_auc": float(roc_auc_score(y, values)) if both_classes else np.nan,
        "pr_auc": float(average_precision_score(y, values)) if both_classes else np.nan,
        "true_positive": true_positive,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "true_negative": true_negative,
        "flagged": true_positive + false_positive,
    }


def _score_metrics(
    labels: pd.Series,
    scores: pd.Series,
    review_capacity: int,
    higher_is_risk: bool,
) -> dict[str, Any] | None:
    numeric_scores = pd.to_numeric(scores, errors="coerce")
    valid = labels.notna() & numeric_scores.notna() & np.isfinite(numeric_scores)
    y = labels.loc[valid].astype(int).to_numpy()
    values = numeric_scores.loc[valid].to_numpy(dtype=float)
    if len(y) == 0 or np.unique(y).size != 2:
        return None
    quantile = 1 - review_capacity / 100 if higher_is_risk else review_capacity / 100
    cutoff = float(np.quantile(values, quantile))
    transformed_scores = values if higher_is_risk else -values
    transformed_cutoff = cutoff if higher_is_risk else -cutoff
    metrics = _threshold_metrics(y, transformed_scores, transformed_cutoff)
    metrics["cutoff"] = cutoff
    metrics["rows_scored"] = len(y)
    return metrics


def _train_baselines(
    frame: pd.DataFrame,
    target_column: str,
    positive_value: str,
    feature_columns: list[str],
    time_column: str | None,
    review_capacity: int,
) -> dict[str, Any]:
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    if not feature_columns:
        raise ValueError("Choose at least one feature for the baseline models.")
    data = frame.reset_index(drop=True).copy()
    data["__row_number"] = np.arange(len(data))
    valid_target = data[target_column].notna()
    data = data.loc[valid_target].copy().reset_index(drop=True)
    labels = data[target_column].astype(str).eq(positive_value).astype(int)
    if labels.nunique() != 2 or labels.value_counts().min() < 3:
        raise ValueError(
            "The selected target must contain at least three positive and three "
            "negative examples."
        )
    if time_column:
        timestamps = pd.to_datetime(data[time_column], errors="coerce")
        valid_time = timestamps.notna()
        data = data.loc[valid_time].copy().reset_index(drop=True)
        labels = labels.loc[valid_time].reset_index(drop=True)
        timestamps = timestamps.loc[valid_time].reset_index(drop=True)
        order = np.argsort(timestamps.to_numpy())
        first = int(len(order) * 0.70)
        second = int(len(order) * 0.85)
        train_indices, validation_indices, test_indices = (
            order[:first],
            order[first:second],
            order[second:],
        )
    else:
        indices = np.arange(len(data))
        train_indices, remainder = train_test_split(
            indices,
            test_size=0.30,
            random_state=42,
            stratify=labels,
        )
        validation_indices, test_indices = train_test_split(
            remainder,
            test_size=0.50,
            random_state=42,
            stratify=labels.iloc[remainder],
        )

    y_train = labels.iloc[train_indices].to_numpy()
    y_validation = labels.iloc[validation_indices].to_numpy()
    y_test = labels.iloc[test_indices].to_numpy()
    if any(np.unique(values).size != 2 for values in (y_train, y_validation, y_test)):
        raise ValueError(
            "Each train, validation, and test split must contain both target classes."
        )

    features = data.loc[:, feature_columns].copy()
    numeric_columns = [
        column for column in feature_columns if pd.api.types.is_numeric_dtype(features[column])
    ]
    categorical_columns = [
        column for column in feature_columns if column not in numeric_columns
    ]
    for column in numeric_columns:
        features[column] = pd.to_numeric(features[column], errors="coerce").replace(
            [np.inf, -np.inf], np.nan
        )
    for column in categorical_columns:
        features[column] = (
            features[column].astype("string").fillna("__missing__").astype(str)
        )

    transformers: list[tuple[str, Pipeline, list[str]]] = []
    if numeric_columns:
        transformers.append(
            (
                "numeric",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler()),
                    ]
                ),
                numeric_columns,
            )
        )
    if categorical_columns:
        transformers.append(
            (
                "categorical",
                Pipeline(
                    [
                        ("encode", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical_columns,
            )
        )
    preprocessing = ColumnTransformer(transformers, remainder="drop")
    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=42
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=150,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=-1,
        ),
    }
    results: dict[str, Any] = {}
    rows: list[dict[str, Any]] = []
    for name, classifier in models.items():
        pipeline = Pipeline(
            [("preprocess", preprocessing), ("classifier", classifier)]
        )
        pipeline.fit(features.iloc[train_indices], y_train)
        validation_scores = pipeline.predict_proba(
            features.iloc[validation_indices]
        )[:, 1]
        test_scores = pipeline.predict_proba(features.iloc[test_indices])[:, 1]
        threshold = float(
            np.quantile(validation_scores, 1 - review_capacity / 100)
        )
        metrics = _threshold_metrics(y_test, test_scores, threshold)
        validation_ap = float(average_precision_score(y_validation, validation_scores))
        results[name] = {
            "metrics": metrics,
            "validation_pr_auc": validation_ap,
            "test_scores": test_scores,
            "validation_scores": validation_scores,
        }
        rows.append(
            {
                "Model": name,
                "Validation PR-AUC": validation_ap,
                "Precision": metrics["precision"],
                "Recall": metrics["recall"],
                "F1": metrics["f1"],
                "ROC-AUC": metrics["roc_auc"],
                "Test PR-AUC": metrics["pr_auc"],
            }
        )
    best_model = max(results, key=lambda name: results[name]["validation_pr_auc"])
    best = results[best_model]
    return {
        "models": results,
        "comparison": pd.DataFrame(rows),
        "best_model": best_model,
        "metrics": best["metrics"],
        "test_scores": best["test_scores"],
        "validation_scores": best["validation_scores"],
        "test_frame": data.iloc[test_indices].drop(columns="__row_number").copy(),
        "test_rows": len(test_indices),
        "train_rows": len(train_indices),
        "validation_rows": len(validation_indices),
        "time_split": bool(time_column),
    }


def _style_figure(figure: go.Figure, height: int = 360) -> go.Figure:
    figure.update_layout(
        height=height,
        margin=dict(l=8, r=8, t=42, b=8),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Arial, sans-serif", color="#102A43", size=12),
        title_font=dict(size=17, color="#102A43"),
        legend_title_text="",
    )
    figure.update_xaxes(
        showgrid=False,
        linecolor="#E5EDF5",
        zeroline=False,
        tickfont_color="#64748B",
        title_font_color="#475569",
    )
    figure.update_yaxes(
        showgrid=True,
        gridcolor="#EAF0F6",
        zeroline=False,
        tickfont_color="#64748B",
        title_font_color="#475569",
    )
    figure.update_coloraxes(
        colorbar=dict(
            tickfont=dict(color="#64748B"),
            title=dict(font=dict(color="#475569")),
        )
    )
    return figure


def render_dashboard(
    data: pd.DataFrame | str | Path,
    *,
    title: str = "Radar Analytics Studio",
) -> None:
    """Render a six-page interactive Streamlit dashboard for a DataFrame or file."""
    import streamlit as st

    frame = _prepare_frame(_read_file(data) if isinstance(data, (str, Path)) else data)
    report = profile(frame, title=title, include_correlations=False)
    summary = report.summary
    numeric_columns = _numeric_columns(frame)
    categorical_columns = _category_columns(frame)
    date_columns = _date_columns(frame)
    target_options = ["None"] + list(frame.columns)

    _inject_styles(st)

    with st.sidebar:
        st.markdown("### Dashboard controls")
        st.caption("Your dataset stays local")
        st.divider()
        target_choice = st.selectbox(
            "Outcome / target column",
            target_options,
            index=0,
            help="Optional. Choose a binary outcome to unlock risk and model analysis.",
        )
        target_column = None if target_choice == "None" else target_choice
        positive_values = _target_values(frame, target_column)
        positive_value = (
            st.selectbox(
                "Positive outcome",
                positive_values,
                index=next(
                    (
                        index
                        for index, value in enumerate(positive_values)
                        if value.lower() in {"1", "true", "yes", "late", "positive", "risk"}
                    ),
                    0,
                ),
            )
            if positive_values
            else None
        )
        score_options = ["None"] + numeric_columns
        score_suggestion = _suggest_column(
            numeric_columns, re.compile(r"(score|risk|probability|prob)", re.I)
        )
        score_column = st.selectbox(
            "Existing risk score (optional)",
            score_options,
            index=(
                score_options.index(score_suggestion)
                if score_suggestion in score_options
                else 0
            ),
        )
        score_column = None if score_column == "None" else score_column
        higher_is_risk = st.radio(
            "Score direction",
            ["Higher = more risk", "Lower = more risk"],
            horizontal=True,
            disabled=score_column is None,
        ) == "Higher = more risk"
        review_capacity = st.slider(
            "Review capacity · top score share",
            min_value=1,
            max_value=30,
            value=5,
            format="%d%%",
            disabled=score_column is None and target_column is None,
        )
        guessed_date = _suggest_column(date_columns, _DATE_NAME)
        date_options = ["None"] + date_columns
        date_column = st.selectbox(
            "Date / time column",
            date_options,
            index=date_options.index(guessed_date) if guessed_date else 0,
        )
        date_column = None if date_column == "None" else date_column
        coordinate_options = ["None"] + numeric_columns
        guessed_lat = _suggest_column(numeric_columns, _LAT_NAME)
        guessed_lon = _suggest_column(numeric_columns, _LON_NAME)
        latitude_column = st.selectbox(
            "Latitude",
            coordinate_options,
            index=coordinate_options.index(guessed_lat) if guessed_lat else 0,
        )
        longitude_column = st.selectbox(
            "Longitude",
            coordinate_options,
            index=coordinate_options.index(guessed_lon) if guessed_lon else 0,
        )
        latitude_column = None if latitude_column == "None" else latitude_column
        longitude_column = None if longitude_column == "None" else longitude_column
        st.divider()
        st.caption(
            f"{len(frame):,} rows · {len(frame.columns):,} columns · "
            f"{summary['completeness_pct']:.1f}% complete"
        )

    target_labels = (
        frame[target_column].astype("string").eq(positive_value)
        if target_column and positive_value is not None
        else None
    )
    best_configured_features = [
        column
        for column in numeric_columns + categorical_columns
        if column != target_column
        and column != score_column
        and not _ID_NAME.search(column)
        and not _DATE_NAME.search(column)
        and frame[column].nunique(dropna=True) <= 500
    ]
    configured_features = [
        column
        for column in st.session_state.get(
            "radar_model_features", best_configured_features[:12]
        )
        if column in best_configured_features
    ]
    time_split_column = st.session_state.get(
        "radar_model_time_split", date_column or "No time split"
    )
    model_config = (
        target_column,
        positive_value,
        tuple(sorted(configured_features)),
        time_split_column,
    )
    stored_model = st.session_state.get("radar_baseline_result")
    if stored_model and stored_model.get("config") != model_config:
        st.session_state.pop("radar_baseline_result", None)
        stored_model = None

    st.markdown(
        f"""
        <div class="radar-hero">
          <div class="eyebrow">Local analytics workspace</div>
          <h1>{title}</h1>
          <p>Explore performance, prioritize records, inspect model signals,
          map aggregated locations, and assess data quality.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.caption(
        "Findings are descriptive unless validated against a business process. "
        "Model results depend on the target, chosen features, split, and score definition."
    )

    overview_tab, queue_tab, model_tab, locations_tab, workbench_tab, quality_tab = st.tabs(
        [
            "◷  Operations overview",
            "⚑  Risk queue",
            "⌁  Model lab",
            "⌖  Locations & drivers",
            "▤  Analyst workbench",
            "▦  Data Quality Studio",
        ]
    )

    with overview_tab:
        st.subheader("Performance at a glance")
        kpi1, kpi2, kpi3, kpi4 = st.columns(4)
        kpi1.metric("Rows analyzed", f"{len(frame):,}")
        kpi2.metric("Fields", f"{len(frame.columns):,}")
        kpi3.metric("Cell completeness", f"{summary['completeness_pct']:.1f}%")
        kpi4.metric("Missing / blank cells", f"{summary['missing_cells']:,}")
        if target_labels is not None:
            positive_share = float(target_labels.mean())
            st.metric(
                f"{positive_value} outcome share",
                f"{positive_share:.1%}",
                f"{int(target_labels.sum()):,} records",
            )

        left, right = st.columns([1.35, 1])
        with left:
            if date_column:
                date_values = pd.to_datetime(frame[date_column], errors="coerce")
                trend = pd.DataFrame({"date": date_values})
                trend["month"] = trend["date"].dt.to_period("M").astype(str)
                if target_labels is not None:
                    trend["positive"] = target_labels.astype(float).to_numpy()
                    grouped = trend.groupby("month", as_index=False).agg(
                        records=("date", "size"), positive_rate=("positive", "mean")
                    )
                    figure = px.line(
                        grouped,
                        x="month",
                        y="positive_rate",
                        markers=True,
                        title=f"{positive_value} rate by month",
                        labels={"month": "Month", "positive_rate": "Positive rate"},
                    )
                    figure.update_yaxes(tickformat=".0%")
                else:
                    grouped = trend.groupby("month", as_index=False).size()
                    figure = px.line(
                        grouped,
                        x="month",
                        y="size",
                        markers=True,
                        title="Records by month",
                        labels={"month": "Month", "size": "Records"},
                    )
                st.plotly_chart(_style_figure(figure), use_container_width=True)
            elif numeric_columns:
                field = st.selectbox(
                    "Numeric distribution",
                    numeric_columns,
                    key="overview_numeric_field",
                )
                figure = px.histogram(
                    frame,
                    x=field,
                    nbins=40,
                    title=f"Distribution of {field}",
                )
                st.plotly_chart(_style_figure(figure), use_container_width=True)
            else:
                st.info("Add a date or numeric field to explore distributions over time.")
        with right:
            if target_labels is not None and categorical_columns:
                group_field = st.selectbox(
                    "Compare outcome by",
                    categorical_columns,
                    key="overview_group_field",
                )
                grouped = (
                    pd.DataFrame({"group": frame[group_field], "positive": target_labels})
                    .groupby("group", dropna=False, as_index=False)
                    .agg(records=("positive", "size"), positive_rate=("positive", "mean"))
                    .query("records >= 5")
                    .nlargest(12, "positive_rate")
                    .sort_values("positive_rate")
                )
                figure = px.bar(
                    grouped,
                    x="positive_rate",
                    y="group",
                    orientation="h",
                    color="positive_rate",
                    color_continuous_scale=["#BFEDE7", "#FBBF24", "#EF6461"],
                    title=f"{positive_value} rate by {group_field}",
                    hover_data={"records": ":,"},
                )
                figure.update_xaxes(tickformat=".0%")
                figure.update_layout(coloraxis_showscale=False)
                st.plotly_chart(_style_figure(figure), use_container_width=True)
            elif categorical_columns:
                field = st.selectbox(
                    "Category distribution",
                    categorical_columns,
                    key="overview_category_field",
                )
                counts = (
                    frame[field]
                    .fillna("(missing)")
                    .astype(str)
                    .value_counts()
                    .head(12)
                    .sort_values()
                    .rename_axis("category")
                    .reset_index(name="records")
                )
                figure = px.bar(
                    counts,
                    x="records",
                    y="category",
                    orientation="h",
                    title=f"Most common {field} values",
                )
                st.plotly_chart(_style_figure(figure), use_container_width=True)
            else:
                st.info("No low-cardinality category fields were detected.")

        st.markdown("#### Field quality snapshot")
        quality = report.columns.sort_values("missing_pct", ascending=False).head(12)
        st.dataframe(
            quality[
                ["column", "dtype", "missing_pct", "distinct_estimate", "flags"]
            ].rename(
                columns={
                    "column": "Field",
                    "dtype": "Type",
                    "missing_pct": "Missing %",
                    "distinct_estimate": "Distinct ~",
                    "flags": "Review signals",
                }
            ),
            hide_index=True,
            use_container_width=True,
        )

    with queue_tab:
        st.subheader("Records to review")
        queue_source = frame.copy()
        score_for_queue = score_column
        queue_note = "No model score selected; this is a filtered record explorer, not a prediction queue."
        if stored_model and score_for_queue is None:
            queue_source = stored_model["test_frame"].copy()
            queue_source["__dashboard_score"] = stored_model["test_scores"]
            score_for_queue = "__dashboard_score"
            queue_note = (
                f"Showing the {len(queue_source):,}-row held-out subset from the locally trained "
                f"{stored_model['best_model']} baseline."
            )

        if score_for_queue:
            queue_scores = pd.to_numeric(queue_source[score_for_queue], errors="coerce")
            valid_scores = queue_scores.dropna()
            if not valid_scores.empty:
                quantile = 1 - review_capacity / 100 if higher_is_risk else review_capacity / 100
                cutoff = float(valid_scores.quantile(quantile))
                is_flagged = (
                    queue_scores >= cutoff if higher_is_risk else queue_scores <= cutoff
                )
                queue_source = queue_source.loc[is_flagged.fillna(False)].copy()
                risk_score_label = "Risk score"
                while risk_score_label in queue_source.columns:
                    risk_score_label = f"{risk_score_label} (selected)"
                queue_source[risk_score_label] = queue_scores.loc[is_flagged.fillna(False)]
                score_description = (
                    "the trained baseline model"
                    if score_for_queue == "__dashboard_score"
                    else score_for_queue
                )
                queue_note = (
                    f"Ranked by {score_description}; approximately the top {review_capacity}% "
                    "of scores are shown. A score is not a calibrated probability."
                )
                if score_for_queue == "__dashboard_score":
                    queue_source = queue_source.drop(columns=score_for_queue)
        elif target_labels is not None and target_column in queue_source:
            queue_source = queue_source.loc[
                queue_source[target_column].astype("string").eq(positive_value)
            ].copy()
            queue_note = (
                f"Showing observed {positive_value} outcomes, not predictions. "
                "Choose a score field or train a baseline in Model Lab to rank by risk."
            )
        st.caption(queue_note)

        filter_options = [
            column
            for column in _category_columns(queue_source)
            if column not in {target_column, score_for_queue}
        ]
        selected_filter_fields = st.multiselect(
            "Filter by category fields",
            filter_options,
            max_selections=3,
            key="queue_filter_fields",
        )
        for index, column in enumerate(selected_filter_fields):
            values = (
                queue_source[column]
                .dropna()
                .astype(str)
                .value_counts()
                .head(100)
                .index.tolist()
            )
            selected_values = st.multiselect(
                f"{column} values",
                values,
                key=f"queue_filter_values_{index}_{column}",
            )
            if selected_values:
                queue_source = queue_source.loc[
                    queue_source[column].astype(str).isin(selected_values)
                ]

        queue_kpi1, queue_kpi2, queue_kpi3 = st.columns(3)
        queue_kpi1.metric("Records in queue", f"{len(queue_source):,}")
        if target_labels is not None and target_column in queue_source:
            queue_positive = queue_source[target_column].astype("string").eq(positive_value)
            queue_kpi2.metric("Observed positive outcomes", f"{int(queue_positive.sum()):,}")
            queue_kpi3.metric(
                "Positive outcome share",
                f"{float(queue_positive.mean()):.1%}" if len(queue_positive) else "—",
            )
        risk_score_columns = [
            column for column in queue_source.columns if column == "Risk score"
            or column.startswith("Risk score (selected)")
        ]
        if stored_model and risk_score_columns:
            model_score_signature = stored_model["config"]
            if st.session_state.get("queue_model_score_signature") != model_score_signature:
                selected_columns = st.session_state.get("queue_display_columns")
                if selected_columns is not None:
                    selected_columns = [
                        column for column in selected_columns if column in queue_source.columns
                    ]
                    if risk_score_columns[0] not in selected_columns:
                        selected_columns.append(risk_score_columns[0])
                    st.session_state["queue_display_columns"] = selected_columns
                st.session_state["queue_model_score_signature"] = model_score_signature
        if target_labels is None and risk_score_columns and len(queue_source):
            risk_score_label = risk_score_columns[0]
            queue_kpi2.metric("Average score", f"{queue_source[risk_score_label].mean():.3f}")
            queue_kpi3.metric("Score cutoff", f"{cutoff:.3f}")
        elif target_labels is None:
            queue_kpi2.metric("Fields available", f"{len(queue_source.columns):,}")
            queue_kpi3.metric("Score ranking", "Not configured")

        default_display = list(queue_source.columns[: min(6, len(queue_source.columns))])
        if target_column in queue_source and target_column not in default_display:
            default_display.append(target_column)
        if risk_score_columns:
            default_display.insert(0, risk_score_columns[0])
        display_columns = st.multiselect(
            "Columns to show",
            list(queue_source.columns),
            default=default_display,
            key="queue_display_columns",
        )
        st.dataframe(
            queue_source[display_columns].head(1000),
            use_container_width=True,
            hide_index=True,
            height=440,
        )
        st.download_button(
            "Download filtered queue as CSV",
            queue_source.to_csv(index=False).encode("utf-8"),
            file_name="radar_review_queue.csv",
            mime="text/csv",
            disabled=queue_source.empty,
        )

    with model_tab:
        st.subheader("Model lab")
        st.caption(
            "Evaluate an existing score or train two baseline classifiers. "
            "Select only features that would be available at prediction time."
        )
        if target_column is None or positive_value is None:
            st.info("Choose an outcome / target column and its positive value in the sidebar.")
        else:
            if score_column:
                external_labels = (
                    frame[target_column].astype("string").eq(positive_value).astype(int)
                )
                external = _score_metrics(
                    external_labels,
                    frame[score_column],
                    review_capacity,
                    higher_is_risk,
                )
                if external is None:
                    st.warning(
                        "AUC metrics need valid scores and both target classes. "
                        "Check the selected target and score fields."
                    )
                else:
                    st.markdown(f"#### Existing score · {score_column}")
                    columns = st.columns(5)
                    columns[0].metric("Precision", f"{external['precision']:.1%}")
                    columns[1].metric("Recall caught", f"{external['recall']:.1%}")
                    columns[2].metric("F1", f"{external['f1']:.3f}")
                    columns[3].metric("ROC-AUC", f"{external['roc_auc']:.3f}")
                    columns[4].metric("PR-AUC", f"{external['pr_auc']:.3f}")
                    st.caption(
                        f"Threshold {external['cutoff']:.4g} flags {external['flagged']:,} "
                        f"of {external['rows_scored']:,} scored rows at {review_capacity}% review capacity."
                    )

            feature_candidates = best_configured_features
            state_features = st.session_state.get(
                "radar_model_features", feature_candidates[:12]
            )
            state_features = [column for column in state_features if column in feature_candidates]
            feature_columns = st.multiselect(
                "Baseline model features",
                feature_candidates,
                default=state_features,
                key="radar_model_features",
                help="High-cardinality identifiers and obvious date fields are excluded from the default list.",
            )
            time_choices = ["No time split"] + date_columns
            default_split = (
                st.session_state.get("radar_model_time_split", date_column or "No time split")
            )
            if default_split not in time_choices:
                default_split = "No time split"
            split_choice = st.selectbox(
                "Evaluation split",
                time_choices,
                index=time_choices.index(default_split),
                key="radar_model_time_split",
                help="When selected, earlier records train the model, middle records set the review threshold, and the latest records are held out for testing.",
            )
            current_config = (
                target_column,
                positive_value,
                tuple(sorted(feature_columns)),
                split_choice,
            )
            if st.session_state.get("radar_baseline_result", {}).get("config") != current_config:
                st.session_state.pop("radar_baseline_result", None)
                stored_model = None
            if st.button(
                "Train baseline models",
                type="primary",
                disabled=not feature_columns,
                key="radar_train_baselines",
            ):
                with st.spinner("Training baseline classifiers on selected features…"):
                    try:
                        trained = _train_baselines(
                            frame,
                            target_column,
                            positive_value,
                            feature_columns,
                            None if split_choice == "No time split" else split_choice,
                            review_capacity,
                        )
                    except (ValueError, TypeError, ImportError) as error:
                        st.error(f"Could not train baseline models: {error}")
                    else:
                        trained["config"] = current_config
                        st.session_state["radar_baseline_result"] = trained
                        stored_model = trained
                        st.rerun()

            if stored_model and stored_model.get("config") == current_config:
                st.markdown("#### Baseline comparison · held-out test data")
                st.caption(
                    f"Training rows: {stored_model['train_rows']:,} · Validation rows: "
                    f"{stored_model['validation_rows']:,} · Test rows: {stored_model['test_rows']:,} · "
                    f"Validation-selected model: {stored_model['best_model']}."
                )
                st.dataframe(
                    stored_model["comparison"].style.format(
                        {
                            "Validation PR-AUC": "{:.3f}",
                            "Precision": "{:.1%}",
                            "Recall": "{:.1%}",
                            "F1": "{:.3f}",
                            "ROC-AUC": "{:.3f}",
                            "Test PR-AUC": "{:.3f}",
                        }
                    ),
                    use_container_width=True,
                    hide_index=True,
                )
                metrics = stored_model["metrics"]
                metric_columns = st.columns(4)
                metric_columns[0].metric("Late/positive caught", f"{metrics['recall']:.1%}")
                metric_columns[1].metric("Precision at capacity", f"{metrics['precision']:.1%}")
                metric_columns[2].metric("False positives", f"{metrics['false_positive']:,}")
                metric_columns[3].metric("Missed positives", f"{metrics['false_negative']:,}")
                matrix = np.array(
                    [
                        [metrics["true_negative"], metrics["false_positive"]],
                        [metrics["false_negative"], metrics["true_positive"]],
                    ]
                )
                confusion = go.Figure(
                    data=go.Heatmap(
                        z=matrix,
                        x=["Not flagged", "Flagged"],
                        y=["Actually negative", "Actually positive"],
                        text=matrix,
                        texttemplate="%{text:,}",
                        colorscale=[[0, "#EAF2FF"], [1, "#2563EB"]],
                        showscale=False,
                        hovertemplate="%{y}<br>%{x}<br>Records: %{z:,}<extra></extra>",
                    )
                )
                confusion.update_layout(
                    title="Held-out confusion matrix",
                    xaxis_title="Prediction at selected threshold",
                    yaxis_title="Observed outcome",
                    yaxis=dict(autorange="reversed"),
                )
                st.plotly_chart(_style_figure(confusion, 330), use_container_width=True)
                st.warning(
                    "This is a baseline, not a production-ready model. Check feature availability, "
                    "class balance, leakage, calibration, and business costs before using predictions."
                )
            else:
                st.info(
                    "Train the baselines to compare logistic regression and random forest on a held-out split."
                )

    with locations_tab:
        st.subheader("Locations & drivers")
        if not latitude_column or not longitude_column or latitude_column == longitude_column:
            st.info(
                "Choose distinct latitude and longitude columns in the sidebar to enable the map."
            )
        else:
            precision = st.select_slider(
                "Coordinate aggregation detail",
                options=[0, 1, 2, 3],
                value=2,
                format_func=lambda value: {
                    0: "Broad · 1°",
                    1: "Regional · 0.1°",
                    2: "Local · 0.01°",
                    3: "Detailed · 0.001°",
                }[value],
            )
            max_cells = st.slider(
                "Maximum aggregated map cells",
                min_value=500,
                max_value=5000,
                value=3000,
                step=500,
            )
            try:
                cells = aggregate_coordinates(
                    frame,
                    latitude_column,
                    longitude_column,
                    precision=precision,
                    max_cells=max_cells,
                    target_column=target_column,
                    positive_value=positive_value,
                    score_column=score_column,
                )
            except ValueError as error:
                st.error(f"Could not build location map: {error}")
            else:
                if cells.empty:
                    st.info("No valid latitude/longitude pairs were found.")
                else:
                    st.caption(
                        "Coordinates are rounded and aggregated; the map does not show individual records."
                    )
                    location_metric_options = ["Record count"]
                    if "positive_rate" in cells:
                        location_metric_options.append(f"{positive_value} rate")
                    if "average_score" in cells:
                        location_metric_options.append("Average score")
                    location_metric = st.selectbox(
                        "Color cells by",
                        location_metric_options,
                        key="location_metric",
                    )
                    color_column = {
                        "Record count": "observations",
                        f"{positive_value} rate": "positive_rate",
                        "Average score": "average_score",
                    }[location_metric]
                    location_kpis = st.columns(3)
                    location_kpis[0].metric("Cells displayed", f"{len(cells):,}")
                    location_kpis[1].metric(
                        "Records represented", f"{int(cells['observations'].sum()):,}"
                    )
                    if "positive_rate" in cells:
                        location_kpis[2].metric(
                            f"Overall {positive_value} rate",
                            f"{float(np.average(cells['positive_rate'], weights=cells['observations'])):.1%}",
                        )
                    else:
                        location_kpis[2].metric(
                            "Average score",
                            f"{cells['average_score'].mean():.3f}"
                            if "average_score" in cells
                            else "Not selected",
                        )
                    figure = px.scatter_geo(
                        cells,
                        lat="latitude",
                        lon="longitude",
                        size="observations",
                        color=color_column,
                        size_max=22,
                        hover_data={
                            "latitude": ":.3f",
                            "longitude": ":.3f",
                            "observations": ":,",
                        },
                        title=f"{location_metric} by aggregated coordinate cell",
                        color_continuous_scale=["#BFEDE7", "#FBBF24", "#EF6461"],
                    )
                    figure.update_geos(
                        showland=True,
                        landcolor="#F1F5F9",
                        showcountries=True,
                        countrycolor="#CBD5E1",
                        showcoastlines=True,
                        coastlinecolor="#CBD5E1",
                        fitbounds="locations",
                    )
                    st.plotly_chart(
                        _style_figure(figure, 560), use_container_width=True
                    )
                    st.dataframe(cells, hide_index=True, use_container_width=True)

    with workbench_tab:
        st.subheader("Analyst workbench")
        st.caption(
            "Filter a dataset, compare groups, rank results, and inspect numeric relationships."
        )
        work = frame.copy()
        filter_fields = st.multiselect(
            "Filter by category",
            categorical_columns,
            max_selections=3,
            key="workbench_filter_fields",
        )
        filter_columns = st.columns(min(max(len(filter_fields), 1), 3))
        for index, column in enumerate(filter_fields):
            values = work[column].dropna().astype(str).value_counts().head(100).index.tolist()
            selected = filter_columns[index % len(filter_columns)].multiselect(
                column,
                values,
                key=f"workbench_filter_{column}",
            )
            if selected:
                work = work.loc[work[column].astype(str).isin(selected)]
        if date_column:
            date_values = pd.to_datetime(work[date_column], errors="coerce")
            valid_dates = date_values.dropna()
            if not valid_dates.empty:
                date_range = st.date_input(
                    "Date range",
                    value=(valid_dates.min().date(), valid_dates.max().date()),
                    key="workbench_date_range",
                )
                if isinstance(date_range, tuple) and len(date_range) == 2:
                    start = pd.Timestamp(date_range[0])
                    end = pd.Timestamp(date_range[1]) + pd.Timedelta(days=1)
                    work = work.loc[date_values.ge(start) & date_values.lt(end)]

        numeric_kpi = numeric_columns[0] if numeric_columns else None
        metrics_row = st.columns(3)
        metrics_row[0].metric("Rows in selection", f"{len(work):,}")
        metrics_row[1].metric(
            "Missing cells in selection",
            f"{int(work.isna().sum().sum()):,}",
        )
        if target_labels is not None:
            selection_target = (
                work[target_column].astype("string").eq(positive_value)
                if target_column in work
                else pd.Series(dtype=bool)
            )
            metrics_row[2].metric(
                f"{positive_value} rate",
                f"{float(selection_target.mean()):.1%}" if len(selection_target) else "—",
            )
        elif numeric_kpi:
            metrics_row[2].metric(
                f"Average {numeric_kpi}",
                f"{pd.to_numeric(work[numeric_kpi], errors='coerce').mean():,.3g}",
            )

        dimensions = categorical_columns + date_columns
        if dimensions:
            group_field = st.selectbox(
                "Break down by",
                dimensions,
                key="workbench_group_field",
            )
            min_group_size = st.number_input(
                "Minimum records per group",
                min_value=1,
                max_value=max(1, len(work)),
                value=min(10, max(1, len(work))),
                step=1,
            )
            if group_field in date_columns:
                group_values = pd.to_datetime(work[group_field], errors="coerce").dt.to_period("M").astype(str)
                groups = pd.DataFrame({"group": group_values})
            else:
                groups = pd.DataFrame({"group": work[group_field].fillna("(missing)").astype(str)})
            groups["records"] = 1
            if target_labels is not None:
                groups["positive"] = (
                    work[target_column].astype("string").eq(positive_value).astype(float).to_numpy()
                )
            if numeric_columns:
                metric_field = st.selectbox(
                    "Numeric measure",
                    ["Record count"] + numeric_columns,
                    key="workbench_numeric_measure",
                )
                if metric_field != "Record count":
                    groups["measure"] = pd.to_numeric(
                        work[metric_field], errors="coerce"
                    ).to_numpy()
            aggregation: dict[str, tuple[str, str]] = {"records": ("records", "sum")}
            if "positive" in groups:
                aggregation["positive_rate"] = ("positive", "mean")
            if "measure" in groups:
                aggregation["average_measure"] = ("measure", "mean")
            grouped = groups.groupby("group", dropna=False, as_index=False).agg(**aggregation)
            grouped = grouped.loc[grouped["records"] >= min_group_size]
            chart_metrics = [
                column
                for column in ("records", "positive_rate", "average_measure")
                if column in grouped.columns
            ]
            selected_metric = st.selectbox(
                "Rank / chart by",
                chart_metrics,
                format_func=lambda value: {
                    "records": "Record count",
                    "positive_rate": f"{positive_value} rate",
                    "average_measure": f"Average {metric_field}",
                }[value],
            )
            top_n = st.slider("Groups to show", 5, 30, 12)
            descending = st.toggle("Highest first", value=True)
            grouped = (
                grouped.sort_values(selected_metric, ascending=not descending)
                .head(top_n)
            )
            if not grouped.empty:
                chart = px.bar(
                    grouped.sort_values(selected_metric),
                    x=selected_metric,
                    y="group",
                    orientation="h",
                    color=selected_metric,
                    color_continuous_scale=["#BFEDE7", "#FBBF24", "#EF6461"],
                    title=f"{selected_metric.replace('_', ' ').title()} by {group_field}",
                )
                if selected_metric == "positive_rate":
                    chart.update_xaxes(tickformat=".0%")
                chart.update_layout(coloraxis_showscale=False)
                st.plotly_chart(_style_figure(chart), use_container_width=True)
                st.dataframe(grouped, use_container_width=True, hide_index=True)
                st.download_button(
                    "Download grouped analysis",
                    grouped.to_csv(index=False).encode("utf-8"),
                    file_name="radar_grouped_analysis.csv",
                    mime="text/csv",
                )
            else:
                st.info("No groups meet the minimum record count.")
        else:
            st.info("Add a low-cardinality category or date field for group analysis.")

        if len(numeric_columns) >= 2:
            st.markdown("#### Numeric relationship")
            x_field, y_field = st.columns(2)
            x_column = x_field.selectbox(
                "X-axis", numeric_columns, key="workbench_x_axis"
            )
            y_column = y_field.selectbox(
                "Y-axis",
                [column for column in numeric_columns if column != x_column],
                key="workbench_y_axis",
            )
            scatter = work[[x_column, y_column]].replace(
                [np.inf, -np.inf], np.nan
            ).dropna()
            correlation = scatter[x_column].corr(scatter[y_column]) if len(scatter) > 1 else np.nan
            st.metric(
                "Pearson correlation · filtered rows",
                f"{correlation:+.3f}" if pd.notna(correlation) else "Unavailable",
            )
            if len(scatter) > 5000:
                scatter = scatter.sample(5000, random_state=42)
            if not scatter.empty:
                scatter_figure = px.scatter(
                    scatter,
                    x=x_column,
                    y=y_column,
                    opacity=0.55,
                    render_mode="svg",
                    title=f"{y_column} vs {x_column}",
                )
                st.plotly_chart(
                    _style_figure(scatter_figure, 420), use_container_width=True
                )
            st.caption("Correlation is descriptive and does not establish causality.")

    with quality_tab:
        st.subheader("Data Quality Studio")
        st.caption(
            "Profile columns, inspect distributions, download the profile, and create a cleaned copy."
        )
        quality_metrics = st.columns(4)
        quality_metrics[0].metric("Rows × columns", f"{len(frame):,} × {len(frame.columns):,}")
        quality_metrics[1].metric("Completeness", f"{summary['completeness_pct']:.1f}%")
        quality_metrics[2].metric("Null / blank cells", f"{summary['missing_cells']:,}")
        quality_metrics[3].metric(
            "Duplicate rows",
            f"{int(frame.duplicated().sum()):,}",
        )
        download_columns, download_html = st.columns(2)
        with download_columns:
            st.download_button(
                "Download column profile CSV",
                report.columns.to_csv(index=False).encode("utf-8"),
                file_name="radar_column_profile.csv",
                mime="text/csv",
            )
        with download_html:
            st.download_button(
                "Download standalone quality report",
                report.to_html(),
                file_name="radar_quality_profile.html",
                mime="text/html",
            )
        profile_columns, missing_columns = st.columns([1.2, 1])
        with profile_columns:
            st.markdown("#### Column health")
            st.dataframe(
                report.columns[
                    [
                        "column",
                        "dtype",
                        "nulls",
                        "blanks",
                        "missing_pct",
                        "distinct_estimate",
                        "flags",
                    ]
                ].rename(
                    columns={
                        "column": "Field",
                        "dtype": "Inferred type",
                        "nulls": "Nulls",
                        "blanks": "Blank text",
                        "missing_pct": "Missing %",
                        "distinct_estimate": "Distinct ~",
                        "flags": "Review signals",
                    }
                ),
                hide_index=True,
                use_container_width=True,
                height=420,
            )
        with missing_columns:
            missing = (
                report.columns.loc[report.columns["missing_pct"].gt(0)]
                .nlargest(20, "missing_pct")
                .sort_values("missing_pct")
            )
            if missing.empty:
                st.success("No null or whitespace-only cells were detected.")
            else:
                chart = px.bar(
                    missing,
                    x="missing_pct",
                    y="column",
                    orientation="h",
                    color="missing_pct",
                    color_continuous_scale=["#BFEDE7", "#FBBF24", "#EF6461"],
                    title="Missingness by field",
                )
                chart.update_xaxes(ticksuffix="%")
                chart.update_layout(coloraxis_showscale=False)
                st.plotly_chart(
                    _style_figure(chart, max(320, 24 * len(missing))),
                    use_container_width=True,
                )
        selected_column = st.selectbox(
            "Inspect a field",
            list(frame.columns),
            key="quality_inspect_column",
        )
        if selected_column in numeric_columns:
            values = pd.to_numeric(frame[selected_column], errors="coerce").replace(
                [np.inf, -np.inf], np.nan
            )
            distribution = px.histogram(
                x=values.dropna(),
                nbins=40,
                title=f"Distribution · {selected_column}",
            )
        else:
            counts = (
                frame[selected_column]
                .fillna("(missing)")
                .astype(str)
                .value_counts()
                .head(25)
                .sort_values()
                .rename_axis("value")
                .reset_index(name="records")
            )
            distribution = px.bar(
                counts,
                x="records",
                y="value",
                orientation="h",
                title=f"Most common values · {selected_column}",
            )
        st.plotly_chart(
            _style_figure(distribution, 390), use_container_width=True
        )
        st.markdown("#### Create a cleaned copy")
        clean_options = st.columns(3)
        trim_text = clean_options[0].checkbox("Trim text whitespace", value=True)
        blanks_to_null = clean_options[1].checkbox("Blank text → NULL", value=True)
        drop_duplicates = clean_options[2].checkbox("Drop exact duplicate rows", value=False)
        cleaned = frame.copy()
        text_columns = [
            column
            for column in cleaned.columns
            if pd.api.types.is_object_dtype(cleaned[column].dtype)
            or pd.api.types.is_string_dtype(cleaned[column].dtype)
        ]
        if trim_text:
            for column in text_columns:
                cleaned[column] = cleaned[column].astype("string").str.strip()
        if blanks_to_null:
            for column in text_columns:
                cleaned[column] = cleaned[column].replace(r"^\s*$", pd.NA, regex=True)
        rows_before = len(cleaned)
        if drop_duplicates:
            cleaned = cleaned.drop_duplicates()
        st.caption(
            f"Preview only: {rows_before - len(cleaned):,} duplicate rows would be removed. "
            "The source dataset is unchanged."
        )
        st.download_button(
            "Download cleaned copy as CSV",
            cleaned.to_csv(index=False).encode("utf-8"),
            file_name="radar_cleaned_copy.csv",
            mime="text/csv",
        )


def run_app() -> None:
    """Run the standalone Streamlit uploader for the reusable dashboard."""
    import streamlit as st

    st.set_page_config(
        page_title="Radar Analytics Studio",
        page_icon="◉",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _inject_styles(st)
    with st.sidebar:
        st.markdown("## ◉ Radar Analytics")
        st.caption("Load a dataset to create your interactive dashboard.")
        uploaded = st.file_uploader(
            "Upload CSV, TSV, Parquet, or XLSX",
            type=["csv", "tsv", "parquet", "xlsx"],
            key="radar_dashboard_upload",
        )
        local_path = st.text_input(
            "Or enter a local file path",
            placeholder=r"D:\data\orders.csv",
            key="radar_dashboard_path",
        )
        st.caption(
            "The app loads data into memory. Local paths support files up to 256 MB; "
            "browser uploads follow Streamlit's upload limit (200 MB by default). "
            "Use `radar_quality.profile()` for larger local files."
        )
    if uploaded is None and not local_path.strip():
        st.markdown(
            """
            <div class="radar-hero">
              <div class="eyebrow">Reusable analytics workspace</div>
              <h1>Radar Analytics Studio</h1>
              <p>Upload a dataset or select a local file to explore operations,
              review queues, model signals, locations, and data quality.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.info("Choose a supported file in the sidebar to begin.")
        return
    try:
        if uploaded is not None:
            frame = _read_upload(uploaded.name, uploaded.getvalue())
            title = Path(uploaded.name).stem.replace("_", " ").title()
        else:
            frame = _read_file(local_path.strip())
            title = Path(local_path.strip()).stem.replace("_", " ").title()
        render_dashboard(frame, title=title or "Radar Analytics Studio")
    except (OSError, ValueError, TypeError, ImportError) as error:
        st.error(f"Could not load or analyze the dataset: {error}")
        st.info(
            "Check the file path, file format, and column types. The supported formats are CSV, TSV, Parquet, and XLSX."
        )
