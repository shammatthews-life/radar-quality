"""Generate a standalone, interactive HTML analytics report from local data."""

from __future__ import annotations

import html
import math
import os
import re
from pathlib import Path
from typing import Any, Sequence
from uuid import uuid4

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio

from .dashboard import (
    MAX_INTERACTIVE_FILE_BYTES,
    _DATE_NAME,
    _ID_NAME,
    _category_columns,
    _date_columns,
    _numeric_columns,
    _prepare_frame,
    _read_file,
    _score_metrics,
    _suggest_column,
    _train_baselines,
    aggregate_coordinates,
)
from .report import profile


_SCORE_NAME = re.compile(r"(score|risk|probability|prob)", re.I)
_TARGET_NAME = re.compile(r"(late|delay|risk|fraud|churn|target|label|outcome)", re.I)
_POSITIVE_VALUES = {"1", "true", "yes", "late", "positive", "risk"}


def _text(value: Any) -> str:
    if value is None or value is pd.NA:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    if isinstance(value, pd.Timestamp):
        return value.isoformat(sep=" ")
    if isinstance(value, np.generic):
        value = value.item()
    return str(value)


def _format_percent(value: float | None) -> str:
    return "—" if value is None or not np.isfinite(value) else f"{value:.1%}"


def _figure_style(figure: go.Figure, height: int = 360) -> go.Figure:
    figure.update_layout(
        template="plotly_white",
        height=height,
        margin={"l": 16, "r": 16, "t": 52, "b": 16},
        paper_bgcolor="rgba(255,255,255,0)",
        plot_bgcolor="rgba(255,255,255,0)",
        font={"family": "Segoe UI, sans-serif", "color": "#506178", "size": 12},
        title={"font": {"size": 17, "color": "#142b45"}},
        legend_title_text="",
    )
    figure.update_xaxes(
        showgrid=False,
        linecolor="#e6edf4",
        tickfont_color="#64748b",
        title_font_color="#52657d",
    )
    figure.update_yaxes(
        showgrid=True,
        gridcolor="#edf2f7",
        tickfont_color="#64748b",
        title_font_color="#52657d",
    )
    figure.update_coloraxes(
        colorbar=dict(
            tickfont=dict(color="#64748b"),
            title=dict(font=dict(color="#52657d")),
        )
    )
    return figure


def _table(frame: pd.DataFrame, *, class_name: str = "data-table") -> str:
    if frame.empty:
        return '<p class="empty">No rows are available for this view.</p>'
    return frame.to_html(
        index=False,
        border=0,
        escape=True,
        classes=class_name,
        na_rep="—",
    )


def _metric(label: str, value: str, note: str = "") -> str:
    return (
        '<article class="metric">'
        f'<span class="metric-label">{html.escape(label)}</span>'
        f'<strong class="metric-value">{html.escape(value)}</strong>'
        f'<span class="metric-note">{html.escape(note)}</span>'
        "</article>"
    )


def _resolve_column(
    requested: str | None, columns: Sequence[str], label: str
) -> str | None:
    if requested is None:
        return None
    if requested not in columns:
        raise ValueError(f"{label} column was not found: {requested}")
    return requested


def _html_document(
    *,
    title: str,
    source_name: str,
    file_format: str,
    file_size_bytes: int,
    frame: pd.DataFrame,
    target_column: str | None,
    positive_value: str | None,
    date_column: str | None,
    latitude_column: str | None,
    longitude_column: str | None,
    score_column: str | None,
    score_higher_is_risk: bool,
    model_features: Sequence[str] | None,
    review_capacity: int,
    max_queue_rows: int,
    include_queue_records: bool,
    check_duplicates: bool,
) -> str:
    numeric_columns = _numeric_columns(frame)
    categorical_columns = _category_columns(frame)
    date_columns = _date_columns(frame)

    if target_column is None:
        target_column = next(
            (
                column
                for column in frame.columns
                if _TARGET_NAME.search(column)
                and frame[column].nunique(dropna=True) == 2
            ),
            None,
        )
    target_column = _resolve_column(target_column, frame.columns, "Target")
    if target_column:
        target_values = frame[target_column].dropna().astype(str).value_counts()
        if positive_value is None:
            positive_value = next(
                (
                    value
                    for value in target_values.index
                    if value.lower() in _POSITIVE_VALUES
                ),
                str(target_values.index[-1]) if len(target_values) == 2 else None,
            )
        else:
            requested_positive = str(positive_value)
            if requested_positive not in target_values.index:
                try:
                    requested_number = float(requested_positive)
                except ValueError:
                    requested_number = np.nan
                numeric_values = pd.to_numeric(
                    pd.Index(target_values.index), errors="coerce"
                )
                numeric_matches = [
                    value
                    for value, numeric_value in zip(target_values.index, numeric_values)
                    if np.isfinite(numeric_value)
                    and np.isfinite(requested_number)
                    and numeric_value == requested_number
                ]
                if len(numeric_matches) == 1:
                    requested_positive = numeric_matches[0]
            if requested_positive not in target_values.index:
                raise ValueError(
                    f"Positive outcome {positive_value!r} is not present in "
                    f"{target_column!r}."
                )
            positive_value = requested_positive
        if positive_value is not None:
            positive_value = str(positive_value)

    date_column = (
        date_column
        if date_column is not None
        else _suggest_column(date_columns, _DATE_NAME)
    )
    date_column = _resolve_column(date_column, frame.columns, "Date/time")
    if date_column and date_column not in date_columns:
        parsed = pd.to_datetime(frame[date_column], errors="coerce")
        if parsed.notna().any():
            frame[date_column] = parsed
            date_columns = _date_columns(frame)
        else:
            raise ValueError(f"Date/time column has no parseable dates: {date_column}")

    latitude_column = (
        latitude_column
        if latitude_column is not None
        else _suggest_column(numeric_columns, re.compile(r"(^lat$|latitude$)", re.I))
    )
    longitude_column = (
        longitude_column
        if longitude_column is not None
        else _suggest_column(numeric_columns, re.compile(r"(^lon$|^lng$|longitude$)", re.I))
    )
    latitude_column = _resolve_column(latitude_column, frame.columns, "Latitude")
    longitude_column = _resolve_column(longitude_column, frame.columns, "Longitude")
    score_column = (
        score_column
        if score_column is not None
        else _suggest_column(numeric_columns, _SCORE_NAME)
    )
    score_column = _resolve_column(score_column, frame.columns, "Score")

    labels: pd.Series | None = None
    if target_column and positive_value is not None:
        target_values = frame[target_column].astype("string")
        observed_target = target_values.notna()
        labels = pd.Series(
            np.where(
                observed_target,
                target_values.eq(positive_value).fillna(False).astype(float),
                np.nan,
            ),
            index=frame.index,
            dtype="float64",
        )

    quality = profile(
        frame,
        title=title,
        include_correlations=True,
        max_correlation_columns=15,
    )
    if check_duplicates:
        from .core import count_duplicate_rows

        quality.data["duplicate_rows"] = count_duplicate_rows(frame)
    summary = quality.summary
    column_profile = quality.columns

    features = list(model_features) if model_features is not None else [
        column
        for column in numeric_columns + categorical_columns
        if column != target_column
        and column != score_column
        and not _ID_NAME.search(column)
        and not _DATE_NAME.search(column)
        and frame[column].nunique(dropna=True) <= 500
    ][:12]
    if len(set(features)) != len(features):
        raise ValueError("model_features must not contain duplicate column names.")
    missing_features = [column for column in features if column not in frame.columns]
    if missing_features:
        raise ValueError(f"Model feature columns were not found: {missing_features}")
    if target_column in features:
        raise ValueError("The target column cannot also be a model feature.")
    if score_column and score_column in features:
        raise ValueError("The score column cannot also be a model feature.")

    model_result: dict[str, Any] | None = None
    model_error: str | None = None
    if target_column and positive_value is not None and features:
        if frame[target_column].nunique(dropna=True) != 2:
            model_error = "Baseline classification requires a binary target."
        else:
            try:
                model_result = _train_baselines(
                    frame,
                    target_column,
                    positive_value,
                    features,
                    date_column,
                    review_capacity,
                )
            except ValueError as error:
                model_error = str(error)

    score_metrics = None
    if labels is not None and score_column:
        score_metrics = _score_metrics(
            labels,
            frame[score_column],
            review_capacity,
            score_higher_is_risk,
        )

    queue_source = pd.DataFrame()
    queue_description = "No risk score is configured and no baseline model was trained."
    if model_result is not None:
        queue_source = model_result["test_frame"].copy()
        queue_source["__radar_score"] = model_result["test_scores"]
        queue_description = (
            "Ranked within the held-out historical test period using the baseline "
            "selected on validation data. This is a retrospective replay, not live risk."
        )
    elif score_column:
        numeric_scores = pd.to_numeric(frame[score_column], errors="coerce")
        valid_scores = numeric_scores.notna() & np.isfinite(numeric_scores)
        queue_source = frame.loc[valid_scores].copy()
        queue_source["__radar_score"] = numeric_scores.loc[valid_scores]
        direction = "descending" if score_higher_is_risk else "ascending"
        queue_source = queue_source.sort_values(
            "__radar_score", ascending=not score_higher_is_risk
        )
        queue_description = (
            f"Ranked by {score_column!r} ({direction}); the score is not assumed "
            "to be a calibrated probability."
        )

    queue_size = (
        min(
            len(queue_source),
            max(1, math.ceil(len(queue_source) * review_capacity / 100)),
        )
        if not queue_source.empty
        else 0
    )
    if queue_size and model_result is not None:
        queue_source = queue_source.sort_values("__radar_score", ascending=False)
        queue_source = queue_source.head(queue_size)
    elif queue_size:
        queue_source = queue_source.head(queue_size)
    queue_positive_count = 0
    if target_column and positive_value and target_column in queue_source:
        queue_positive_count = int(
            queue_source[target_column].astype("string").eq(positive_value).sum()
        )
    queue_for_display = queue_source.head(max_queue_rows).copy()
    if "__radar_score" in queue_for_display:
        queue_for_display["Risk score"] = queue_for_display.pop("__radar_score")
    if not include_queue_records:
        queue_table = (
            '<p class="empty">Record-level rows are disabled. Set '
            "<code>include_queue_records=True</code> to embed the bounded queue.</p>"
        )
    elif queue_for_display.empty:
        queue_table = '<p class="empty">No usable score is available for ranking.</p>'
    else:
        id_columns = [column for column in frame.columns if _ID_NAME.search(column)]
        preferred = (
            id_columns[:1]
            + ([date_column] if date_column else [])
            + [column for column in categorical_columns[:3]]
            + ([target_column] if target_column else [])
            + ["Risk score"]
        )
        display_columns = list(dict.fromkeys(
            column for column in preferred if column in queue_for_display.columns
        ))[:8]
        display = queue_for_display.loc[:, display_columns].copy()
        display["Risk score"] = queue_for_display["Risk score"].map(
            lambda value: f"{float(value):.4f}"
        )
        for column in display.columns:
            display[column] = display[column].map(_text)
        queue_table = _table(display, class_name="data-table queue-table")

    plotly_bundle_included = False

    def chart(figure: go.Figure, div_id: str, height: int = 360) -> str:
        nonlocal plotly_bundle_included
        figure = _figure_style(figure, height)
        markup = pio.to_html(
            figure,
            full_html=False,
            include_plotlyjs=not plotly_bundle_included,
            div_id=div_id,
            config={"responsive": True, "displaylogo": False},
        )
        plotly_bundle_included = True
        return markup

    date_values = (
        pd.to_datetime(frame[date_column], errors="coerce")
        if date_column
        else pd.Series(pd.NaT, index=frame.index)
    )
    if date_column and date_values.notna().any():
        trend_data = pd.DataFrame({"date": date_values})
        trend_data = trend_data.loc[trend_data["date"].notna()].copy()
        trend_data["month"] = trend_data["date"].dt.to_period("M").astype(str)
        if labels is not None:
            trend_data["positive"] = labels.loc[trend_data.index].to_numpy(dtype=float)
            trend = trend_data.groupby("month", as_index=False).agg(
                records=("date", "size"), positive_rate=("positive", "mean")
            )
            trend_figure = px.line(
                trend,
                x="month",
                y="positive_rate",
                markers=True,
                title=f"{positive_value} outcome rate by month",
                labels={"month": "Month", "positive_rate": "Positive rate"},
            )
            trend_figure.update_yaxes(tickformat=".0%")
        else:
            trend = trend_data.groupby("month", as_index=False).size()
            trend_figure = px.bar(
                trend,
                x="month",
                y="size",
                title="Records by month",
                labels={"month": "Month", "size": "Records"},
            )
        trend_chart = chart(trend_figure, "radar-overview-trend")
    else:
        trend_chart = '<p class="empty">Map a date column to show a time trend.</p>'

    overview_group_chart = '<p class="empty">No low-cardinality category is available.</p>'
    if categorical_columns:
        group_column = categorical_columns[0]
        group_frame = pd.DataFrame(
            {"group": frame[group_column].fillna("(missing)").astype(str)}
        )
        group_frame["records"] = 1
        if labels is not None:
            group_frame["positive"] = labels.to_numpy(dtype=float)
        group_summary = group_frame.groupby("group", as_index=False).agg(
            records=("records", "sum"),
            **({"positive_rate": ("positive", "mean")} if labels is not None else {}),
        )
        group_summary = group_summary.nlargest(15, "records")
        metric_column = "positive_rate" if labels is not None else "records"
        group_figure = px.bar(
            group_summary.sort_values(metric_column),
            x=metric_column,
            y="group",
            orientation="h",
            color=metric_column,
            color_continuous_scale=["#bdebe5", "#f4c66b", "#e87575"],
            title=(
                f"{positive_value} outcome rate by {group_column}"
                if labels is not None
                else f"Records by {group_column}"
            ),
            labels={metric_column: "Positive rate" if labels is not None else "Records"},
        )
        if labels is not None:
            group_figure.update_xaxes(tickformat=".0%")
        group_figure.update_layout(coloraxis_showscale=False)
        overview_group_chart = chart(
            group_figure, "radar-overview-groups", max(320, 28 * len(group_summary) + 100)
        )

    model_table = (
        _table(model_result["comparison"], class_name="data-table")
        if model_result is not None
        else ""
    )
    if model_result is not None:
        metrics = model_result["metrics"]
        matrix = [
            [metrics["true_negative"], metrics["false_positive"]],
            [metrics["false_negative"], metrics["true_positive"]],
        ]
        confusion = go.Figure(
            go.Heatmap(
                z=matrix,
                x=["Not flagged", "Flagged"],
                y=["Actually negative", "Actually positive"],
                text=[[f"{value:,}" for value in row] for row in matrix],
                texttemplate="%{text}",
                colorscale=[[0, "#e8f0fc"], [1, "#2764d8"]],
                showscale=False,
                hovertemplate="%{y}<br>%{x}<br>Records: %{z:,}<extra></extra>",
            )
        )
        confusion.update_layout(
            title="Held-out confusion matrix",
            xaxis_title="Prediction at selected threshold",
            yaxis_title="Observed outcome",
            yaxis={"autorange": "reversed"},
        )
        confusion_chart = chart(confusion, "radar-model-confusion", 380)
        model_status = (
            f"Training rows: {model_result['train_rows']:,} · Validation rows: "
            f"{model_result['validation_rows']:,} · Test rows: "
            f"{model_result['test_rows']:,} · Validation-selected model: "
            f"{model_result['best_model']}."
        )
        model_metrics = "".join(
            [
                _metric("Positive outcomes caught", _format_percent(metrics["recall"])),
                _metric("Precision at review capacity", _format_percent(metrics["precision"])),
                _metric("False positives", f"{metrics['false_positive']:,}"),
                _metric("Missed positives", f"{metrics['false_negative']:,}"),
            ]
        )
    else:
        confusion_chart = '<p class="empty">A confusion matrix is available after baseline training.</p>'
        model_status = (
            model_error
            or (
                "Choose a binary target and at least one prediction-time feature "
                "to train baseline models."
            )
        )
        model_metrics = ""

    if score_metrics is not None:
        score_summary = (
            f"Existing score evaluation at {review_capacity}% review capacity: "
            f"precision {_format_percent(score_metrics['precision'])}, "
            f"recall {_format_percent(score_metrics['recall'])}, "
            f"{score_metrics['false_positive']:,} false positives and "
            f"{score_metrics['false_negative']:,} missed positives."
        )
    else:
        score_summary = (
            "Configure a binary target and a score column to evaluate an existing score."
        )

    location_chart = '<p class="empty">Map latitude and longitude columns to enable coordinate analysis.</p>'
    location_summary = ""
    if latitude_column and longitude_column:
        location_frame = (
            frame.loc[frame[target_column].notna()]
            if target_column and positive_value is not None
            else frame
        )
        cells = aggregate_coordinates(
            location_frame,
            latitude_column,
            longitude_column,
            precision=2,
            max_cells=3000,
            target_column=target_column,
            positive_value=positive_value,
            score_column=score_column,
        )
        if not cells.empty:
            map_color = (
                "positive_rate"
                if "positive_rate" in cells and labels is not None
                else "average_score"
                if "average_score" in cells
                else "observations"
            )
            map_title = (
                f"{positive_value} outcome rate by aggregated coordinate cell"
                if map_color == "positive_rate"
                else "Average score by aggregated coordinate cell"
                if map_color == "average_score"
                else "Records by aggregated coordinate cell"
            )
            map_figure = px.scatter_geo(
                cells,
                lat="latitude",
                lon="longitude",
                size="observations",
                color=map_color,
                size_max=20,
                hover_data={
                    "latitude": ":.3f",
                    "longitude": ":.3f",
                    "observations": ":,",
                },
                title=map_title,
                color_continuous_scale=["#bdebe5", "#f4c66b", "#e87575"],
            )
            map_figure.update_geos(
                showland=True,
                landcolor="#f1f5f9",
                showcountries=True,
                countrycolor="#cbd5e1",
                showcoastlines=True,
                coastlinecolor="#cbd5e1",
                fitbounds="locations",
            )
            location_chart = chart(map_figure, "radar-location-map", 560)
            rate_note = (
                f" · Overall positive outcome rate: "
                f"{_format_percent(float(np.average(cells['positive_rate'], weights=cells['observations'])))}"
                if "positive_rate" in cells and labels is not None
                else ""
            )
            location_summary = (
                f"{len(cells):,} rounded cells · "
                f"{int(cells['observations'].sum()):,} records represented{rate_note}. "
                "Coordinates are aggregated; individual locations are not shown."
            )
        else:
            location_summary = "No valid latitude/longitude pairs were found."

    workbench_fields = categorical_columns[:5]
    workbench_select = ""
    workbench_charts = ""
    if workbench_fields:
        chart_blocks: list[str] = []
        options: list[str] = []
        for index, field in enumerate(workbench_fields):
            group_frame = pd.DataFrame(
                {"group": frame[field].fillna("(missing)").astype(str)}
            )
            group_frame["records"] = 1
            if labels is not None:
                group_frame["positive"] = labels.to_numpy(dtype=float)
            grouped = group_frame.groupby("group", as_index=False).agg(
                records=("records", "sum"),
                **({"positive_rate": ("positive", "mean")} if labels is not None else {}),
            )
            grouped = grouped.nlargest(15, "records")
            value_column = "positive_rate" if labels is not None else "records"
            fig = px.bar(
                grouped.sort_values(value_column),
                x=value_column,
                y="group",
                orientation="h",
                color=value_column,
                color_continuous_scale=["#bdebe5", "#f4c66b", "#e87575"],
                title=(
                    f"{positive_value} outcome rate by {field}"
                    if labels is not None
                    else f"Records by {field}"
                ),
                labels={
                    value_column: "Positive rate" if labels is not None else "Records",
                    "group": field,
                },
            )
            if labels is not None:
                fig.update_xaxes(tickformat=".0%")
            fig.update_layout(coloraxis_showscale=False)
            chart_id = f"radar-workbench-{index}"
            active = " active" if index == 0 else ""
            chart_blocks.append(
                f'<div class="workbench-chart{active}" data-group-chart="{index}">'
                f'{chart(fig, chart_id, max(320, 28 * len(grouped) + 100))}</div>'
            )
            options.append(
                f'<option value="{index}">{html.escape(field)}</option>'
            )
        workbench_select = (
            '<label class="field-label" for="workbench-field">Group by</label>'
            f'<select id="workbench-field">{"".join(options)}</select>'
        )
        workbench_charts = "".join(chart_blocks)
    else:
        workbench_charts = (
            '<p class="empty">No low-cardinality category is available for group analysis.</p>'
        )

    column_fields = [
        name
        for name in (
            "column",
            "dtype",
            "nulls",
            "blanks",
            "missing_pct",
            "distinct_estimate",
            "min",
            "median",
            "max",
            "flags",
        )
        if name in column_profile.columns
    ]
    column_table_frame = column_profile.loc[:, column_fields].copy()
    column_table_frame = column_table_frame.rename(
        columns={
            "column": "Field",
            "dtype": "Inferred type",
            "nulls": "Nulls",
            "blanks": "Blank text",
            "missing_pct": "Missing %",
            "distinct_estimate": "Distinct ~",
            "min": "Minimum",
            "median": "Median",
            "max": "Maximum",
            "flags": "Review signals",
        }
    )
    column_table = _table(column_table_frame, class_name="data-table quality-table")
    missing = column_profile.loc[column_profile["missing_pct"].gt(0)].nlargest(
        20, "missing_pct"
    )
    if not missing.empty:
        missing_figure = px.bar(
            missing.sort_values("missing_pct"),
            x="missing_pct",
            y="column",
            orientation="h",
            title="Missing and blank cells by field",
            labels={"missing_pct": "Missing (%)", "column": ""},
            color="missing_pct",
            color_continuous_scale=["#f4c66b", "#e87575"],
        )
        missing_figure.update_xaxes(ticksuffix="%")
        missing_figure.update_layout(coloraxis_showscale=False)
        missing_chart = chart(
            missing_figure, "radar-quality-missingness", max(320, 28 * len(missing) + 100)
        )
    else:
        missing_chart = '<p class="empty success">No null or whitespace-only cells were detected.</p>'

    correlations = quality.data.get("correlations")
    if isinstance(correlations, pd.DataFrame) and len(correlations.columns) >= 2:
        matrix = correlations.to_numpy(dtype=float)
        if np.isfinite(matrix).any():
            correlation_figure = go.Figure(
                go.Heatmap(
                    z=matrix,
                    x=list(correlations.columns),
                    y=list(correlations.index),
                    zmin=-1,
                    zmax=1,
                    colorscale="RdBu",
                    colorbar={"title": "Pearson r"},
                    hovertemplate="%{y} × %{x}<br>r=%{z:.3f}<extra></extra>",
                )
            )
            correlation_figure.update_layout(
                title="Numeric correlation matrix",
                xaxis={"tickangle": -35},
                yaxis={"autorange": "reversed"},
            )
            correlation_chart = chart(
                correlation_figure, "radar-quality-correlation", 420
            )
        else:
            correlation_chart = '<p class="empty">No finite pairwise correlations are available.</p>'
    else:
        correlation_chart = '<p class="empty">At least two numeric fields are needed for correlations.</p>'

    completeness = float(summary["completeness_pct"])
    missing_cells = int(summary["missing_cells"])
    duplicate_count = (
        f"{int(summary['duplicate_rows']):,}"
        if summary["duplicate_rows"] is not None
        else "Not checked"
    )
    outcome_rate = (
        _format_percent(float(labels.mean())) if labels is not None else "Not mapped"
    )
    queue_metrics = "".join(
        [
            _metric("Rows in ranked queue", f"{queue_size:,}"),
            _metric("Positive outcomes in queue", f"{queue_positive_count:,}"),
            _metric("Review capacity", f"{review_capacity}%"),
        ]
    )
    model_warning = (
        '<p class="warning">Baseline models are exploratory. Confirm features are '
        'available at prediction time and review class balance, calibration, and business costs.</p>'
        if model_result is not None
        else ""
    )
    model_error_html = (
        f'<p class="empty">{html.escape(model_status)}</p>' if model_result is None else ""
    )
    output_row_note = (
        f"Showing {len(queue_for_display):,} of {queue_size:,} ranked rows. "
        "Only these bounded queue rows are embedded in this HTML report."
        if include_queue_records and queue_size > len(queue_for_display)
        else (
            f"{len(queue_for_display):,} ranked rows are embedded in this HTML report."
            if include_queue_records and queue_size
            else ""
        )
    )
    selected_target = (
        f"{target_column} = {positive_value}"
        if target_column and positive_value is not None
        else "No outcome mapped"
    )
    source_meta = (
        f"{file_format.upper()} · {file_size_bytes / 1024**2:,.1f} MB · "
        f"{len(frame):,} rows · {len(frame.columns):,} fields"
    )

    charts_and_tables = {
        "overview_trend": trend_chart,
        "overview_groups": overview_group_chart,
        "queue_metrics": queue_metrics,
        "queue_table": queue_table,
        "queue_description": html.escape(queue_description),
        "queue_note": html.escape(output_row_note),
        "model_table": model_table,
        "model_chart": confusion_chart,
        "model_metrics": model_metrics,
        "model_status": html.escape(model_status),
        "model_error": model_error_html,
        "model_warning": model_warning,
        "score_summary": html.escape(score_summary),
        "location_summary": html.escape(location_summary),
        "location_chart": location_chart,
        "workbench_select": workbench_select,
        "workbench_charts": workbench_charts,
        "quality_table": column_table,
        "missing_chart": missing_chart,
        "correlation_chart": correlation_chart,
    }

    template = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>@@title@@ · Radar Analytics</title>
<style>
:root{color-scheme:light;--ink:#172b45;--muted:#60738b;--line:#e4ebf3;--paper:#f4f7fb;--teal:#127b78}
*{box-sizing:border-box}body{margin:0;background:var(--paper);color:var(--ink);font:14px/1.5 "Segoe UI",Arial,sans-serif}
.shell{min-height:100vh;display:grid;grid-template-columns:245px minmax(0,1fr)}
.sidebar{position:sticky;top:0;height:100vh;background:#102a43;color:#e8f0f7;padding:24px 16px;display:flex;flex-direction:column}
.brand{font-size:18px;font-weight:750;letter-spacing:.02em;padding:4px 10px 24px}.brand small{display:block;font-size:9px;letter-spacing:.15em;color:#7fd9cc}
.nav-label{padding:10px;color:#8da5bc;text-transform:uppercase;letter-spacing:.12em;font-size:10px}
.nav{display:grid;gap:6px}.nav button{border:0;border-radius:9px;padding:12px 10px;background:transparent;color:#d7e4f0;text-align:left;font:inherit;cursor:pointer}
.nav button:hover,.nav button.active{background:#1b405d;color:#fff}.nav button.active{box-shadow:inset 3px 0 #4bd1be}
.sidebar-foot{margin-top:auto;color:#9eb2c6;font-size:11px;padding:12px}.dot{display:inline-block;width:8px;height:8px;border-radius:50%;background:#48c9a9;margin-right:7px}
.workspace{min-width:0}.topbar{height:56px;padding:16px 30px;background:#fff;border-bottom:1px solid var(--line);color:#688097;font-size:11px;letter-spacing:.1em;text-transform:uppercase}
.content{max-width:1450px;margin:auto;padding:28px 32px 48px}.page{display:none}.page.active{display:block}
.hero{padding:30px 34px;border-radius:18px;background:linear-gradient(115deg,#102a43,#176c7d);color:#fff;box-shadow:0 12px 28px #17345122;margin-bottom:20px}
.eyebrow{font-size:10px;letter-spacing:.16em;text-transform:uppercase;color:#69e0ca;font-weight:750}.hero h1{font-size:34px;line-height:1.15;margin:8px 0}.hero p{color:#d8e8f2;margin:0}.meta{font-size:11px;color:#d4e5ef;margin-top:16px}
.heading{display:flex;justify-content:space-between;align-items:flex-end;gap:12px;margin:2px 0 18px}.heading h2{margin:0;font-size:25px}.heading p{margin:5px 0 0;color:var(--muted)}.tag{border:1px solid #dce5ee;border-radius:999px;background:#fff;padding:6px 11px;color:#60738b;font-size:11px;white-space:nowrap}
.metrics{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px;margin:16px 0 20px}.metrics.three{grid-template-columns:repeat(3,minmax(0,1fr))}
.metric,.panel{background:#fff;border:1px solid var(--line);border-radius:13px;box-shadow:0 4px 14px #18324c08}
.metric{padding:16px 17px;min-height:94px}.metric-label{display:block;color:#63768d;font-size:11px}.metric-value{display:block;font-size:25px;line-height:1.25;margin-top:4px;font-weight:700;font-variant-numeric:tabular-nums}.metric-note{display:block;color:#8291a3;font-size:10px;margin-top:4px}
.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px;margin:16px 0}.panel{padding:18px;min-width:0}.panel h3{margin:0 0 4px;font-size:16px}.panel-intro{margin:0 0 12px;color:#718197;font-size:12px}.wide{grid-column:1/-1}
.data-table{width:100%;border-collapse:collapse;font-size:11px}.data-table th{position:sticky;top:0;background:#f0f4f8;color:#52657b;text-align:left;font-weight:700}.data-table th,.data-table td{padding:9px 10px;border-bottom:1px solid #e8eef4;vertical-align:top}.table-wrap{max-height:520px;overflow:auto;border:1px solid var(--line);border-radius:9px}.queue-table{white-space:nowrap}.queue-table td{max-width:260px;overflow:hidden;text-overflow:ellipsis}
.controls{display:flex;flex-wrap:wrap;gap:10px;align-items:center;margin:10px 0 14px}.controls input,.controls select,.field-select{min-height:38px;border:1px solid #d7e1eb;border-radius:8px;background:#fff;color:var(--ink);padding:8px 10px;font:inherit}.controls input{flex:1 1 260px}.field-label{font-size:12px;color:var(--muted)}
.empty{background:#f5f8fb;border:1px dashed #d6e0e9;border-radius:10px;padding:20px;color:#63768d}.empty.success{background:#effaf6;color:#24745f}.warning{padding:13px 15px;border-radius:9px;background:#fff7e6;color:#805514;border-left:3px solid #e6ad3d}
.workbench-chart{display:none}.workbench-chart.active{display:block}.footer{border-top:1px solid var(--line);padding:18px 0;margin-top:24px;color:#7b8b9e;font-size:11px}
@media(max-width:1000px){.shell{grid-template-columns:205px minmax(0,1fr)}.content{padding:22px 20px}.metrics{grid-template-columns:repeat(2,minmax(0,1fr))}}
@media(max-width:680px){.shell{display:block}.sidebar{position:static;height:auto;padding:12px}.brand{padding-bottom:10px}.sidebar-foot{display:none}.nav{display:flex;overflow:auto}.nav button{flex:0 0 auto;padding:9px;font-size:11px}.topbar{height:auto;padding:12px}.content{padding:14px 12px}.hero{padding:23px 20px}.hero h1{font-size:27px}.metrics,.metrics.three,.grid{grid-template-columns:1fr}.wide{grid-column:auto}.heading{align-items:flex-start;flex-direction:column}}
@media print{.shell{display:block}.sidebar{display:none}.page{display:block;page-break-after:always}.content{max-width:none;padding:0}.panel,.metric{box-shadow:none}}
</style>
</head>
<body>
<div class="shell">
<aside class="sidebar"><div class="brand">RADAR<small>LOCAL ANALYTICS REPORT</small></div>
<div class="nav-label">Report pages</div><nav class="nav">
<button class="active" data-page-target="overview">01 · Operations overview</button>
<button data-page-target="queue">02 · Risk queue</button>
<button data-page-target="model">03 · Model lab</button>
<button data-page-target="locations">04 · Locations &amp; drivers</button>
<button data-page-target="workbench">05 · Analyst workbench</button>
<button data-page-target="quality">06 · Data Quality Studio</button>
</nav><div class="sidebar-foot"><span class="dot"></span>Generated locally<br>Standalone HTML · no server</div></aside>
<div class="workspace"><header class="topbar">Radar Quality / Interactive analytics report <span style="float:right">@@source_meta@@</span></header>
<main class="content">
<section class="page active" id="page-overview" data-report-page="overview">
<div class="hero"><div class="eyebrow">Local analytics workspace</div><h1>@@title@@</h1><p>Explore performance, prioritize records, inspect model signals, map aggregated locations, and assess data quality.</p><div class="meta">@@source_name@@ · @@source_meta@@ · @@target_summary@@</div></div>
<div class="heading"><div><h2>Performance at a glance</h2><p>Dataset-level indicators and historical patterns.</p></div><span class="tag">Descriptive analysis</span></div>
<div class="metrics">@@overview_metrics@@</div>
<div class="grid"><section class="panel"><h3>Performance over time</h3><p class="panel-intro">Monthly volume or positive-outcome rate, depending on the mapped target.</p>@@overview_trend@@</section>
<section class="panel"><h3>Outcome by group</h3><p class="panel-intro">Top groups by record count; rates are associations, not causes.</p>@@overview_groups@@</section></div>
</section>
<section class="page" id="page-queue" data-report-page="queue">
<div class="heading"><div><div class="eyebrow">02 / Prioritize review</div><h2>Risk queue</h2><p>@@queue_description@@</p></div><span class="tag">Top @@review_capacity@@% review capacity</span></div>
<div class="metrics three">@@queue_metrics@@</div><section class="panel"><h3>Ranked records</h3><p class="panel-intro">@@queue_note@@</p>
<div class="controls"><input id="queue-search" type="search" placeholder="Search the visible queue" aria-label="Search risk queue">
<select id="queue-category" aria-label="Filter by category"><option value="">All visible rows</option></select>
<button class="field-select" id="queue-download" type="button">Download visible queue CSV</button><span id="queue-count"></span></div>
<div class="table-wrap" id="queue-table-wrap">@@queue_table@@</div></section></section>
<section class="page" id="page-model" data-report-page="model">
<div class="heading"><div><div class="eyebrow">03 / Held-out evaluation</div><h2>Model lab</h2><p>@@model_status@@</p></div><span class="tag">@@target_summary@@</span></div>
<section class="panel"><h3>Baseline comparison</h3><p class="panel-intro">Logistic regression and random forest; threshold is selected on validation scores to match review capacity.</p>@@model_table@@</section>
<div class="metrics">@@model_metrics@@</div><section class="panel">@@model_chart@@</section>
<p class="panel-intro">@@score_summary@@</p>@@model_warning@@@@model_error@@
</section>
<section class="page" id="page-locations" data-report-page="locations">
<div class="heading"><div><div class="eyebrow">04 / Geographic patterns</div><h2>Locations &amp; drivers</h2><p>@@location_summary@@</p></div><span class="tag">Rounded coordinate cells</span></div>
<section class="panel">@@location_chart@@</section>
</section>
<section class="page" id="page-workbench" data-report-page="workbench">
<div class="heading"><div><div class="eyebrow">05 / Explore segments</div><h2>Analyst workbench</h2><p>Compare groups and inspect the strongest descriptive patterns.</p></div><span class="tag">Aggregate view</span></div>
<section class="panel"><div class="controls">@@workbench_select@@</div>@@workbench_charts@@</section>
</section>
<section class="page" id="page-quality" data-report-page="quality">
<div class="heading"><div><div class="eyebrow">06 / Completeness &amp; integrity</div><h2>Data Quality Studio</h2><p>Structural checks are review signals; domain rules determine whether a value is valid.</p></div><span class="tag">No source changes</span></div>
<div class="metrics">@@quality_metrics@@</div>
<div class="grid"><section class="panel"><h3>Missingness by field</h3>@@missing_chart@@</section><section class="panel"><h3>Numeric relationships</h3>@@correlation_chart@@</section></div>
<section class="panel"><h3>Column health</h3><div class="controls"><input id="quality-search" type="search" placeholder="Search field names, types, or flags" aria-label="Search column profile"><span id="quality-count"></span></div><div class="table-wrap" id="quality-table-wrap">@@quality_table@@</div></section>
<p class="panel-intro">Completeness does not prove correctness. Zero, negative, missing, and high-cardinality values need domain context. Correlation does not establish causation.</p></section>
<footer class="footer">Radar Quality · Generated from @@source_name@@ · This report is standalone HTML. When queue records are enabled, only the bounded ranked rows are embedded; protect the HTML file accordingly.</footer>
</main></div></div>
<script>
(() => {
  const nav = [...document.querySelectorAll("[data-page-target]")];
  const pages = [...document.querySelectorAll("[data-report-page]")];
  function showPage(name) {
    const active = pages.find((item) => item.dataset.reportPage === name) || pages[0];
    pages.forEach((item) => item.classList.toggle("active", item === active));
    nav.forEach((button) => {
      const selected = button.dataset.pageTarget === active.dataset.reportPage;
      button.classList.toggle("active", selected);
      button.setAttribute("aria-pressed", String(selected));
    });
    if (window.Plotly) {
      setTimeout(() => active.querySelectorAll(".js-plotly-plot").forEach((plot) => Plotly.Plots.resize(plot)), 60);
    }
  }
  nav.forEach((button) => button.addEventListener("click", () => {
    showPage(button.dataset.pageTarget);
    history.replaceState(null, "", "#" + button.dataset.pageTarget);
    window.scrollTo({top: 0, behavior: "smooth"});
  }));
  const queue = document.querySelector("#queue-table-wrap table");
  if (queue) {
    const search = document.getElementById("queue-search");
    const category = document.getElementById("queue-category");
    const rows = [...queue.tBodies[0].rows];
    const categoryIndex = Math.max(0, [...queue.tHead.rows[0].cells].findIndex((cell) => /state|category|region|city/i.test(cell.textContent)));
    [...new Set(rows.map((row) => row.cells[categoryIndex]?.textContent.trim()).filter(Boolean))].sort().forEach((value) => {
      const option = document.createElement("option"); option.value = value; option.textContent = value; category.appendChild(option);
    });
    const applyQueueFilter = () => {
      const query = search.value.toLowerCase().trim(); let shown = 0;
      rows.forEach((row) => {
        const keep = row.textContent.toLowerCase().includes(query)
          && (!category.value || row.cells[categoryIndex]?.textContent.trim() === category.value);
        row.hidden = !keep; if (keep) shown++;
      });
      document.getElementById("queue-count").textContent = `${shown.toLocaleString()} visible`;
    };
    [search, category].forEach((item) => item.addEventListener("input", applyQueueFilter));
    category.addEventListener("change", applyQueueFilter); applyQueueFilter();
    document.getElementById("queue-download").addEventListener("click", () => {
      const visible = rows.filter((row) => !row.hidden);
      const values = [ [...queue.tHead.rows[0].cells].map((cell) => cell.textContent.trim()), ...visible.map((row) => [...row.cells].map((cell) => cell.textContent.trim())) ];
      const csv = values.map((row) => row.map((value) => `"${value.replaceAll('"', '""')}"`).join(",")).join("\r\n");
      const link = document.createElement("a"); link.href = URL.createObjectURL(new Blob([csv], {type:"text/csv"})); link.download = "radar-risk-queue.csv"; link.click(); URL.revokeObjectURL(link.href);
    });
  }
  const qualityTable = document.querySelector("#quality-table-wrap table");
  if (qualityTable) {
    const search = document.getElementById("quality-search");
    const rows = [...qualityTable.tBodies[0].rows];
    const filter = () => {
      const query = search.value.toLowerCase().trim(); let shown = 0;
      rows.forEach((row) => { const keep = row.textContent.toLowerCase().includes(query); row.hidden = !keep; if (keep) shown++; });
      document.getElementById("quality-count").textContent = `${shown.toLocaleString()} of ${rows.length.toLocaleString()} fields`;
    };
    search.addEventListener("input", filter); filter();
  }
  const groupSelect = document.getElementById("workbench-field");
  if (groupSelect) groupSelect.addEventListener("change", () => {
    document.querySelectorAll("[data-group-chart]").forEach((chart) => {
      const active = chart.dataset.groupChart === groupSelect.value;
      chart.classList.toggle("active", active);
      if (active && window.Plotly) Plotly.Plots.resize(chart.querySelector(".js-plotly-plot"));
    });
  });
  showPage(window.location.hash.slice(1) || "overview");
})();
</script></body></html>"""

    overview_metrics = "".join(
        [
            _metric("Rows analyzed", f"{len(frame):,}"),
            _metric("Fields", f"{len(frame.columns):,}"),
            _metric("Cell completeness", f"{completeness:.1f}%"),
            _metric("Null / blank cells", f"{missing_cells:,}"),
            _metric(
                f"{target_column} = {positive_value} share"
                if target_column and positive_value
                else "Outcome",
                outcome_rate,
                f"{int(labels.sum()):,} positive records" if labels is not None else "",
            ),
        ]
    )
    quality_metrics = "".join(
        [
            _metric("Rows × fields", f"{len(frame):,} × {len(frame.columns):,}"),
            _metric("Completeness", f"{completeness:.1f}%"),
            _metric("Null / blank cells", f"{missing_cells:,}"),
            _metric("Exact duplicate rows", duplicate_count),
        ]
    )
    replacements = {
        "title": html.escape(title),
        "source_name": html.escape(source_name),
        "source_meta": html.escape(source_meta),
        "target_summary": html.escape(selected_target),
        "review_capacity": str(review_capacity),
        "overview_metrics": overview_metrics,
        "quality_metrics": quality_metrics,
        **charts_and_tables,
    }
    document = template
    for key, value in replacements.items():
        document = document.replace(f"@@{key}@@", value)
    return document


def generate_dashboard_report(
    data: str | Path | pd.DataFrame,
    output_path: str | Path,
    *,
    title: str | None = None,
    target_column: str | None = None,
    positive_value: Any = None,
    date_column: str | None = None,
    latitude_column: str | None = None,
    longitude_column: str | None = None,
    score_column: str | None = None,
    score_higher_is_risk: bool = True,
    model_features: Sequence[str] | None = None,
    review_capacity: int = 5,
    max_queue_rows: int = 500,
    include_queue_records: bool = True,
    check_duplicates: bool = False,
) -> Path:
    """Write a six-page interactive HTML report from a file path or DataFrame.

    The HTML is generated locally and does not need Streamlit or a web server.
    A bounded set of ranked queue rows is embedded by default; disable that
    behavior for sensitive data.
    """
    if not isinstance(review_capacity, int) or isinstance(review_capacity, bool):
        raise ValueError("review_capacity must be an integer from 1 to 30.")
    if not 1 <= review_capacity <= 30:
        raise ValueError("review_capacity must be an integer from 1 to 30.")
    if (
        not isinstance(max_queue_rows, int)
        or isinstance(max_queue_rows, bool)
        or not 1 <= max_queue_rows <= 10000
    ):
        raise ValueError("max_queue_rows must be an integer from 1 to 10000.")
    if not isinstance(include_queue_records, bool):
        raise TypeError("include_queue_records must be a bool.")
    if not isinstance(check_duplicates, bool):
        raise TypeError("check_duplicates must be a bool.")
    if not isinstance(score_higher_is_risk, bool):
        raise TypeError("score_higher_is_risk must be a bool.")
    if isinstance(model_features, (str, bytes)):
        raise TypeError("model_features must be a sequence of column names.")

    destination = Path(output_path).expanduser().resolve()
    if destination.suffix.lower() != ".html":
        raise ValueError("Dashboard report output must use the .html extension.")

    if isinstance(data, pd.DataFrame):
        source_name = "In-memory DataFrame"
        file_format = "dataframe"
        file_size_bytes = int(data.memory_usage(index=False, deep=True).sum())
        frame = _prepare_frame(data)
    elif isinstance(data, (str, Path)):
        source_path = Path(data).expanduser().resolve()
        if source_path == destination:
            raise ValueError("The HTML output path must not overwrite the source data.")
        frame = _prepare_frame(_read_file(source_path))
        source_name = source_path.name
        file_format = source_path.suffix.lstrip(".")
        file_size_bytes = source_path.stat().st_size
    else:
        raise TypeError("data must be a pandas DataFrame or a local file path.")
    if frame.empty:
        raise ValueError("The selected dataset has no rows.")
    if file_size_bytes > MAX_INTERACTIVE_FILE_BYTES:
        raise ValueError(
            "The interactive HTML report loads data into memory and supports "
            "files up to 256 MB. Use profile() for larger local files."
        )

    report_title = title or (
        f"{Path(source_name).stem.replace('_', ' ').title()} · Radar Analytics"
        if file_format != "dataframe"
        else "Radar Analytics Report"
    )
    document = _html_document(
        title=report_title,
        source_name=source_name,
        file_format=file_format,
        file_size_bytes=file_size_bytes,
        frame=frame,
        target_column=target_column,
        positive_value=positive_value,
        date_column=date_column,
        latitude_column=latitude_column,
        longitude_column=longitude_column,
        score_column=score_column,
        score_higher_is_risk=score_higher_is_risk,
        model_features=model_features,
        review_capacity=review_capacity,
        max_queue_rows=max_queue_rows,
        include_queue_records=include_queue_records,
        check_duplicates=check_duplicates,
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.{uuid4().hex}.tmp")
    try:
        temporary.write_text(document, encoding="utf-8")
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()
    return destination
