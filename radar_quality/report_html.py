"""Self-contained HTML presentation for aggregate profile results."""

from __future__ import annotations

from html import escape
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def render_profile_html(
    profile: dict[str, Any],
    title: str | None,
    numeric_type: Any,
) -> str:
    import plotly.express as px
    import plotly.io as pio

    frame = profile["profile"].copy()
    rows = int(profile["rows"])
    columns = int(profile["columns"])
    missing_by_column = frame["nulls"].fillna(0) + frame["blanks"].fillna(0)
    missing_cells = int(missing_by_column.sum())
    cell_count = rows * columns
    completeness = 100 * (1 - missing_cells / cell_count) if cell_count else 100.0
    flags = frame["flags"].fillna("—").astype(str)
    flagged_columns = int(flags.ne("—").sum())
    high_missing = int(flags.str.contains("High missingness", regex=False).sum())
    constant_columns = int(flags.str.contains("Constant", regex=False).sum())
    high_cardinality = int(flags.str.contains("High cardinality", regex=False).sum())
    numeric_mask = frame["dtype"].astype(str).str.upper().map(
        lambda value: bool(numeric_type.search(value))
    )
    numeric = frame.loc[numeric_mask].copy()

    def numeric_total(field: str) -> int:
        if field not in numeric.columns:
            return 0
        values = pd.to_numeric(numeric[field], errors="coerce").fillna(0)
        return int(values.sum())

    negative_total = numeric_total("negative")
    zero_total = numeric_total("zero")
    negative_fields = (
        int(pd.to_numeric(numeric["negative"], errors="coerce").fillna(0).gt(0).sum())
        if "negative" in numeric
        else 0
    )
    zero_fields = (
        int(pd.to_numeric(numeric["zero"], errors="coerce").fillna(0).gt(0).sum())
        if "zero" in numeric
        else 0
    )

    filename = escape(Path(profile["path"]).name)
    report_title = escape(title or "Data quality report")
    file_format = escape(str(profile["format"]).upper())
    size_mb = int(profile["file_size_bytes"]) / 1024**2
    size_text = f"{size_mb:,.1f} MB"
    duplicate_rows = profile.get("duplicate_rows")
    duplicate_text = (
        f"{int(duplicate_rows):,}" if duplicate_rows is not None else "Not checked"
    )
    missing_columns = int(missing_by_column.gt(0).sum())
    plotly_bundle_included = False

    def chart_markup(figure: Any, div_id: str) -> str:
        nonlocal plotly_bundle_included
        markup = pio.to_html(
            figure,
            full_html=False,
            include_plotlyjs=not plotly_bundle_included,
            div_id=div_id,
            config={"responsive": True, "displaylogo": False},
        )
        plotly_bundle_included = True
        return markup

    def style_figure(figure: Any, height: int = 340) -> Any:
        figure.update_layout(
            template="plotly_white",
            height=height,
            margin={"l": 12, "r": 12, "t": 54, "b": 12},
            paper_bgcolor="rgba(255,255,255,0)",
            plot_bgcolor="rgba(255,255,255,0)",
            font={"family": "Segoe UI, sans-serif", "color": "#64748b", "size": 12},
            title={"font": {"size": 16, "color": "#17243a"}},
        )
        return figure

    type_counts = (
        frame["dtype"]
        .fillna("Unknown")
        .astype(str)
        .value_counts()
        .rename_axis("data_type")
        .reset_index(name="columns")
    )
    type_figure = px.pie(
        type_counts,
        names="data_type",
        values="columns",
        hole=0.68,
        color_discrete_sequence=[
            "#19a999",
            "#3b82f6",
            "#f0a34a",
            "#8b7cf6",
            "#e36c83",
        ],
        title="Data type composition",
    )
    type_figure.update_traces(textinfo="percent", textposition="inside")
    type_chart = chart_markup(
        style_figure(type_figure, 320), "radar-quality-type-composition"
    )

    coverage = frame.assign(
        completeness_pct=100 - frame["missing_pct"].fillna(0)
    )
    coverage = coverage.nsmallest(15, "completeness_pct").sort_values(
        "completeness_pct"
    )
    coverage_figure = px.bar(
        coverage,
        x="completeness_pct",
        y="column",
        orientation="h",
        color="completeness_pct",
        color_continuous_scale=["#e87979", "#f0b35d", "#20a78f"],
        range_x=[0, 100],
        labels={"completeness_pct": "Non-empty cells (%)", "column": ""},
        title="Completeness by field · lowest 15",
    )
    coverage_figure.update_layout(coloraxis_showscale=False)
    coverage_figure.update_xaxes(ticksuffix="%")
    coverage_chart = chart_markup(
        style_figure(coverage_figure, max(320, 38 * len(coverage) + 100)),
        "radar-quality-field-completeness",
    )

    missing_plot = (
        frame.loc[frame["missing_pct"].gt(0)]
        .nlargest(20, "missing_pct")
        .sort_values("missing_pct")
    )
    if not missing_plot.empty:
        missing_figure = px.bar(
            missing_plot,
            x="missing_pct",
            y="column",
            orientation="h",
            labels={"missing_pct": "Null + blank cells (%)", "column": ""},
            color="missing_pct",
            color_continuous_scale=["#f5c46b", "#e87979"],
            title="Fields with missing or blank values",
            hover_data={"nulls": True, "blanks": True},
        )
        missing_figure.update_layout(coloraxis_showscale=False)
        missing_figure.update_xaxes(ticksuffix="%")
        missing_figure = style_figure(
            missing_figure, max(300, 38 * len(missing_plot) + 100)
        )
        missing_chart = chart_markup(
            missing_figure, "radar-quality-missingness-overview"
        )
        missing_health_chart = chart_markup(
            missing_figure, "radar-quality-missingness-health"
        )
    else:
        missing_chart = (
            '<div class="empty-state success"><span class="state-icon">✓</span>'
            "<strong>No missing or whitespace-only values detected</strong>"
            "<span>This is a completeness signal, not proof that the data is correct.</span></div>"
        )
        missing_health_chart = missing_chart

    numeric_signal_rows = []
    for _, row in numeric.iterrows():
        negatives = int(row.get("negative", 0) or 0)
        zeros = int(row.get("zero", 0) or 0)
        if negatives:
            numeric_signal_rows.append(
                {"column": str(row["column"]), "kind": "Negative", "count": negatives}
            )
        if zeros:
            numeric_signal_rows.append(
                {"column": str(row["column"]), "kind": "Zero", "count": zeros}
            )
    if numeric_signal_rows:
        signal_frame = pd.DataFrame(numeric_signal_rows)
        signal_figure = px.bar(
            signal_frame,
            x="count",
            y="column",
            color="kind",
            barmode="group",
            orientation="h",
            color_discrete_map={"Negative": "#e87979", "Zero": "#f0ad55"},
            labels={"count": "Observed values", "column": ""},
            title="Numeric zero and negative counts",
        )
        signal_chart = chart_markup(
            style_figure(
                signal_figure,
                max(300, 42 * signal_frame["column"].nunique() + 100),
            ),
            "radar-quality-numeric-signals",
        )
    else:
        signal_chart = (
            '<div class="empty-state"><span class="state-icon">i</span>'
            "<strong>No zero or negative numeric values detected</strong>"
            "<span>Zero and negative values can still be valid for some business fields.</span></div>"
        )

    correlations = profile.get("correlations")
    correlation_pairs: list[tuple[str, str, float]] = []
    has_correlation_values = False
    if isinstance(correlations, pd.DataFrame) and len(correlations.columns) >= 2:
        correlation_values = correlations.to_numpy(dtype="float64")
        has_correlation_values = bool(np.isfinite(correlation_values).any())
        for left_index, left in enumerate(correlations.columns):
            for right_index in range(left_index + 1, len(correlations.columns)):
                value = correlations.iloc[left_index, right_index]
                if pd.notna(value) and np.isfinite(float(value)):
                    correlation_pairs.append(
                        (
                            str(left),
                            str(correlations.columns[right_index]),
                            float(value),
                        )
                    )
        correlation_pairs.sort(key=lambda pair: abs(pair[2]), reverse=True)

    if (
        isinstance(correlations, pd.DataFrame)
        and len(correlations.columns) >= 2
        and has_correlation_values
    ):
        correlation_figure = px.imshow(
            correlations,
            zmin=-1,
            zmax=1,
            color_continuous_midpoint=0,
            color_continuous_scale="RdBu",
            aspect="auto",
            text_auto=".2f",
            title="Numeric Pearson correlation matrix",
        )
        correlation_chart = chart_markup(
            style_figure(
                correlation_figure,
                max(360, 42 * len(correlations.columns) + 120),
            ),
            "radar-quality-correlations",
        )
    else:
        correlation_chart = (
            '<div class="empty-state"><span class="state-icon">i</span>'
            "<strong>No pairwise correlation chart available</strong>"
            "<span>At least two numeric fields with varying values are required.</span></div>"
        )

    if correlation_pairs:
        pair_rows = "".join(
            "<tr>"
            f"<td>{escape(left)}</td><td>{escape(right)}</td>"
            f'<td><span class="corr-value {"positive" if value >= 0 else "negative"}">'
            f"{value:+.3f}</span></td></tr>"
            for left, right, value in correlation_pairs[:8]
        )
        pair_table = (
            '<div class="table-wrap"><table class="compact-table">'
            "<thead><tr><th>Field A</th><th>Field B</th><th>Pearson r</th></tr></thead>"
            f"<tbody>{pair_rows}</tbody></table></div>"
        )
    else:
        pair_table = (
            '<div class="empty-state"><span class="state-icon">i</span>'
            "<strong>No valid numeric pairs to rank</strong>"
            "<span>Constant fields or insufficient numeric variation can produce undefined correlations.</span></div>"
        )

    omitted_correlations = int(profile.get("correlation_omitted_columns", 0))
    omitted_note = (
        f'<p class="note">The correlation view is bounded; {omitted_correlations} '
        "additional numeric fields were omitted.</p>"
        if omitted_correlations
        else ""
    )
    duplicate_note = (
        "Exact duplicate detection was not run; use count_duplicate_rows() when that check is relevant."
        if duplicate_rows is None
        else (
            "No excess exact duplicate rows were found."
            if int(duplicate_rows) == 0
            else "Review repeated full rows before deciding whether they are invalid."
        )
    )

    def check_card(label: str, value: str, detail: str, state: str) -> str:
        return (
            f'<article class="check-card {escape(state)}">'
            f'<div class="check-top"><span>{escape(label)}</span>'
            f'<span class="state-pill">{escape(state.replace("-", " "))}</span></div>'
            f'<strong>{escape(value)}</strong><p>{escape(detail)}</p></article>'
        )

    checks = "".join(
        [
            check_card(
                "Null and blank cells",
                f"{missing_cells:,}",
                f"{missing_columns:,} field(s) contain null or whitespace-only values. "
                "Check business meaning before imputing or removing them.",
                "review" if missing_cells else "clear",
            ),
            check_card(
                "Negative numeric values",
                f"{negative_total:,}",
                f"Observed across {negative_fields:,} numeric field(s). A negative value "
                "is only invalid when the field's business rules prohibit it.",
                "review" if negative_total else "clear",
            ),
            check_card(
                "Zero numeric values",
                f"{zero_total:,}",
                f"Observed across {zero_fields:,} numeric field(s). Zero may be a valid "
                "measurement, not a missing value.",
                "context" if zero_total else "clear",
            ),
            check_card(
                "High missingness fields",
                f"{high_missing:,}",
                "Profile rule: at least 20% of values are null or blank.",
                "review" if high_missing else "clear",
            ),
            check_card(
                "Constant fields",
                f"{constant_columns:,}",
                "Only one distinct non-empty value was observed; check whether the field is useful.",
                "review" if constant_columns else "clear",
            ),
            check_card(
                "Exact duplicate rows",
                duplicate_text,
                duplicate_note,
                "context"
                if duplicate_rows is None
                else ("review" if int(duplicate_rows) else "clear"),
            ),
            check_card(
                "High-cardinality fields",
                f"{high_cardinality:,}",
                "Often expected for identifiers. Confirm whether each field is a key before treating it as a quality issue.",
                "context" if high_cardinality else "clear",
            ),
        ]
    )

    field_labels = {
        "column": "Column",
        "dtype": "Data type",
        "rows": "Rows",
        "nulls": "Nulls",
        "blanks": "Blanks",
        "missing_pct": "Missing %",
        "distinct_estimate": "Distinct (est.)",
        "distinct_pct": "Distinct %",
        "flags": "Review signals",
        "min": "Min",
        "q1": "Q1",
        "median": "Median",
        "q3": "Q3",
        "max": "Max",
        "mean": "Mean",
        "std": "Std dev",
        "skew": "Skew",
        "negative": "Negative",
        "zero": "Zero",
    }

    def format_cell(field: str, value: Any) -> str:
        if pd.isna(value):
            return "—"
        if field in {"column", "dtype", "flags"}:
            return str(value)
        number = float(value)
        if field in {
            "rows",
            "nulls",
            "blanks",
            "distinct_estimate",
            "negative",
            "zero",
        }:
            return f"{int(number):,}"
        if field in {"missing_pct", "distinct_pct"}:
            return f"{number:.2f}%"
        return f"{number:,.3f}"

    def make_table(data: pd.DataFrame, fields: list[str], table_id: str) -> str:
        visible_fields = [field for field in fields if field in data.columns]
        headers = "".join(
            f'<th><button type="button" data-sort-index="{index}">'
            f'{escape(field_labels.get(field, field))}</button></th>'
            for index, field in enumerate(visible_fields)
        )
        body_rows = []
        for _, row in data.iterrows():
            row_flags = str(row.get("flags", "—"))
            row_type = str(row.get("dtype", "Unknown"))
            cells = "".join(
                f'<td data-sort-value="{escape(str(row.get(field, "")), quote=True)}">'
                f"{escape(format_cell(field, row.get(field)))}</td>"
                for field in visible_fields
            )
            body_rows.append(
                f'<tr data-type="{escape(row_type, quote=True)}" '
                f'data-flagged="{str(row_flags != "—").lower()}">{cells}</tr>'
            )
        return (
            f'<div class="table-wrap"><table class="data-table" id="{table_id}">'
            f"<thead><tr>{headers}</tr></thead>"
            f"<tbody>{''.join(body_rows)}</tbody></table></div>"
        )

    fields = [
        field
        for field in (
            "column",
            "dtype",
            "rows",
            "nulls",
            "blanks",
            "missing_pct",
            "distinct_estimate",
            "distinct_pct",
            "flags",
            "min",
            "q1",
            "median",
            "q3",
            "max",
            "mean",
            "std",
            "skew",
            "negative",
            "zero",
        )
        if field in frame.columns
    ]
    column_table = make_table(frame, fields, "column-table")
    data_types = sorted(frame["dtype"].dropna().astype(str).unique())
    type_options = "".join(
        f'<option value="{escape(dtype, quote=True)}">{escape(dtype)}</option>'
        for dtype in data_types
    )
    numeric_fields = [
        field
        for field in (
            "column",
            "min",
            "q1",
            "median",
            "q3",
            "max",
            "mean",
            "std",
            "skew",
            "negative",
            "zero",
        )
        if field in numeric.columns
    ]
    numeric_table = (
        make_table(numeric, numeric_fields, "numeric-summary-table")
        if not numeric.empty
        else (
            '<div class="empty-state"><span class="state-icon">i</span>'
            "<strong>No numeric fields in this dataset</strong>"
            "<span>Numeric summaries are not applicable to this input.</span></div>"
        )
    )
    completeness_note = (
        f"{missing_cells:,} null or blank cells across {missing_columns:,} field(s)."
        if missing_cells
        else "No null or whitespace-only cells were detected in the scanned fields."
    )
    high_cardinality_note = (
        f"{high_cardinality:,} high-cardinality field(s) were identified; "
        "these are commonly IDs and are not automatically treated as errors."
    )
    row_count_text = f"{rows:,}"
    column_count_text = f"{columns:,}"

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="description" content="Offline data quality profile and column diagnostics">
<title>{report_title} · {filename}</title>
<style>
* {{ box-sizing: border-box; }}
:root {{ color-scheme: light; --ink:#17243a; --muted:#64748b; --line:#e4eaf2; --navy:#101b2d; }}
body {{ margin:0; background:#f4f7fb; color:var(--ink); font:14px/1.5 "Segoe UI",sans-serif; }}
button,input,select {{ font:inherit; }}
.app-shell {{ min-height:100vh; display:grid; grid-template-columns:248px minmax(0,1fr); }}
.sidebar {{ height:100vh; position:sticky; top:0; display:flex; flex-direction:column; padding:26px 16px 18px; background:var(--navy); color:#d7e2ee; }}
.brand {{ display:flex; align-items:center; gap:12px; padding:0 10px 28px; }}
.brand-mark {{ width:38px; height:38px; display:grid; place-items:center; border-radius:12px; background:linear-gradient(135deg,#29c5ae,#2f80ed); color:white; font-size:20px; font-weight:800; }}
.brand strong {{ display:block; color:white; letter-spacing:.12em; font-size:13px; }}
.brand small {{ display:block; margin-top:2px; color:#8fa4ba; font-size:9px; letter-spacing:.15em; }}
.side-label {{ padding:0 12px 10px; color:#7f95ad; font-size:10px; letter-spacing:.13em; text-transform:uppercase; }}
.report-nav {{ display:grid; gap:6px; }}
.nav-button {{ display:flex; align-items:center; gap:11px; padding:11px 12px; border:0; border-radius:10px; background:transparent; color:#b7c5d5; text-align:left; cursor:pointer; }}
.nav-button:hover {{ background:#1b2b42; color:white; }}
.nav-button.active {{ background:#1c344b; color:white; box-shadow:inset 3px 0 #28c3ad; }}
.nav-number {{ width:22px; color:#7f9ab2; font-size:11px; font-variant-numeric:tabular-nums; }}
.sidebar-footer {{ margin-top:auto; padding:15px 10px 0; border-top:1px solid #26364b; color:#8fa4ba; font-size:11px; }}
.local-dot {{ display:inline-block; width:7px; height:7px; margin-right:7px; border-radius:50%; background:#33c6a8; }}
.workspace {{ min-width:0; }}
.topbar {{ min-height:58px; display:flex; justify-content:space-between; align-items:center; gap:18px; padding:12px 34px; border-bottom:1px solid var(--line); background:rgba(255,255,255,.82); }}
.eyebrow {{ color:#718198; font-size:10px; font-weight:700; letter-spacing:.13em; text-transform:uppercase; }}
.top-meta {{ color:var(--muted); font-size:12px; text-align:right; }}
.content {{ max-width:1580px; margin:0 auto; padding:26px 34px 42px; }}
.hero {{ position:relative; overflow:hidden; padding:28px 32px; border-radius:18px; background:radial-gradient(circle at 88% 20%,rgba(36,193,172,.35),transparent 30%),linear-gradient(115deg,#11233b,#183b58 72%,#116b70); color:white; box-shadow:0 14px 36px rgba(21,48,75,.12); }}
.hero::after {{ content:""; position:absolute; width:230px; height:230px; right:4%; top:-135px; border:1px solid rgba(255,255,255,.16); border-radius:50%; box-shadow:0 0 0 24px rgba(255,255,255,.03),0 0 0 50px rgba(255,255,255,.025); }}
.hero .eyebrow {{ color:#8de0d4; }}
.hero h1 {{ position:relative; z-index:1; margin:9px 0 5px; font-size:clamp(24px,3vw,34px); line-height:1.2; }}
.hero p,.hero-meta {{ position:relative; z-index:1; }}
.hero p {{ max-width:760px; margin:7px 0 0; color:#cfdae6; }}
.hero-meta {{ margin-top:16px; color:#a9bdcf; font-size:12px; overflow-wrap:anywhere; }}
.kpi-grid {{ display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:13px; margin:18px 0; }}
.kpi-card,.panel,.check-card {{ min-width:0; border:1px solid var(--line); border-radius:14px; background:white; box-shadow:0 4px 14px rgba(22,42,66,.035); }}
.kpi-card {{ min-height:108px; padding:17px 18px; }}
.kpi-label {{ color:var(--muted); font-size:12px; }}
.kpi-value {{ display:block; margin-top:8px; font-size:25px; line-height:1.1; font-weight:750; font-variant-numeric:tabular-nums; }}
.kpi-note {{ margin-top:7px; color:#8593a5; font-size:11px; }}
.panel {{ padding:20px; }}
.panel h2,.page-heading h2 {{ margin:0; font-size:17px; }}
.panel-intro {{ margin:5px 0 14px; color:var(--muted); font-size:12px; }}
.panel-grid {{ display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:16px; margin-top:16px; }}
.single-panel {{ margin-top:16px; }}
.section-title {{ margin:25px 0 11px; font-size:15px; }}
.page-heading {{ display:flex; justify-content:space-between; align-items:end; gap:16px; margin:4px 0 18px; }}
.page-heading p {{ margin:5px 0 0; color:var(--muted); }}
.page-tag {{ padding:6px 10px; border-radius:999px; background:#e8f6f3; color:#137f72; font-size:11px; font-weight:700; white-space:nowrap; }}
.report-page {{ display:none; }}
.report-page.active {{ display:block; animation:appear .18s ease-out; }}
@keyframes appear {{ from {{ opacity:.65; transform:translateY(3px); }} to {{ opacity:1; transform:translateY(0); }} }}
.quality-note {{ margin-top:14px; padding:13px 15px; border:1px solid #dce8f3; border-radius:10px; background:#f7faff; color:#566a82; font-size:12px; }}
.check-grid {{ display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:12px; }}
.check-card {{ padding:16px; border-left:3px solid #d6dee8; }}
.check-card.review {{ border-left-color:#e6a543; }}
.check-card.clear {{ border-left-color:#23a889; }}
.check-card.context {{ border-left-color:#528bce; }}
.check-top {{ display:flex; justify-content:space-between; align-items:center; gap:8px; color:#64748b; font-size:11px; }}
.state-pill {{ padding:3px 7px; border-radius:999px; background:#f0f3f7; color:#637289; font-size:9px; font-weight:700; text-transform:uppercase; }}
.review .state-pill {{ background:#fff3dc; color:#966111; }}
.clear .state-pill {{ background:#e8f7f1; color:#13785f; }}
.context .state-pill {{ background:#edf4ff; color:#35639a; }}
.check-card strong {{ display:block; margin-top:12px; font-size:22px; }}
.check-card p {{ margin:6px 0 0; color:var(--muted); font-size:11px; }}
.empty-state {{ min-height:138px; display:flex; flex-direction:column; align-items:flex-start; justify-content:center; gap:6px; padding:20px; border:1px dashed #d5dfe8; border-radius:12px; background:#f9fbfd; }}
.empty-state strong {{ color:#31435b; font-size:13px; }}
.empty-state span:last-child {{ color:var(--muted); font-size:11px; }}
.empty-state.success {{ border-color:#cbeee0; background:#f1fbf7; }}
.state-icon {{ width:23px; height:23px; display:grid; place-items:center; border-radius:50%; background:#e8eef5; color:#51708e; font-weight:800; }}
.success .state-icon {{ background:#d9f4e8; color:#16785d; }}
.note {{ padding:10px 12px; border-left:3px solid #3b82f6; border-radius:5px; background:#f1f6fd; color:#52657e; font-size:11px; }}
.method-list {{ display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:10px; margin:0; padding:0; list-style:none; }}
.method-list li {{ padding:13px 14px; border:1px solid var(--line); border-radius:10px; background:#fbfcfe; }}
.method-list strong {{ display:block; margin-bottom:4px; color:#33475f; font-size:12px; }}
.method-list span {{ color:var(--muted); font-size:11px; }}
.control-row {{ display:flex; flex-wrap:wrap; align-items:center; gap:10px; margin:14px 0; }}
.control-row input[type="search"],.control-row select {{ min-height:38px; padding:8px 11px; border:1px solid #d8e1eb; border-radius:9px; background:white; color:var(--ink); }}
.control-row input[type="search"] {{ flex:1 1 240px; }}
.control-row select {{ min-width:170px; }}
.checkbox-filter {{ display:flex; align-items:center; gap:7px; color:#52657e; font-size:12px; }}
.result-count {{ margin-left:auto; color:#718198; font-size:11px; }}
.table-wrap {{ max-height:560px; overflow:auto; border:1px solid var(--line); border-radius:10px; }}
.data-table,.compact-table {{ width:100%; border-collapse:separate; border-spacing:0; font-size:11px; white-space:nowrap; }}
.data-table th,.compact-table th {{ position:sticky; top:0; z-index:1; background:#f3f6fa; color:#53647b; text-align:left; }}
.data-table th button {{ padding:10px 9px; border:0; background:transparent; color:inherit; font-size:inherit; font-weight:700; cursor:pointer; }}
.data-table td,.compact-table td {{ padding:9px; border-top:1px solid #edf1f5; color:#43536a; }}
.data-table td:first-child {{ color:#1f344e; font-weight:650; }}
.data-table tbody tr:hover td,.compact-table tbody tr:hover td {{ background:#f7fafc; }}
.data-table tr[hidden] {{ display:none; }}
.table-footnote {{ margin-top:9px; color:#78889b; font-size:11px; }}
.corr-value {{ font-weight:700; font-variant-numeric:tabular-nums; }}
.corr-value.positive {{ color:#187b69; }}
.corr-value.negative {{ color:#b85b5b; }}
.report-footer {{ padding:24px 4px 0; color:#7a899a; font-size:11px; }}
.report-footer strong {{ color:#53657b; }}
@media (max-width:1000px) {{
  .app-shell {{ grid-template-columns:205px minmax(0,1fr); }}
  .content {{ padding:22px 20px 34px; }}
  .topbar {{ padding:12px 20px; }}
  .kpi-grid {{ grid-template-columns:repeat(2,minmax(0,1fr)); }}
  .check-grid,.panel-grid {{ grid-template-columns:repeat(2,minmax(0,1fr)); }}
}}
@media (max-width:680px) {{
  .app-shell {{ display:block; }}
  .sidebar {{ position:static; height:auto; padding:12px; }}
  .brand {{ padding:0 7px 12px; }}
  .side-label,.sidebar-footer {{ display:none; }}
  .report-nav {{ display:flex; overflow-x:auto; }}
  .nav-button {{ flex:0 0 auto; padding:9px; font-size:11px; }}
  .nav-number {{ display:none; }}
  .topbar {{ min-height:48px; padding:9px 14px; }}
  .content {{ padding:14px 12px 26px; }}
  .hero {{ padding:22px 19px; }}
  .kpi-grid,.check-grid,.panel-grid,.method-list {{ grid-template-columns:1fr; }}
  .kpi-grid {{ gap:8px; }}
  .kpi-card {{ min-height:94px; padding:13px; }}
  .kpi-value {{ font-size:21px; }}
  .page-heading {{ align-items:flex-start; flex-direction:column; }}
  .result-count {{ width:100%; margin-left:0; }}
}}
@media print {{
  .app-shell {{ display:block; }}
  .sidebar {{ display:none; }}
  .report-page {{ display:block; page-break-after:always; }}
  .content {{ max-width:none; padding:0; }}
  .topbar {{ padding:8px 0; }}
}}
</style>
</head>
<body>
<div class="app-shell">
  <aside class="sidebar">
    <div class="brand"><span class="brand-mark">R</span><div><strong>RADAR</strong><small>QUALITY INTELLIGENCE</small></div></div>
    <div class="side-label">Profile sections</div>
    <nav class="report-nav" aria-label="Report sections">
      <button class="nav-button active" type="button" data-page-target="overview" aria-pressed="true"><span class="nav-number">01</span>Executive overview</button>
      <button class="nav-button" type="button" data-page-target="health" aria-pressed="false"><span class="nav-number">02</span>Data health</button>
      <button class="nav-button" type="button" data-page-target="columns" aria-pressed="false"><span class="nav-number">03</span>Column explorer</button>
      <button class="nav-button" type="button" data-page-target="relationships" aria-pressed="false"><span class="nav-number">04</span>Relationships</button>
    </nav>
    <div class="sidebar-footer"><span class="local-dot"></span>Generated locally<br>Standalone · offline report</div>
  </aside>
  <div class="workspace">
    <div class="topbar"><span class="eyebrow">Data quality / Profile report</span><span class="top-meta">{file_format} · {size_text} · Aggregate-only</span></div>
    <main class="content">
      <section class="report-page active" data-report-page="overview">
        <div class="hero">
          <div class="eyebrow">Dataset intelligence · Local analysis</div>
          <h1>{report_title}</h1>
          <p>Understand the shape, completeness, and statistical signals in your dataset before using it for reporting or machine learning.</p>
          <div class="hero-meta">{filename} · {file_format} · {size_text} · {rows:,} records scanned</div>
        </div>
        <div class="kpi-grid">
          <article class="kpi-card"><div class="kpi-label">Records profiled</div><strong class="kpi-value">{rows:,}</strong><div class="kpi-note">Source rows scanned</div></article>
          <article class="kpi-card"><div class="kpi-label">Fields profiled</div><strong class="kpi-value">{columns:,}</strong><div class="kpi-note">{len(numeric):,} numeric · {max(columns - len(numeric), 0):,} non-numeric</div></article>
          <article class="kpi-card"><div class="kpi-label">Cell completeness</div><strong class="kpi-value">{completeness:.1f}%</strong><div class="kpi-note">{missing_cells:,} null or blank cells</div></article>
          <article class="kpi-card"><div class="kpi-label">Fields with review signals</div><strong class="kpi-value">{flagged_columns:,}</strong><div class="kpi-note">Signals are prompts, not confirmed defects</div></article>
        </div>
        <div class="quality-note"><strong>Analyst readout:</strong> {escape(completeness_note)} This profile uses structural and statistical checks; business-specific validation rules still need to be defined.</div>
        <div class="panel-grid">
          <section class="panel"><h2>Field composition</h2><p class="panel-intro">Data types inferred by DuckDB while scanning the source.</p>{type_chart}</section>
          <section class="panel"><h2>Completeness by field</h2><p class="panel-intro">Lowest-coverage fields first; blank strings are counted alongside nulls.</p>{coverage_chart}</section>
        </div>
        <h2 class="section-title">What to review next</h2>
        <div class="panel-grid">
          <section class="panel"><h2>Missingness</h2><p class="panel-intro">{escape(completeness_note)}</p>{missing_chart}</section>
          <section class="panel"><h2>Interpretation guardrails</h2><p class="panel-intro">Avoid turning a statistical signal into an unverified business conclusion.</p><ul class="method-list">
            <li><strong>Completeness is not correctness</strong><span>100% populated data can still contain invalid, duplicated, or mis-keyed values.</span></li>
            <li><strong>Zeros and negatives need context</strong><span>They are counted, but not automatically classified as errors.</span></li>
            <li><strong>Identifiers often look unique</strong><span>{escape(high_cardinality_note)}</span></li>
            <li><strong>No source records are embedded</strong><span>This standalone report contains aggregate statistics and column names only.</span></li>
          </ul></section>
        </div>
      </section>

      <section class="report-page" data-report-page="health">
        <div class="page-heading"><div><div class="eyebrow">02 / Review signals</div><h2>Data health checks</h2><p>Counts and thresholds are shown explicitly. Confirm each signal against the field's meaning.</p></div><span class="page-tag">No automatic cleaning applied</span></div>
        <div class="check-grid">{checks}</div>
        <div class="panel-grid">
          <section class="panel"><h2>Missingness by field</h2><p class="panel-intro">Top fields by null and whitespace-only percentage.</p>{missing_health_chart}</section>
          <section class="panel"><h2>Numeric value checks</h2><p class="panel-intro">Observed zeros and negatives across numeric columns; neither is inherently invalid.</p>{signal_chart}</section>
        </div>
        <section class="panel single-panel"><h2>How to interpret these checks</h2><p class="panel-intro">The profiler deliberately separates evidence from action.</p>
          <ul class="method-list">
            <li><strong>High missingness threshold</strong><span>A field is flagged when at least 20% of rows are null or blank. This is a review threshold, not a drop rule.</span></li>
            <li><strong>Constant fields</strong><span>One distinct non-empty value was observed. Constants can be expected in a filtered or single-period extract.</span></li>
            <li><strong>Duplicate rows</strong><span>Exact duplicate counting is opt-in because it can be expensive on wide or large files. The report shows “Not checked” until requested.</span></li>
            <li><strong>High cardinality</strong><span>Fields with more than 20 distinct values and at least 70% uniqueness are flagged as likely identifiers or near-identifiers.</span></li>
          </ul>
          <p class="note">Suggested workflow: verify source-system rules, investigate affected records at source, and write explicit validation tests before cleaning or excluding data.</p>
        </section>
      </section>

      <section class="report-page" data-report-page="columns">
        <div class="page-heading"><div><div class="eyebrow">03 / Field-level analysis</div><h2>Column explorer</h2><p>Search, filter, and sort the full profile without exposing source rows.</p></div><span class="page-tag">{columns:,} fields</span></div>
        <section class="panel">
          <div class="control-row">
            <input id="column-search" type="search" placeholder="Search column names, types, or signals" aria-label="Search columns">
            <select id="type-filter" aria-label="Filter by data type"><option value="">All data types</option>{type_options}</select>
            <label class="checkbox-filter"><input id="flag-filter" type="checkbox"> Review signals only</label>
            <span class="result-count" id="column-result-count">{columns:,} columns</span>
          </div>
          {column_table}
          <p class="table-footnote">Distinct counts are approximate. Numeric statistics summarize the full source; source values are not included.</p>
        </section>
      </section>

      <section class="report-page" data-report-page="relationships">
        <div class="page-heading"><div><div class="eyebrow">04 / Statistical relationships</div><h2>Relationships & numeric profile</h2><p>Pairwise linear association among numeric columns; this does not establish cause or direction.</p></div><span class="page-tag">Pearson correlation</span></div>
        <section class="panel"><h2>Correlation matrix</h2><p class="panel-intro">The view is bounded to the configured set of numeric columns; undefined values are omitted from pair rankings.</p>{correlation_chart}{omitted_note}</section>
        <div class="panel-grid">
          <section class="panel"><h2>Largest observed pairwise correlations</h2><p class="panel-intro">Ranked by absolute Pearson r; these associations are descriptive, not causal.</p>{pair_table}</section>
          <section class="panel"><h2>Numeric field summaries</h2><p class="panel-intro">Range, quartiles, center, spread, skew, and value counts where applicable.</p>{numeric_table}</section>
        </div>
        <section class="panel single-panel"><h2>Modeling and reporting cautions</h2><p class="panel-intro">A correlation matrix is a diagnostic aid, not a feature-selection or fairness audit.</p><ul class="method-list">
          <li><strong>Check time and entity leakage</strong><span>Column-level statistics cannot determine whether a feature was available at prediction time.</span></li>
          <li><strong>Investigate skew and range</strong><span>Large ranges or skew may reflect valid long tails, units, or data-entry problems.</span></li>
          <li><strong>Define domain constraints</strong><span>Use source documentation to set allowed ranges, required keys, and cross-field consistency rules.</span></li>
          <li><strong>Do not infer causation</strong><span>Confounding, aggregation, and selection effects can produce misleading correlations.</span></li>
        </ul></section>
      </section>
      <footer class="report-footer"><strong>Radar Quality</strong> · Generated locally · {file_format} · {size_text}. This report contains aggregate statistics, not source records. Findings are descriptive signals, not proof of error, causation, or unfairness.</footer>
    </main>
  </div>
</div>
<script>
(() => {{
  const navButtons = [...document.querySelectorAll("[data-page-target]")];
  const pages = [...document.querySelectorAll("[data-report-page]")];
  const showPage = (pageName) => {{
    const target = pages.find((page) => page.dataset.reportPage === pageName) || pages[0];
    pages.forEach((page) => page.classList.toggle("active", page === target));
    navButtons.forEach((button) => {{
      const active = button.dataset.pageTarget === target.dataset.reportPage;
      button.classList.toggle("active", active);
      button.setAttribute("aria-pressed", String(active));
    }});
  }};
  navButtons.forEach((button) => button.addEventListener("click", () => {{
    showPage(button.dataset.pageTarget);
    window.scrollTo({{ top: 0, behavior: "smooth" }});
  }}));

  const table = document.getElementById("column-table");
  if (table) {{
    const search = document.getElementById("column-search");
    const typeFilter = document.getElementById("type-filter");
    const flagFilter = document.getElementById("flag-filter");
    const rows = [...table.tBodies[0].rows];
    const resultCount = document.getElementById("column-result-count");
    const filterRows = () => {{
      const query = search.value.trim().toLowerCase();
      const selectedType = typeFilter.value;
      let shown = 0;
      rows.forEach((row) => {{
        const matches = row.textContent.toLowerCase().includes(query)
          && (!selectedType || row.dataset.type === selectedType)
          && (!flagFilter.checked || row.dataset.flagged === "true");
        row.hidden = !matches;
        if (matches) shown += 1;
      }});
      resultCount.textContent = `${{shown.toLocaleString()}} of ${{rows.length.toLocaleString()}} columns`;
    }};
    [search, typeFilter, flagFilter].forEach((control) => control.addEventListener("input", filterRows));
    typeFilter.addEventListener("change", filterRows);
    table.querySelectorAll("th button[data-sort-index]").forEach((button) => {{
      let ascending = true;
      button.addEventListener("click", () => {{
        const index = Number(button.dataset.sortIndex);
        const sorted = [...table.tBodies[0].rows].sort((left, right) => {{
          const a = left.cells[index].dataset.sortValue || left.cells[index].textContent.trim();
          const b = right.cells[index].dataset.sortValue || right.cells[index].textContent.trim();
          const numberA = Number(a.replace(/,/g, "").replace(/%/g, ""));
          const numberB = Number(b.replace(/,/g, "").replace(/%/g, ""));
          if (Number.isFinite(numberA) && Number.isFinite(numberB)) {{
            return (numberA - numberB) * (ascending ? 1 : -1);
          }}
          return a.localeCompare(b, undefined, {{ numeric: true, sensitivity: "base" }})
            * (ascending ? 1 : -1);
        }});
        ascending = !ascending;
        sorted.forEach((row) => table.tBodies[0].appendChild(row));
        filterRows();
      }});
    }});
  }}
  showPage(window.location.hash.slice(1) || "overview");
}})();
</script>
</body>
</html>"""
