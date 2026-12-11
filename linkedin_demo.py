"""Generate a screen-recording-friendly Radar Quality demo."""

from __future__ import annotations

import argparse
import webbrowser
from pathlib import Path

from radar_quality import profile


REPOSITORY_ROOT = Path(__file__).resolve().parent
DEFAULT_DATA = REPOSITORY_ROOT.parent / "data" / "raw" / "olist_products_dataset.csv"
DEFAULT_REPORT = REPOSITORY_ROOT / "output" / "radar-quality-linkedin-demo.html"


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Profile a dataset and export LinkedIn-demo HTML and JSON reports."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=DEFAULT_DATA,
        help="CSV, TSV, Parquet, or XLSX file to profile.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_REPORT,
        help="Where to save the standalone HTML report.",
    )
    parser.add_argument(
        "--json-output",
        type=Path,
        help="Where to save the aggregate JSON report (defaults beside the HTML).",
    )
    parser.add_argument(
        "--no-open",
        action="store_true",
        help="Save the reports without opening the HTML report in a browser.",
    )
    args = parser.parse_args()

    data_path = args.data.expanduser().resolve()
    if not data_path.is_file():
        parser.error(
            f"Dataset not found: {data_path}. Provide one with --data <path>."
        )

    html_path = args.output.expanduser().resolve()
    json_path = (
        args.json_output.expanduser().resolve()
        if args.json_output
        else html_path.with_suffix(".json")
    )
    if html_path.suffix.lower() != ".html":
        parser.error("--output must use the .html extension.")
    if json_path.suffix.lower() != ".json":
        parser.error("--json-output must use the .json extension.")
    if html_path == json_path:
        parser.error("HTML and JSON reports must use different output paths.")

    print("=" * 68)
    print("RADAR QUALITY | LINKEDIN SCREEN-RECORDING DEMO")
    print("=" * 68)
    print(f"\n[1/3] Dataset: {data_path}")
    print("[2/3] Profiling locally; source rows are not embedded in the reports.")

    report = profile(data_path, title=f"Radar Quality | {data_path.stem}")
    summary = report.summary
    columns = report.columns
    negative_values = (
        int(columns["negative"].fillna(0).sum())
        if "negative" in columns
        else 0
    )
    zero_values = (
        int(columns["zero"].fillna(0).sum()) if "zero" in columns else 0
    )

    print("\nPROFILE FINDINGS")
    print(f"  Rows scanned:              {summary['rows']:,}")
    print(f"  Columns profiled:           {summary['columns']:,}")
    print(f"  Cell completeness:          {summary['completeness_pct']:.1f}%")
    print(f"  Missing / blank cells:      {summary['missing_cells']:,}")
    print(f"  Negative numeric values:    {negative_values:,}")
    print(f"  Zero numeric values:        {zero_values:,}")
    duplicate_rows = summary["duplicate_rows"]
    print(
        "  Exact duplicate rows:       "
        + ("not checked" if duplicate_rows is None else f"{duplicate_rows:,}")
    )

    incomplete = columns.loc[columns["missing_pct"] > 0].sort_values(
        "missing_pct", ascending=False
    )
    print("\nFIELDS TO REVIEW")
    if incomplete.empty:
        print("  No null or blank values detected.")
    else:
        for _, field in incomplete.head(5).iterrows():
            missing = int(field["nulls"] + field["blanks"])
            print(
                f"  - {field['column']}: {missing:,} missing "
                f"({field['missing_pct']:.2f}%)"
            )
        if len(incomplete) > 5:
            print(f"  - ... and {len(incomplete) - 5:,} more fields")

    print("\n[3/3] Writing shareable reports.")
    report.to_file(html_path)
    report.to_file(json_path)
    print(f"  Interactive HTML: {html_path}")
    print(f"  Aggregate JSON:   {json_path}")
    print("\nReview statistical signals against business rules before calling them errors.")

    if not args.no_open:
        if webbrowser.open_new_tab(html_path.as_uri()):
            print("HTML report opened in your browser.")
        else:
            print(f"Open this report in a browser: {html_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
