"""Generate and open a Radar Quality report for a screen-recording demo."""

from __future__ import annotations

import argparse
import webbrowser
from pathlib import Path

from radar_quality import profile


REPOSITORY_ROOT = Path(__file__).resolve().parent
DEFAULT_DATA = (
    REPOSITORY_ROOT.parent / "data" / "raw" / "olist_products_dataset.csv"
)
DEFAULT_REPORT = REPOSITORY_ROOT / "output" / "radar-quality-olist-demo.html"


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Profile a dataset and open its interactive HTML report."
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
        help="Where to save the HTML report.",
    )
    parser.add_argument(
        "--no-open",
        action="store_true",
        help="Save the report without opening a browser.",
    )
    args = parser.parse_args()

    data_path = args.data.expanduser().resolve()
    if not data_path.is_file():
        parser.error(
            f"Dataset not found: {data_path}. Provide one with --data <path>."
        )

    print("=" * 62)
    print("RADAR QUALITY | INTERACTIVE DATA PROFILE")
    print("=" * 62)
    print(f"Input: {data_path}")
    print("Profiling locally. Large files may take a little longer...")

    report = profile(data_path, title=f"Radar Quality | {data_path.stem}")
    summary = report.summary
    columns = report.columns
    missing_cells = int(summary["missing_cells"])
    duplicate_rows = summary["duplicate_rows"]

    print("\nPROFILE SUMMARY")
    print(f"Rows: {summary['rows']:,}")
    print(f"Columns: {summary['columns']:,}")
    print(f"Completeness: {summary['completeness_pct']:.1f}%")
    print(f"Missing / blank cells: {missing_cells:,}")
    if "negative" in columns and "zero" in columns:
        negative_values = int(columns["negative"].fillna(0).sum())
        zero_values = int(columns["zero"].fillna(0).sum())
        print(f"Negative numeric values: {negative_values:,}")
        print(f"Zero numeric values: {zero_values:,}")
    else:
        print("Numeric value checks: not applicable (no numeric fields detected)")
    print(
        "Exact duplicate rows: "
        + ("not checked" if duplicate_rows is None else f"{duplicate_rows:,}")
    )

    output_path = args.output.expanduser().resolve()
    report.to_file(output_path)
    print(f"\nHTML report saved to: {output_path}")
    if not args.no_open:
        if webbrowser.open_new_tab(output_path.as_uri()):
            print("Report opened in your browser. Ready to record.")
        else:
            print(f"Open this file in your browser: {output_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
