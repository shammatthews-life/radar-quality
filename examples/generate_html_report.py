"""Generate a standalone HTML analytics report from a local dataset."""

from pathlib import Path
import webbrowser

from radar_quality import generate_dashboard_report


# Edit these values to match your local file and its column names.
DATA_PATH = Path(r"D:\data\your_dataset.csv")
OUTPUT_PATH = Path(__file__).resolve().parents[1] / "output" / "analytics-report.html"
TITLE = "Delivery Risk Analytics"
TARGET_COLUMN = "late_delivery"
POSITIVE_VALUE = 1
DATE_COLUMN = "order_purchase_timestamp"
LATITUDE_COLUMN = "customer_latitude"
LONGITUDE_COLUMN = "customer_longitude"
MODEL_FEATURES = [
    "order_value",
    "freight_value",
    "item_count",
    "promised_days",
    "route_distance_km",
    "customer_state",
    "seller_state",
    "product_category",
    "purchase_hour",
    "purchase_weekday",
]
OPEN_REPORT = True


def main() -> None:
    if not DATA_PATH.is_file():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}. Edit DATA_PATH in this script."
        )

    report_path = generate_dashboard_report(
        DATA_PATH,
        OUTPUT_PATH,
        title=TITLE,
        target_column=TARGET_COLUMN,
        positive_value=POSITIVE_VALUE,
        date_column=DATE_COLUMN,
        latitude_column=LATITUDE_COLUMN,
        longitude_column=LONGITUDE_COLUMN,
        model_features=MODEL_FEATURES,
        review_capacity=5,
        check_duplicates=True,
    )
    print(f"Standalone HTML report created: {report_path}")
    print("The report is self-contained and does not start a web server.")
    if OPEN_REPORT:
        webbrowser.open(report_path.as_uri())


if __name__ == "__main__":
    main()
