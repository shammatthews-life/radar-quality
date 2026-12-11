"""Public report object and convenience profiling API."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np
import pandas as pd

from .core import (
    correlation_matrix,
    profile_dataframe,
    profile_dataset,
    render_profile_report,
)


def _json_safe(value: Any) -> Any:
    if isinstance(value, pd.DataFrame):
        return _json_safe(value.to_dict(orient="records"))
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, (datetime, date, pd.Timestamp)):
        return value.isoformat()
    if isinstance(value, Path):
        return value.name
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return value


@dataclass(slots=True)
class ProfileReport:
    """Aggregate profile results with HTML and JSON export methods."""

    data: dict[str, Any]
    title: str = "Data quality report"

    @property
    def columns(self) -> pd.DataFrame:
        return self.data["profile"].copy()

    @property
    def summary(self) -> dict[str, Any]:
        frame = self.data["profile"]
        missing_cells = int(frame["nulls"].sum() + frame["blanks"].sum())
        cell_count = int(self.data["rows"] * self.data["columns"])
        return {
            "rows": int(self.data["rows"]),
            "columns": int(self.data["columns"]),
            "completeness_pct": (
                100 * (1 - missing_cells / cell_count) if cell_count else 100.0
            ),
            "missing_cells": missing_cells,
            "duplicate_rows": self.data.get("duplicate_rows"),
            "format": str(self.data["format"]),
        }

    def to_html(self) -> str:
        """Return a self-contained, interactive HTML report."""
        return render_profile_report(self.data, title=self.title)

    def to_json(self) -> str:
        """Return aggregate results as JSON without preview/source rows."""
        correlations = self.data.get("correlations")
        payload = {
            "title": self.title,
            "summary": self.summary,
            "columns": self.columns.to_dict(orient="records"),
            "correlations": (
                {
                    "columns": list(correlations.columns),
                    "matrix": correlations.to_numpy().tolist(),
                    "omitted_columns": int(
                        self.data.get("correlation_omitted_columns", 0)
                    ),
                }
                if isinstance(correlations, pd.DataFrame)
                else None
            ),
        }
        return json.dumps(
            _json_safe(payload), ensure_ascii=False, indent=2, allow_nan=False
        )

    def to_file(self, output_path: str | Path) -> Path:
        """Write an HTML or JSON report, creating parent directories as needed."""
        destination = Path(output_path).expanduser().resolve()
        suffix = destination.suffix.lower()
        if suffix == ".html":
            content = self.to_html()
        elif suffix == ".json":
            content = self.to_json()
        else:
            raise ValueError("Report output must use the .html or .json extension.")

        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(
            f".{destination.name}.{uuid4().hex}.tmp"
        )
        try:
            temporary.write_text(content, encoding="utf-8")
            os.replace(temporary, destination)
        finally:
            if temporary.exists():
                temporary.unlink()
        return destination


def profile(
    data: str | Path | pd.DataFrame,
    *,
    title: str | None = None,
    sample_rows: int = 100,
    include_correlations: bool = True,
    max_correlation_columns: int = 20,
) -> ProfileReport:
    """Profile a pandas DataFrame or supported local file for report export."""
    if isinstance(data, pd.DataFrame):
        result = profile_dataframe(data, sample_rows=sample_rows)
        default_title = "DataFrame quality report"
    elif isinstance(data, (str, Path)):
        result = profile_dataset(data, sample_rows=sample_rows)
        default_title = f"{Path(data).name} quality report"
    else:
        raise TypeError("data must be a pandas DataFrame or a local file path.")

    if include_correlations:
        matrix, omitted = correlation_matrix(
            data, max_columns=max_correlation_columns
        )
        result["correlations"] = matrix
        result["correlation_omitted_columns"] = omitted

    return ProfileReport(result, title or default_title)
