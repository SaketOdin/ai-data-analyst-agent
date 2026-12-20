"""Chart generation: a Vega-Lite v5 spec (always) and a PNG (when matplotlib is installed).

The spec embeds the plotted rows inline, so a run record is self-contained: any
Vega-Lite renderer (the web UI, a notebook, vega-embed) can redraw it later without
re-querying the database.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

ChartType = Literal["bar", "line", "scatter", "histogram", "table"]
CHART_TYPES: tuple[str, ...] = ("bar", "line", "scatter", "histogram", "table")
VEGA_LITE_SCHEMA = "https://vega.github.io/schema/vega-lite/v5.json"


class ChartError(ValueError):
    pass


def _field_type(records: list[dict[str, Any]], field: str) -> str:
    for r in records:
        v = r.get(field)
        if v is None:
            continue
        if isinstance(v, bool):
            return "nominal"
        if isinstance(v, int | float):
            return "quantitative"
        if isinstance(v, str) and len(v) >= 10 and v[4] == "-" and v[7] == "-":
            return "temporal"
        return "nominal"
    return "nominal"


def build_vega_lite(
    *,
    chart_type: str,
    title: str,
    records: list[dict[str, Any]],
    x: str,
    y: str | None,
    series: str | None,
) -> dict[str, Any]:
    if chart_type not in CHART_TYPES:
        raise ChartError(f"unknown chart_type {chart_type!r}; use one of {CHART_TYPES}")
    columns = set(records[0]) if records else set()
    for name, field in (("x", x), ("y", y), ("series", series)):
        if field and records and field not in columns:
            raise ChartError(f"{name} column {field!r} is not in the query result columns {sorted(columns)}")
    if chart_type in ("bar", "line", "scatter") and not y:
        raise ChartError(f"{chart_type} charts need a y column")

    spec: dict[str, Any] = {"$schema": VEGA_LITE_SCHEMA, "title": title, "data": {"values": records}}
    if chart_type == "table":
        spec["mark"] = "text"
        spec["transform"] = [{"window": [{"op": "row_number", "as": "row"}]}]
        spec["encoding"] = {"y": {"field": "row", "type": "ordinal", "axis": None}, "text": {"field": x}}
        spec["usermeta"] = {"columns": sorted(columns)}
        return spec
    if chart_type == "histogram":
        spec["mark"] = "bar"
        spec["encoding"] = {
            "x": {"field": x, "bin": {"maxbins": 30}, "type": "quantitative"},
            "y": {"aggregate": "count", "type": "quantitative"},
        }
        return spec

    mark = {"bar": "bar", "line": {"type": "line", "point": True}, "scatter": "point"}[chart_type]
    spec["mark"] = mark
    encoding: dict[str, Any] = {
        "x": {"field": x, "type": _field_type(records, x)},
        "y": {"field": y, "type": _field_type(records, y or "")},
        "tooltip": [{"field": f} for f in sorted(columns)],
    }
    if chart_type == "bar" and encoding["x"]["type"] == "nominal":
        encoding["x"]["sort"] = "-y"
    if series:
        encoding["color"] = {"field": series, "type": "nominal"}
    spec["encoding"] = encoding
    return spec


def render_png(
    path: Path,
    *,
    chart_type: str,
    title: str,
    records: list[dict[str, Any]],
    x: str,
    y: str | None,
    series: str | None,
) -> bool:
    """Render a static PNG. Returns False (and writes nothing) if matplotlib is missing."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False
    if chart_type == "table":
        return False

    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=110)
    try:
        if chart_type == "histogram":
            ax.hist([r[x] for r in records if isinstance(r.get(x), int | float)], bins=30)
            ax.set_ylabel("count")
        else:
            groups: dict[Any, list[dict[str, Any]]] = {}
            for r in records:
                groups.setdefault(r.get(series) if series else None, []).append(r)
            for key, rows in groups.items():
                xs = [str(r[x]) if chart_type == "bar" else r[x] for r in rows]
                ys: Any = [r.get(y) if y else None for r in rows]
                label = None if key is None else str(key)
                if chart_type == "bar":
                    ax.bar(xs, ys, label=label)
                elif chart_type == "line":
                    ax.plot(xs, ys, marker="o", label=label)
                else:
                    ax.scatter(xs, ys, label=label, s=12)
            if series:
                ax.legend(fontsize=8)
            ax.set_ylabel(y or "")
        ax.set_xlabel(x)
        ax.set_title(title)
        ax.tick_params(axis="x", labelrotation=30, labelsize=8)
        fig.tight_layout()
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path)
    finally:
        plt.close(fig)
    return True
