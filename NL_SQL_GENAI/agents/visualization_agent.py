from dataclasses import dataclass, field
import re

import altair as alt
import pandas as pd


CHART_LABELS = {
    "line": "Line Chart",
    "bar": "Bar Chart",
    "pie": "Pie Chart",
    "scatter": "Scatter Plot",
    "histogram": "Histogram",
}


@dataclass
class VisualizationPlan:
    """Automatic chart recommendation, axes, filter options, and notes for a result set."""

    suitable: bool
    chart_type: str = ""  # line | bar | pie | scatter | histogram | ""
    available_types: list = field(default_factory=list)
    title: str = ""
    x_col: str | None = None
    y_col: str | None = None
    color_col: str | None = None
    filter_column: str | None = None
    filter_values: list = field(default_factory=list)
    time_columns: list = field(default_factory=list)
    numeric_columns: list = field(default_factory=list)
    categorical_columns: list = field(default_factory=list)
    reason: str = ""
    notes: list = field(default_factory=list)

    def to_dict(self):
        return {
            "suitable": self.suitable,
            "chart_type": self.chart_type,
            "available_types": list(self.available_types),
            "title": self.title,
            "x_col": self.x_col,
            "y_col": self.y_col,
            "color_col": self.color_col,
            "filter_column": self.filter_column,
            "filter_values": list(self.filter_values),
            "time_columns": list(self.time_columns),
            "numeric_columns": list(self.numeric_columns),
            "categorical_columns": list(self.categorical_columns),
            "reason": self.reason,
            "notes": list(self.notes),
        }


def _is_id_like(col_name):
    low = (col_name or "").strip().lower()
    return low == "id" or low.endswith("_id")


def _human_label(col_name):
    return (col_name or "").replace("_", " ").strip().title()


def _looks_like_time_column(col_name, series):
    low = (col_name or "").strip().lower()
    if re.search(
        r"(?:date|_at|month|year|quarter|week|period|time|timestamp|day)$|\b(?:date|month|year|day)\b",
        low,
    ):
        return True
    non_null = series.dropna()
    if non_null.empty:
        return False
    sample = non_null.astype(str).head(12)
    date_matches = sum(
        1 for s in sample if re.match(r"^\d{4}[-/]\d{1,2}(?:[-/]\d{1,2})?$", s.strip())
    )
    return date_matches >= max(2, len(sample) // 2)


def prepare_dataframe(columns, rows):
    """Build a typed DataFrame from query result rows without mutating raw values."""
    if not columns or not rows:
        return pd.DataFrame(columns=columns or [])
    df = pd.DataFrame(rows, columns=columns)
    for col in df.columns:
        if df[col].dtype == "object":
            coerced = pd.to_numeric(df[col], errors="coerce")
            non_null = int(df[col].notna().sum())
            if non_null > 0 and int(coerced.notna().sum()) == non_null:
                df[col] = coerced
    return df


class DataVisualizationAgent:
    """Analyzes SQL execution results to select and build appropriate interactive charts."""

    name = "DataVisualizationAgent"

    def plan(self, question, sql, execution_result):
        columns = list(getattr(execution_result, "columns", None) or [])
        rows = list(getattr(execution_result, "rows", None) or [])
        truncated = bool(getattr(execution_result, "truncated", False))

        if not columns or not rows:
            return VisualizationPlan(
                suitable=False,
                reason="Empty result set; no rows to visualize.",
            )

        df = prepare_dataframe(columns, rows)
        if len(df) == 1 and len(df.columns) == 1:
            return VisualizationPlan(
                suitable=False,
                reason="Single scalar metric is best displayed as a KPI metric card.",
            )

        time_cols = []
        numeric_cols = []
        cat_cols = []
        for col in columns:
            if _looks_like_time_column(col, df[col]):
                time_cols.append(col)
            elif pd.api.types.is_numeric_dtype(df[col]):
                if not _is_id_like(col):
                    numeric_cols.append(col)
            elif not _is_id_like(col):
                cat_cols.append(col)

        if not numeric_cols:
            for col in columns:
                if col not in time_cols and pd.api.types.is_numeric_dtype(df[col]):
                    numeric_cols.append(col)

        if not numeric_cols:
            return VisualizationPlan(
                suitable=False,
                time_columns=time_cols,
                categorical_columns=cat_cols,
                reason="No numeric columns were returned to plot.",
            )

        notes = []
        missing_count = int(df[numeric_cols].isna().sum().sum())
        if missing_count > 0:
            notes.append(f"Omitted {missing_count} missing/NULL numeric value(s) from plotted series.")
        if truncated:
            notes.append("Chart reflects the bounded result window returned by execution.")

        # Determine valid chart types for manual switching
        available = []
        has_multi_time = bool(time_cols) and int(df[time_cols[0]].nunique(dropna=True)) >= 2
        if has_multi_time and numeric_cols and len(df) >= 2:
            available.append("line")
        if (cat_cols or time_cols) and numeric_cols and len(df) >= 2:
            if "bar" not in available:
                available.append("bar")
        if cat_cols and len(numeric_cols) >= 1:
            primary_cat = cat_cols[0]
            uniq_cnt = int(df[primary_cat].nunique(dropna=True))
            y_series = df[numeric_cols[0]].dropna()
            if 2 <= uniq_cnt <= 8 and not y_series.empty and float(y_series.min()) >= 0 and float(y_series.sum()) > 0:
                available.append("pie")
        if len(numeric_cols) >= 2 and len(df) >= 3:
            available.append("scatter")
        if len(df) >= 3:
            available.append("histogram")

        if not available:
            return VisualizationPlan(
                suitable=False,
                time_columns=time_cols,
                numeric_columns=numeric_cols,
                categorical_columns=cat_cols,
                reason="Dataset has too few rows or dimensions for a chart.",
                notes=notes,
            )

        lowered_q = (question or "").lower()
        x_col = None
        y_col = numeric_cols[0]
        color_col = None
        filter_col = None
        filter_vals = []

        # Automatic selection logic
        if has_multi_time and len(df) >= 2:
            chart_type = "line"
            x_col = time_cols[0]
            if cat_cols:
                color_col = cat_cols[0]
                filter_col = cat_cols[0]
                filter_vals = [str(v) for v in df[filter_col].dropna().unique().tolist()[:30]]
            title = (
                f"{_human_label(y_col)} Over {_human_label(x_col)}"
                + (f" by {_human_label(color_col)}" if color_col else "")
            )
            reason = (
                f"Selected line chart for time-series `{x_col}` and `{y_col}`"
                + (f" grouped by `{color_col}`." if color_col else ".")
            )
        elif (
            "pie" in available
            and df[cat_cols[0]].nunique(dropna=True) <= 6
            and re.search(r"\b(?:share|proportion|percentage|breakdown|distribution|composition)\b", lowered_q)
        ):
            chart_type = "pie"
            x_col = cat_cols[0]
            filter_col = cat_cols[0]
            filter_vals = [str(v) for v in df[filter_col].dropna().unique().tolist()[:30]]
            title = f"{_human_label(y_col)} Share by {_human_label(x_col)}"
            reason = f"Selected pie chart for {df[x_col].nunique(dropna=True)} non-negative categories."
        elif cat_cols and len(df) >= 2:
            chart_type = "bar"
            x_col = cat_cols[0]
            if len(cat_cols) >= 2:
                color_col = cat_cols[1]
            filter_col = cat_cols[0]
            filter_vals = [str(v) for v in df[filter_col].dropna().unique().tolist()[:30]]
            if df[x_col].nunique(dropna=True) > 15:
                notes.append(f"Large category set ({df[x_col].nunique()} unique `{x_col}` values); displaying top 15 by `{y_col}`.")
            title = (
                f"{_human_label(y_col)} by {_human_label(x_col)}"
                + (f" ({_human_label(color_col)})" if color_col else "")
            )
            reason = f"Selected bar chart to compare `{y_col}` across `{x_col}`."
        elif len(numeric_cols) >= 2 and len(df) >= 3:
            chart_type = "scatter"
            x_col = numeric_cols[0]
            y_col = numeric_cols[1]
            if cat_cols:
                color_col = cat_cols[0]
                filter_col = cat_cols[0]
                filter_vals = [str(v) for v in df[filter_col].dropna().unique().tolist()[:30]]
            title = f"{_human_label(y_col)} vs {_human_label(x_col)}"
            reason = f"Selected scatter plot to inspect relationship between `{x_col}` and `{y_col}`."
        else:
            chart_type = "histogram"
            x_col = y_col
            title = f"Distribution of {_human_label(y_col)}"
            reason = f"Selected histogram to display frequency distribution of `{y_col}`."

        return VisualizationPlan(
            suitable=True,
            chart_type=chart_type,
            available_types=available,
            title=title,
            x_col=x_col,
            y_col=y_col,
            color_col=color_col,
            filter_column=filter_col,
            filter_values=filter_vals,
            time_columns=time_cols,
            numeric_columns=numeric_cols,
            categorical_columns=cat_cols,
            reason=reason,
            notes=notes,
        )

    def build_chart(self, df, plan, chart_type=None, selected_filters=None, max_categories=15):
        """Construct a formatted Altair chart with title, axis labels, legend, and tooltips."""
        if df is None or df.empty or not plan.suitable:
            return None

        work = df.copy()
        if plan.filter_column and selected_filters is not None and plan.filter_column in work.columns:
            work = work[work[plan.filter_column].astype(str).isin([str(v) for v in selected_filters])]
        if work.empty:
            return None

        chosen = chart_type or plan.chart_type
        y_col = plan.y_col or (plan.numeric_columns[0] if plan.numeric_columns else None)
        x_col = plan.x_col
        color_col = plan.color_col

        if chosen == "line":
            tx = plan.time_columns[0] if plan.time_columns else x_col
            plot_df = work.dropna(subset=[tx, y_col]).copy()
            if plot_df.empty:
                return None
            parsed = pd.to_datetime(plot_df[tx], errors="coerce", format="mixed")
            if parsed.notna().sum() >= max(2, int(len(plot_df) * 0.7)):
                plot_df = plot_df.assign(_sort_t=parsed).sort_values("_sort_t").drop(columns=["_sort_t"])
            tooltip = [tx, y_col] + ([color_col] if color_col and color_col in plot_df.columns else [])
            enc = {
                "x": alt.X(f"{tx}:O", title=_human_label(tx), sort=None),
                "y": alt.Y(f"{y_col}:Q", title=_human_label(y_col), axis=alt.Axis(format=",.2~f")),
                "tooltip": tooltip,
            }
            if color_col and color_col in plot_df.columns:
                enc["color"] = alt.Color(f"{color_col}:N", title=_human_label(color_col))
            return (
                alt.Chart(plot_df)
                .mark_line(point=True)
                .encode(**enc)
                .properties(title=plan.title, height=340)
                .interactive()
            )

        if chosen == "bar":
            bx = x_col or (plan.categorical_columns[0] if plan.categorical_columns else plan.time_columns[0])
            plot_df = work.dropna(subset=[bx, y_col]).copy()
            if plot_df.empty:
                return None
            if plot_df[bx].nunique() > max_categories:
                top_cats = (
                    plot_df.groupby(bx, as_index=False)[y_col]
                    .sum()
                    .sort_values(y_col, ascending=False)
                    .head(max_categories)[bx]
                    .tolist()
                )
                plot_df = plot_df[plot_df[bx].isin(top_cats)]
            tooltip = [bx, y_col] + ([color_col] if color_col and color_col in plot_df.columns else [])
            x_sort = None if bx in (plan.time_columns or []) else "-y"
            enc = {
                "x": alt.X(f"{bx}:N", title=_human_label(bx), sort=x_sort),
                "y": alt.Y(f"{y_col}:Q", title=_human_label(y_col), axis=alt.Axis(format=",.2~f")),
                "tooltip": tooltip,
            }
            if color_col and color_col in plot_df.columns:
                enc["color"] = alt.Color(f"{color_col}:N", title=_human_label(color_col))
                enc["xOffset"] = f"{color_col}:N"
            return (
                alt.Chart(plot_df)
                .mark_bar()
                .encode(**enc)
                .properties(title=plan.title, height=340)
                .interactive()
            )

        if chosen == "pie":
            px = plan.categorical_columns[0] if plan.categorical_columns else x_col
            plot_df = work.dropna(subset=[px, y_col]).groupby(px, as_index=False)[y_col].sum()
            if plot_df.empty:
                return None
            return (
                alt.Chart(plot_df)
                .mark_arc(innerRadius=40)
                .encode(
                    theta=alt.Theta(f"{y_col}:Q", title=_human_label(y_col)),
                    color=alt.Color(f"{px}:N", title=_human_label(px)),
                    tooltip=[px, alt.Tooltip(f"{y_col}:Q", format=",.2f")],
                )
                .properties(title=plan.title, height=340)
            )

        if chosen == "scatter":
            sx = plan.numeric_columns[0]
            sy = plan.numeric_columns[1] if len(plan.numeric_columns) >= 2 else y_col
            plot_df = work.dropna(subset=[sx, sy]).head(500).copy()
            if plot_df.empty:
                return None
            tooltip = [sx, sy] + ([color_col] if color_col and color_col in plot_df.columns else [])
            enc = {
                "x": alt.X(f"{sx}:Q", title=_human_label(sx), axis=alt.Axis(format=",.2~f")),
                "y": alt.Y(f"{sy}:Q", title=_human_label(sy), axis=alt.Axis(format=",.2~f")),
                "tooltip": tooltip,
            }
            if color_col and color_col in plot_df.columns:
                enc["color"] = alt.Color(f"{color_col}:N", title=_human_label(color_col))
            return (
                alt.Chart(plot_df)
                .mark_circle(size=75)
                .encode(**enc)
                .properties(title=plan.title, height=340)
                .interactive()
            )

        # histogram
        hx = y_col
        plot_df = work.dropna(subset=[hx]).head(1000).copy()
        if plot_df.empty:
            return None
        return (
            alt.Chart(plot_df)
            .mark_bar()
            .encode(
                x=alt.X(f"{hx}:Q", bin=alt.Bin(maxbins=15), title=_human_label(hx)),
                y=alt.Y("count()", title="Record Count"),
                tooltip=[alt.Tooltip(f"{hx}:Q", bin=True), "count()"],
            )
            .properties(title=f"Distribution of {_human_label(hx)}", height=340)
            .interactive()
        )
