from dataclasses import dataclass, field
import math
import re

import pandas as pd


@dataclass
class InsightItem:
    """Single factual insight discovered from executed SQL results."""

    title: str
    observation: str
    insight_type: str  # extreme | summary | trend | comparison | distribution | relationship | quality
    possible_explanation: str = ""
    metrics: dict = field(default_factory=dict)

    def to_dict(self):
        return {
            "title": self.title,
            "observation": self.observation,
            "insight_type": self.insight_type,
            "possible_explanation": self.possible_explanation,
            "metrics": dict(self.metrics),
        }


@dataclass
class InsightReport:
    """Structured dataset profile, factual observations, and follow-up suggestions."""

    insights: list = field(default_factory=list)
    narrative: str = ""
    data_profile: dict = field(default_factory=dict)
    follow_up_prompts: list = field(default_factory=list)

    def to_dict(self):
        return {
            "insights": [
                item.to_dict() if isinstance(item, InsightItem) else dict(item)
                for item in self.insights
            ],
            "narrative": self.narrative,
            "data_profile": dict(self.data_profile),
            "follow_up_prompts": list(self.follow_up_prompts),
        }


def _fmt_num(val):
    if val is None or (isinstance(val, float) and (math.isnan(val) or math.isinf(val))):
        return "N/A"
    if isinstance(val, int):
        return f"{val:,}"
    if float(val).is_integer():
        return f"{int(val):,}"
    return f"{float(val):,.2f}"


def _is_id_like(col_name):
    low = (col_name or "").strip().lower()
    return low == "id" or low.endswith("_id")


def _looks_like_time_column(col_name, series):
    low = (col_name or "").strip().lower()
    if re.search(r"(?:date|_at|month|year|quarter|week|period|time|timestamp)$|\b(?:date|month|year)\b", low):
        return True
    non_null = series.dropna()
    if non_null.empty:
        return False
    sample = non_null.astype(str).head(12)
    date_matches = sum(
        1
        for s in sample
        if re.match(r"^\d{4}[-/]\d{1,2}(?:[-/]\d{1,2})?$", s.strip())
    )
    return date_matches >= max(2, len(sample) // 2)


def _try_parse_time_sort_key(series):
    parsed = pd.to_datetime(series, errors="coerce", format="mixed")
    if parsed.notna().sum() >= max(2, int(len(series) * 0.7)):
        return parsed
    return None


class DataInsightAgent:
    """Analyzes SQL execution result tables with pandas to surface grounded statistical insights."""

    name = "DataInsightAgent"

    def analyze(self, question, sql, execution_result):
        columns = list(getattr(execution_result, "columns", None) or [])
        rows = list(getattr(execution_result, "rows", None) or [])
        truncated = bool(getattr(execution_result, "truncated", False))
        row_limit = int(getattr(execution_result, "row_limit", len(rows) or 0) or 0)

        if not columns or not rows:
            profile = {
                "row_count": 0,
                "column_count": len(columns),
                "missing_cells": 0,
                "duplicate_rows": 0,
                "numeric_columns": [],
                "categorical_columns": [],
                "time_columns": [],
                "truncated": truncated,
            }
            item = InsightItem(
                title="Empty Result Set",
                observation="The query returned 0 rows, so no numeric or group trends were observed.",
                insight_type="quality",
                possible_explanation=(
                    "The active filters or date range may not match any stored records."
                ),
            )
            return InsightReport(
                insights=[item],
                narrative=item.observation,
                data_profile=profile,
                follow_up_prompts=[
                    "Broaden the filter conditions or remove the time limit to inspect available rows."
                ],
            )

        df = pd.DataFrame(rows, columns=columns)
        duplicate_rows = int(df.duplicated().sum())
        missing_by_col = {col: int(df[col].isna().sum()) for col in columns if int(df[col].isna().sum()) > 0}
        total_missing = sum(missing_by_col.values())

        # Detect column roles cleanly
        time_cols = []
        numeric_cols = []
        categorical_cols = []

        for col in columns:
            if _looks_like_time_column(col, df[col]):
                time_cols.append(col)
                continue
            if pd.api.types.is_numeric_dtype(df[col]):
                if not _is_id_like(col):
                    numeric_cols.append(col)
                continue
            # Coerce object columns when predominantly numeric
            coerced = pd.to_numeric(df[col], errors="coerce")
            non_null_count = int(df[col].notna().sum())
            if non_null_count > 0 and int(coerced.notna().sum()) == non_null_count:
                df[col] = coerced
                if not _is_id_like(col):
                    numeric_cols.append(col)
            else:
                if not _is_id_like(col):
                    categorical_cols.append(col)

        # Fallback: include ID-like numeric column only if no non-ID numeric columns exist
        if not numeric_cols:
            for col in columns:
                if col not in time_cols and pd.api.types.is_numeric_dtype(df[col]):
                    numeric_cols.append(col)

        profile = {
            "row_count": len(df),
            "column_count": len(columns),
            "missing_cells": total_missing,
            "missing_by_column": missing_by_col,
            "duplicate_rows": duplicate_rows,
            "numeric_columns": numeric_cols,
            "categorical_columns": categorical_cols,
            "time_columns": time_cols,
            "truncated": truncated,
        }

        insights = []
        follow_ups = []

        primary_metric = numeric_cols[0] if numeric_cols else None
        primary_label = (
            time_cols[0]
            if time_cols
            else (categorical_cols[0] if categorical_cols else None)
        )

        # 1. Time-series analysis (monthly / chronological trends & period-over-period deltas)
        if time_cols and primary_metric:
            t_col = time_cols[0]
            ts_df = df[[t_col, primary_metric]].dropna(subset=[t_col, primary_metric]).copy()
            if len(ts_df) >= 2:
                # Aggregate duplicate timestamps/periods cleanly if multiple rows share a period
                grouped_ts = ts_df.groupby(t_col, sort=False, as_index=False)[primary_metric].sum()
                sort_keys = _try_parse_time_sort_key(grouped_ts[t_col])
                if sort_keys is not None:
                    grouped_ts = grouped_ts.assign(_sort_key=sort_keys).sort_values("_sort_key").drop(columns=["_sort_key"])
                grouped_ts = grouped_ts.reset_index(drop=True)

                if len(grouped_ts) >= 2:
                    total_val = float(grouped_ts[primary_metric].sum())
                    avg_val = float(grouped_ts[primary_metric].mean())
                    max_idx = grouped_ts[primary_metric].idxmax()
                    min_idx = grouped_ts[primary_metric].idxmin()
                    max_period = grouped_ts.loc[max_idx, t_col]
                    max_val = float(grouped_ts.loc[max_idx, primary_metric])
                    min_period = grouped_ts.loc[min_idx, t_col]
                    min_val = float(grouped_ts.loc[min_idx, primary_metric])

                    insights.append(
                        InsightItem(
                            title=f"Peak and Low Periods ({primary_metric})",
                            observation=(
                                f"Observed across {len(grouped_ts)} periods: `{max_period}` recorded the highest "
                                f"`{primary_metric}` ({_fmt_num(max_val)}), while `{min_period}` recorded the lowest "
                                f"({_fmt_num(min_val)}), a difference of {_fmt_num(max_val - min_val)}."
                            ),
                            insight_type="extreme",
                            metrics={
                                "max_period": str(max_period),
                                "max_value": max_val,
                                "min_period": str(min_period),
                                "min_value": min_val,
                            },
                        )
                    )
                    insights.append(
                        InsightItem(
                            title=f"Period Summary ({primary_metric})",
                            observation=(
                                f"Total `{primary_metric}` across the {len(grouped_ts)} periods is {_fmt_num(total_val)}, "
                                f"with an average of {_fmt_num(avg_val)} per `{t_col}`."
                            ),
                            insight_type="summary",
                            metrics={"total": total_val, "average": avg_val, "periods": len(grouped_ts)},
                        )
                    )

                    # Period-over-period changes
                    diffs = grouped_ts[primary_metric].diff()
                    valid_diffs = diffs.dropna()
                    if not valid_diffs.empty:
                        best_jump_idx = valid_diffs.idxmax()
                        worst_drop_idx = valid_diffs.idxmin()
                        best_jump = float(valid_diffs.loc[best_jump_idx])
                        worst_drop = float(valid_diffs.loc[worst_drop_idx])
                        first_val = float(grouped_ts.loc[0, primary_metric])
                        last_val = float(grouped_ts.loc[len(grouped_ts) - 1, primary_metric])
                        net_delta = last_val - first_val
                        pct_str = (
                            f" ({(net_delta / abs(first_val)) * 100:+.1f}%)"
                            if first_val != 0
                            else ""
                        )
                        trend_parts = [
                            f"From `{grouped_ts.loc[0, t_col]}` to `{grouped_ts.loc[len(grouped_ts) - 1, t_col]}`, "
                            f"`{primary_metric}` changed by {_fmt_num(net_delta)}{pct_str}."
                        ]
                        if best_jump > 0:
                            trend_parts.append(
                                f"Largest period-over-period gain was +{_fmt_num(best_jump)} in `{grouped_ts.loc[best_jump_idx, t_col]}`."
                            )
                        if worst_drop < 0:
                            trend_parts.append(
                                f"Largest period-over-period decline was {_fmt_num(worst_drop)} in `{grouped_ts.loc[worst_drop_idx, t_col]}`."
                            )
                        insights.append(
                            InsightItem(
                                title="Period-to-Period Changes",
                                observation=" ".join(trend_parts),
                                insight_type="trend",
                                possible_explanation=(
                                    "Observed changes reflect the returned rows; underlying causes such as "
                                    "seasonality or promotions are not recorded in this result table."
                                ),
                                metrics={"net_change": net_delta, "max_gain": best_jump, "max_drop": worst_drop},
                            )
                        )
                    follow_ups.append(
                        f"Which {t_col} had {primary_metric} above the average of {_fmt_num(avg_val)}?"
                    )

        # 2. Numeric summary & extremes (when not already covered by time series, or for additional metrics)
        if primary_metric and not (time_cols and len(df) >= 2):
            series = df[primary_metric].dropna()
            if len(series) >= 1:
                total_val = float(series.sum())
                mean_val = float(series.mean())
                median_val = float(series.median())
                max_val = float(series.max())
                min_val = float(series.min())

                if len(series) == 1:
                    insights.append(
                        InsightItem(
                            title=f"Observed {primary_metric}",
                            observation=f"The returned row reports `{primary_metric}` = {_fmt_num(total_val)}.",
                            insight_type="summary",
                            metrics={"value": total_val},
                        )
                    )
                else:
                    max_row = df.loc[series.idxmax()]
                    min_row = df.loc[series.idxmin()]
                    max_label = f" (`{max_row[primary_label]}`)" if primary_label else ""
                    min_label = f" (`{min_row[primary_label]}`)" if primary_label else ""
                    insights.append(
                        InsightItem(
                            title=f"Highest & Lowest `{primary_metric}`",
                            observation=(
                                f"Observed `{primary_metric}` ranges from a minimum of {_fmt_num(min_val)}{min_label} "
                                f"to a maximum of {_fmt_num(max_val)}{max_label} (spread: {_fmt_num(max_val - min_val)})."
                            ),
                            insight_type="extreme",
                            metrics={"min": min_val, "max": max_val, "spread": max_val - min_val},
                        )
                    )
                    insights.append(
                        InsightItem(
                            title=f"Statistical Summary (`{primary_metric}`)",
                            observation=(
                                f"Across {len(series)} non-null row(s), `{primary_metric}` totals {_fmt_num(total_val)} "
                                f"with mean {_fmt_num(mean_val)} and median {_fmt_num(median_val)}."
                            ),
                            insight_type="summary",
                            metrics={"total": total_val, "mean": mean_val, "median": median_val, "count": len(series)},
                        )
                    )
                    follow_ups.append(f"Explain why `{primary_metric}` varies between {_fmt_num(min_val)} and {_fmt_num(max_val)}")

        # 3. Group / Categorical dominance & comparisons
        if categorical_cols:
            g_col = categorical_cols[0]
            if primary_metric and len(df) >= 2:
                grouped = df[[g_col, primary_metric]].dropna().groupby(g_col, as_index=False)[primary_metric].sum()
                if len(grouped) >= 2:
                    grouped = grouped.sort_values(primary_metric, ascending=False).reset_index(drop=True)
                    top_name = grouped.loc[0, g_col]
                    top_val = float(grouped.loc[0, primary_metric])
                    bot_name = grouped.loc[len(grouped) - 1, g_col]
                    bot_val = float(grouped.loc[len(grouped) - 1, primary_metric])
                    grand_total = float(grouped[primary_metric].sum())
                    share_pct = (top_val / grand_total * 100.0) if grand_total > 0 else 0.0
                    insights.append(
                        InsightItem(
                            title=f"Group Comparison by `{g_col}`",
                            observation=(
                                f"Among {len(grouped)} `{g_col}` groups, `{top_name}` leads with {_fmt_num(top_val)} "
                                + (f"({share_pct:.1f}% of total)" if grand_total > 0 else "")
                                + f", compared to `{bot_name}` at {_fmt_num(bot_val)}."
                            ),
                            insight_type="comparison",
                            metrics={
                                "top_group": str(top_name),
                                "top_value": top_val,
                                "bottom_group": str(bot_name),
                                "bottom_value": bot_val,
                                "top_share_pct": round(share_pct, 2),
                            },
                        )
                    )
                    follow_ups.append(f"Break down `{top_name}` in more detail")
            elif len(df) >= 2:
                counts = df[g_col].dropna().value_counts()
                if not counts.empty:
                    top_cat = counts.index[0]
                    top_cnt = int(counts.iloc[0])
                    pct = (top_cnt / max(1, int(counts.sum()))) * 100.0
                    insights.append(
                        InsightItem(
                            title=f"Dominant `{g_col}` Category",
                            observation=(
                                f"`{top_cat}` is the most frequent `{g_col}` value, appearing {top_cnt} time(s) "
                                f"({pct:.1f}% of {int(counts.sum())} non-null rows across {len(counts)} unique categories)."
                            ),
                            insight_type="distribution",
                            metrics={"top_category": str(top_cat), "count": top_cnt, "unique_count": len(counts)},
                        )
                    )

        # 4. Pairwise numeric relationships (correlation)
        if len(numeric_cols) >= 2 and len(df) >= 3:
            c1, c2 = numeric_cols[0], numeric_cols[1]
            pair_df = df[[c1, c2]].dropna()
            if len(pair_df) >= 3 and pair_df[c1].std() > 0 and pair_df[c2].std() > 0:
                corr = float(pair_df[c1].corr(pair_df[c2]))
                if not math.isnan(corr) and abs(corr) >= 0.6:
                    direction = "positive" if corr > 0 else "negative"
                    insights.append(
                        InsightItem(
                            title=f"Relationship: `{c1}` vs `{c2}`",
                            observation=(
                                f"Observed a {direction} linear correlation (r = {corr:.2f}) between "
                                f"`{c1}` and `{c2}` across {len(pair_df)} row(s)."
                            ),
                            insight_type="relationship",
                            possible_explanation=(
                                "Statistical correlation indicates co-movement in the retrieved data and does not prove causation."
                            ),
                            metrics={"pearson_r": round(corr, 3)},
                        )
                    )

        # 5. Data quality / completeness observations (missing values, duplicates, truncation)
        quality_notes = []
        if total_missing > 0:
            cols_desc = ", ".join(f"`{c}` ({n})" for c, n in list(missing_by_col.items())[:4])
            quality_notes.append(f"Found {total_missing} missing/NULL cell(s) in {cols_desc}.")
        if duplicate_rows > 0:
            quality_notes.append(f"Detected {duplicate_rows} exact duplicate row(s) in the result set.")
        if truncated:
            quality_notes.append(
                f"Results were capped at {row_limit} rows, so totals and extremes reflect only the displayed sample."
            )
        if quality_notes:
            insights.append(
                InsightItem(
                    title="Data Completeness & Sample Notes",
                    observation=" ".join(quality_notes),
                    insight_type="quality",
                    possible_explanation=(
                        "Check NULL handling or increase/filter query scope if complete population totals are required."
                    ),
                    metrics={"missing_cells": total_missing, "duplicate_rows": duplicate_rows, "truncated": truncated},
                )
            )

        narrative = " ".join(item.observation for item in insights[:3]) if insights else (
            f"Returned {len(df)} row(s) across {len(columns)} column(s)."
        )
        follow_ups.append("Explain the key insights from these results")
        deduped_followups = list(dict.fromkeys(follow_ups))[:4]

        return InsightReport(
            insights=insights,
            narrative=narrative,
            data_profile=profile,
            follow_up_prompts=deduped_followups,
        )
