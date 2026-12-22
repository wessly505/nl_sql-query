from dataclasses import dataclass, field
from datetime import datetime, timedelta
import math
import re

import numpy as np
import pandas as pd

from agents.validation_agent import SQLValidationAgent
from database.sql_safety import quote_identifier


_FORECAST_DISCLAIMER = (
    "Forecasts are statistical estimates derived from historical data and are not "
    "guaranteed future outcomes."
)

_WORD_NUMBERS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
    "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17,
    "eighteen": 18, "nineteen": 19, "twenty": 20, "twenty-four": 24, "thirty": 30,
}


@dataclass
class ForecastConfig:
    """Configurable forecasting horizon limits and minimum observation guards."""

    default_horizon: int = 3
    max_horizon: int = 24
    min_observations: int = 4
    confidence_level: float = 0.95


@dataclass
class ForecastPoint:
    """Single future period forecast with 95% prediction interval."""

    period: str
    predicted: float
    lower_95: float
    upper_95: float

    def to_dict(self):
        return {
            "period": self.period,
            "predicted": round(float(self.predicted), 2),
            "lower_95": round(float(self.lower_95), 2),
            "upper_95": round(float(self.upper_95), 2),
        }


@dataclass
class ForecastResult:
    """Structured forecasting output with historical series, predictions, and uncertainty notes."""

    status: str  # ok | insufficient_data | error
    target_table: str = ""
    time_column: str = ""
    metric_column: str = ""
    granularity: str = "month"
    horizon: int = 3
    method: str = ""
    selection_reason: str = ""
    sql_used: str = ""
    historical: list = field(default_factory=list)
    forecasts: list = field(default_factory=list)
    combined_series: list = field(default_factory=list)
    assumptions: list = field(default_factory=list)
    limitations: list = field(default_factory=list)
    narrative: str = ""
    disclaimer: str = _FORECAST_DISCLAIMER
    follow_up_prompts: list = field(default_factory=list)

    def to_dict(self):
        return {
            "status": self.status,
            "target_table": self.target_table,
            "time_column": self.time_column,
            "metric_column": self.metric_column,
            "granularity": self.granularity,
            "horizon": self.horizon,
            "method": self.method,
            "selection_reason": self.selection_reason,
            "sql_used": self.sql_used,
            "historical": list(self.historical),
            "forecasts": [
                f.to_dict() if isinstance(f, ForecastPoint) else dict(f)
                for f in self.forecasts
            ],
            "combined_series": list(self.combined_series),
            "assumptions": list(self.assumptions),
            "limitations": list(self.limitations),
            "narrative": self.narrative,
            "disclaimer": self.disclaimer,
            "follow_up_prompts": list(self.follow_up_prompts),
        }


def parse_forecast_horizon(question, default_horizon=3, max_horizon=24):
    """Parse natural-language forecast horizon and time granularity (e.g. 'next three months')."""
    lowered = (question or "").lower()
    word_alt = "|".join(sorted(_WORD_NUMBERS, key=len, reverse=True))
    m = re.search(
        rf"\b(?:(?:next|for|over)\s+(?:the\s+(?:next\s+)?)?)(\d+|{word_alt})\s+(days?|weeks?|months?|quarters?|years?)\b|"
        rf"\b(\d+|{word_alt})\s+(days?|weeks?|months?|quarters?|years?)\s+(?:ahead|out|into\s+the\s+future|forecast|prediction)\b",
        lowered,
    )
    if m:
        raw_n = m.group(1) or m.group(3)
        unit = m.group(2) or m.group(4)
        n = int(raw_n) if raw_n.isdigit() else _WORD_NUMBERS.get(raw_n, default_horizon)
        gran = unit.rstrip("s")
        return max(1, min(n, max_horizon)), gran

    if re.search(r"\bnext\s+year\b", lowered):
        return 1, "year"
    if re.search(r"\bnext\s+quarter\b", lowered):
        return 1, "quarter"
    if re.search(r"\bnext\s+month\b", lowered):
        return 1, "month"
    if re.search(r"\bnext\s+week\b", lowered):
        return 1, "week"
    return default_horizon, "month"


def _fmt_num(val):
    if val is None or (isinstance(val, float) and (math.isnan(val) or math.isinf(val))):
        return "N/A"
    if float(val).is_integer():
        return f"{int(val):,}"
    return f"{float(val):,.2f}"


def _is_id_like(col_name):
    low = (col_name or "").strip().lower()
    return low == "id" or low.endswith("_id")


def _is_time_like_col(col_name):
    return bool(
        re.search(
            r"(?:date|_at|month|year|quarter|week|period|timestamp|day)$|\b(?:date|month|year|quarter|week|day|period)\b",
            col_name or "",
            re.IGNORECASE,
        )
    )


def _find_time_column(cols, meta_rows=None):
    for row in meta_rows or []:
        if any(dt in str(row.get("data_type", "")).lower() for dt in ("date", "time", "timestamp")):
            return row["name"]
    for col in cols:
        if _is_time_like_col(col):
            return col
    return None


def _find_metric_column(question, cols, meta_rows=None, time_col=None):
    lowered = (question or "").lower()
    dtype_map = {r["name"]: str(r.get("data_type", "")).lower() for r in (meta_rows or [])}
    numeric_candidates = [
        c for c in cols
        if c != time_col
        and not _is_id_like(c)
        and not _is_time_like_col(c)
        and (
            any(nt in dtype_map.get(c, "") for nt in ("int", "real", "float", "double", "decimal", "numeric"))
            or any(k in c.lower() for k in ("sales", "revenue", "amount", "demand", "quantity", "stock", "inventory", "price", "total", "units", "orders", "salary"))
        )
    ]
    if not numeric_candidates:
        return None
    for c in numeric_candidates:
        if re.search(rf"(?<!\w){re.escape(c.lower())}(?!\w)", lowered):
            return c
    priority = ("sales", "revenue", "amount", "demand", "quantity", "stock", "inventory", "total", "units", "price")
    for p in priority:
        for c in numeric_candidates:
            if p in c.lower():
                return c
    return numeric_candidates[0]


def _select_historical_target(question, full_schema, metadata=None, history=None):
    lowered = (question or "").lower()
    metadata = metadata or {}

    explicit_tables = [
        tbl
        for tbl in full_schema
        if re.search(rf"(?<!\w){re.escape(tbl.lower())}(?!\w)", lowered)
    ]
    candidate_tables = explicit_tables if explicit_tables else list(full_schema.keys())

    scored = []
    for tbl in candidate_tables:
        cols = full_schema[tbl]
        tl = tbl.lower()
        time_col = _find_time_column(cols, metadata.get(tbl))
        metric_col = _find_metric_column(question, cols, metadata.get(tbl), time_col=time_col)
        if not time_col or not metric_col:
            continue
        score = 0
        if re.search(rf"(?<!\w)(?:{re.escape(tl)}|{re.escape(tl.rstrip('s'))})(?!\w)", lowered):
            score += 5
        if re.search(rf"(?<!\w){re.escape(metric_col.lower())}(?!\w)", lowered):
            score += 4
        if any(k in tl for k in ("sales", "orders", "revenue", "demand", "inventory")):
            score += 2
        if history and history[-1].get("sql") and re.search(rf"(?<!\w)`?{re.escape(tl)}`?(?!\w)", history[-1]["sql"].lower()):
            score += 2
        scored.append((score, tbl, time_col, metric_col))

    if not scored:
        return None, None, None
    scored.sort(key=lambda item: -item[0])
    _, best_tbl, best_time, best_metric = scored[0]
    return best_tbl, best_time, best_metric


def _advance_period_labels(last_label, horizon, granularity):
    """Generate sequential future period labels from the last observed period."""
    text = str(last_label).strip()
    # YYYY-MM
    m_ym = re.fullmatch(r"(\d{4})-(\d{2})", text)
    if m_ym and granularity in {"month", "quarter"}:
        year, month = int(m_ym.group(1)), int(m_ym.group(2))
        step = 3 if granularity == "quarter" else 1
        out = []
        for i in range(1, horizon + 1):
            total_m = (year * 12 + (month - 1)) + i * step
            out.append(f"{total_m // 12:04d}-{(total_m % 12) + 1:02d}")
        return out

    # YYYY-Q#
    m_q = re.fullmatch(r"(\d{4})-Q([1-4])", text, re.IGNORECASE)
    if m_q and granularity == "quarter":
        year, quarter = int(m_q.group(1)), int(m_q.group(2))
        out = []
        for i in range(1, horizon + 1):
            total_q = (year * 4 + (quarter - 1)) + i
            out.append(f"{total_q // 4:04d}-Q{(total_q % 4) + 1}")
        return out

    # YYYY-Www
    m_w = re.fullmatch(r"(\d{4})-W(\d{2})", text, re.IGNORECASE)
    if m_w and granularity == "week":
        year, week = int(m_w.group(1)), int(m_w.group(2))
        try:
            dt = datetime.strptime(f"{year:04d}-W{week:02d}-1", "%G-W%V-%u")
            return [(dt + timedelta(weeks=i)).strftime("%G-W%V") for i in range(1, horizon + 1)]
        except ValueError:
            pass

    # YYYY
    m_y = re.fullmatch(r"(\d{4})", text)
    if m_y and granularity == "year":
        year = int(m_y.group(1))
        return [f"{year + i:04d}" for i in range(1, horizon + 1)]

    # YYYY-MM-DD
    try:
        dt = datetime.fromisoformat(text[:10])
        out = []
        for i in range(1, horizon + 1):
            if granularity == "day":
                out.append((dt + timedelta(days=i)).strftime("%Y-%m-%d"))
            elif granularity == "week":
                out.append((dt + timedelta(weeks=i)).strftime("%Y-%m-%d"))
            elif granularity == "year":
                out.append(f"{dt.year + i:04d}-{dt.month:02d}-{dt.day:02d}")
            else:
                total_m = (dt.year * 12 + (dt.month - 1)) + i
                out.append(f"{total_m // 12:04d}-{(total_m % 12) + 1:02d}")
        return out
    except Exception:
        pass

    return [f"+{i} {granularity}" for i in range(1, horizon + 1)]


def _fit_moving_average(values, horizon):
    n = len(values)
    w = min(3, n)
    preds_in = np.array([np.mean(values[max(0, i - w):i]) for i in range(1, n)], dtype=float)
    residuals = values[1:] - preds_in
    rmse = float(np.sqrt(np.mean(residuals ** 2))) if len(residuals) > 0 else float(np.std(values))
    level = float(np.mean(values[-w:]))
    forecasts = []
    for h in range(1, horizon + 1):
        margin = 1.96 * rmse * math.sqrt(1.0 + (h / max(1, w)))
        forecasts.append((level, level - margin, level + margin))
    return forecasts, f"Trailing {w}-period Moving Average (RMSE={rmse:.2f})"


def _fit_holt_exponential_smoothing(values, horizon):
    n = len(values)
    best_mse = float("inf")
    best_params = (0.4, 0.2)
    best_level = float(values[0])
    best_trend = float(values[1] - values[0]) if n > 1 else 0.0

    for alpha in (0.2, 0.4, 0.6, 0.8):
        for beta in (0.1, 0.2, 0.4):
            level = float(values[0])
            trend = float(values[1] - values[0]) if n > 1 else 0.0
            sq_err = 0.0
            for t in range(1, n):
                pred = level + trend
                err = float(values[t]) - pred
                sq_err += err * err
                next_level = alpha * float(values[t]) + (1.0 - alpha) * (level + trend)
                next_trend = beta * (next_level - level) + (1.0 - beta) * trend
                level, trend = next_level, next_trend
            mse = sq_err / max(1, n - 1)
            if mse < best_mse:
                best_mse = mse
                best_params = (alpha, beta)
                best_level, best_trend = level, trend

    rmse = math.sqrt(best_mse) if best_mse < float("inf") else float(np.std(values))
    forecasts = []
    for h in range(1, horizon + 1):
        point = best_level + h * best_trend
        margin = 1.96 * rmse * math.sqrt(h)
        forecasts.append((point, point - margin, point + margin))
    a, b = best_params
    return forecasts, f"Holt's Linear Exponential Smoothing (alpha={a}, beta={b}, RMSE={rmse:.2f})"


def _fit_arima_ar1(values, horizon):
    """Differenced AR(1) / ARIMA(1,1,0)-style estimator via least squares."""
    diffs = np.diff(values)
    if len(diffs) < 3:
        return _fit_holt_exponential_smoothing(values, horizon)
    y = diffs[1:]
    x = np.column_stack([np.ones(len(diffs) - 1), diffs[:-1]])
    coef, _, _, _ = np.linalg.lstsq(x, y, rcond=None)
    c, phi = float(coef[0]), float(np.clip(coef[1], -0.9, 0.9))
    residuals = y - (c + phi * diffs[:-1])
    rmse = float(np.sqrt(np.mean(residuals ** 2))) if len(residuals) > 0 else float(np.std(diffs))

    last_val = float(values[-1])
    last_diff = float(diffs[-1])
    forecasts = []
    cum_var = 0.0
    for h in range(1, horizon + 1):
        next_diff = c + phi * last_diff
        next_val = last_val + next_diff
        cum_var += (rmse ** 2) * (1.0 + (phi ** 2) * 0.25 * (h - 1))
        margin = 1.96 * math.sqrt(max(cum_var, 1e-9))
        forecasts.append((next_val, next_val - margin, next_val + margin))
        last_val, last_diff = next_val, next_diff

    return forecasts, f"Differenced AR(1) / ARIMA(1,1,0) (phi={phi:.2f}, RMSE={rmse:.2f})"


def _select_and_run_forecast(values, horizon):
    """Choose moving average, exponential smoothing, or differenced AR(1) from series characteristics."""
    n = len(values)
    mean_v = float(np.mean(values))
    std_v = float(np.std(values))
    cv = (std_v / abs(mean_v)) if mean_v != 0 else 0.0

    # Linear trend correlation
    x = np.arange(n, dtype=float)
    if std_v > 0:
        trend_r = float(abs(np.corrcoef(x, values)[0, 1]))
    else:
        trend_r = 0.0

    # Lag-1 autocorrelation on differences
    diffs = np.diff(values)
    lag1_ac = 0.0
    if len(diffs) >= 4 and float(np.std(diffs[:-1])) > 0 and float(np.std(diffs[1:])) > 0:
        lag1_ac = float(np.corrcoef(diffs[:-1], diffs[1:])[0, 1])

    if n >= 12 and abs(lag1_ac) >= 0.35 and trend_r < 0.7:
        preds, detail = _fit_arima_ar1(values, horizon)
        return "arima_ar1", preds, (
            f"Selected {detail} because n={n} observations showed differenced lag-1 autocorrelation ({lag1_ac:.2f})."
        )
    if n >= 6 or trend_r >= 0.45:
        preds, detail = _fit_holt_exponential_smoothing(values, horizon)
        return "exponential_smoothing", preds, (
            f"Selected {detail} based on n={n} observations with trend correlation r={trend_r:.2f}."
        )
    preds, detail = _fit_moving_average(values, horizon)
    return "moving_average", preds, (
        f"Selected {detail} due to compact series length (n={n}, CV={cv:.2f})."
    )


class PredictiveAnalyticsAgent:
    """Retrieves historical DB series, selects a suitable model, and forecasts future values with uncertainty bounds."""

    name = "PredictiveAnalyticsAgent"

    def __init__(self, validation_agent=None):
        self.validation_agent = validation_agent or SQLValidationAgent()

    def run(self, question, schema_ctx, adapter=None, history=None, dialect="MySQL", config=None, auth_ctx=None, rbac_manager=None):
        cfg = config or ForecastConfig()
        horizon, granularity = parse_forecast_horizon(
            question, default_horizon=cfg.default_horizon, max_horizon=cfg.max_horizon
        )

        if adapter is None:
            return ForecastResult(
                status="insufficient_data",
                horizon=horizon,
                granularity=granularity,
                narrative="An active database connection is required to retrieve historical data for forecasting.",
                limitations=["No database adapter was available to query historical records."],
            )

        full_schema = dict(getattr(schema_ctx, "full_schema", None) or {})
        if not full_schema:
            full_schema = adapter.get_schema()
        if auth_ctx is not None:
            full_schema = auth_ctx.filter_schema(full_schema)

        try:
            metadata = adapter.get_table_metadata()
        except Exception:
            metadata = {}

        table, time_col, metric_col = _select_historical_target(
            question, full_schema, metadata=metadata, history=history
        )
        if not table or not time_col or not metric_col:
            return ForecastResult(
                status="insufficient_data",
                horizon=horizon,
                granularity=granularity,
                narrative=(
                    "Cannot generate a forecast because no table with both a time-based column and "
                    "a numerical target column matched your request."
                ),
                limitations=[
                    "Forecasting requires at least one historical date/period column and one numeric metric column."
                ],
            )

        # Build time-grouped historical SELECT SQL & validate before reading
        tbl_sql = quote_identifier(table)
        time_sql = quote_identifier(time_col)
        metric_sql = quote_identifier(metric_col)
        is_date_col = any(
            r["name"] == time_col and any(dt in str(r.get("data_type", "")).lower() for dt in ("date", "time", "timestamp"))
            for r in metadata.get(table, [])
        ) or ("date" in time_col.lower() or time_col.lower().endswith("_at"))

        is_sqlite = str(dialect).lower() == "sqlite"
        if is_date_col and granularity in {"day", "week", "month", "quarter", "year"}:
            if granularity == "day":
                period_expr = f"strftime('%Y-%m-%d', {time_sql})" if is_sqlite else f"DATE_FORMAT({time_sql}, '%Y-%m-%d')"
            elif granularity == "week":
                period_expr = f"strftime('%Y-W%W', {time_sql})" if is_sqlite else f"DATE_FORMAT({time_sql}, '%x-W%v')"
            elif granularity == "quarter":
                period_expr = (
                    f"(strftime('%Y', {time_sql}) || '-Q' || ((CAST(strftime('%m', {time_sql}) AS INTEGER) - 1) / 3 + 1))"
                    if is_sqlite
                    else f"CONCAT(YEAR({time_sql}), '-Q', QUARTER({time_sql}))"
                )
            elif granularity == "year":
                period_expr = f"strftime('%Y', {time_sql})" if is_sqlite else f"DATE_FORMAT({time_sql}, '%Y')"
            else:
                period_expr = f"strftime('%Y-%m', {time_sql})" if is_sqlite else f"DATE_FORMAT({time_sql}, '%Y-%m')"
            hist_sql = (
                f"SELECT {period_expr} AS period, SUM({metric_sql}) AS metric_value "
                f"FROM {tbl_sql} WHERE {time_sql} IS NOT NULL "
                f"GROUP BY period ORDER BY period ASC"
            )
        else:
            hist_sql = (
                f"SELECT {time_sql} AS period, SUM({metric_sql}) AS metric_value "
                f"FROM {tbl_sql} WHERE {time_sql} IS NOT NULL "
                f"GROUP BY {time_sql} ORDER BY {time_sql} ASC"
            )

        val = self.validation_agent.run(
            hist_sql,
            full_schema,
            adapter=adapter,
            auth_ctx=auth_ctx,
            rbac_manager=rbac_manager,
        )
        if not val.is_valid or val.statement_type != "read":
            return ForecastResult(
                status="error",
                target_table=table,
                time_column=time_col,
                metric_column=metric_col,
                horizon=horizon,
                granularity=granularity,
                narrative=f"Unable to validate historical retrieval query: {val.error_message}",
            )

        _, rows, _ = adapter.execute_query_limited(val.sql, max_rows=500)
        df = pd.DataFrame(rows, columns=["period", "metric_value"])
        df["metric_value"] = pd.to_numeric(df["metric_value"], errors="coerce")
        df = df.dropna(subset=["period", "metric_value"]).reset_index(drop=True)

        if len(df) < cfg.min_observations:
            return ForecastResult(
                status="insufficient_data",
                target_table=table,
                time_column=time_col,
                metric_column=metric_col,
                horizon=horizon,
                granularity=granularity,
                sql_used=val.sql,
                historical=[
                    {"period": str(r["period"]), "actual": float(r["metric_value"])}
                    for _, r in df.iterrows()
                ],
                narrative=(
                    f"Found only {len(df)} historical period(s) in `{table}.{metric_col}`, which is insufficient "
                    f"for reliable forecasting (minimum {cfg.min_observations} observations required)."
                ),
                limitations=[
                    f"Only {len(df)} non-null historical periods were available.",
                    "Short series cannot reliably separate trend from noise.",
                ],
            )

        values = df["metric_value"].to_numpy(dtype=float)
        periods = [str(p) for p in df["period"].tolist()]
        method_name, raw_preds, selection_reason = _select_and_run_forecast(values, horizon)
        future_labels = _advance_period_labels(periods[-1], horizon, granularity)

        historical = [
            {"period": p, "actual": round(float(v), 2)}
            for p, v in zip(periods, values)
        ]
        forecasts = [
            ForecastPoint(
                period=lbl,
                predicted=max(0.0, pt) if float(np.min(values)) >= 0 else pt,
                lower_95=max(0.0, lo) if float(np.min(values)) >= 0 else lo,
                upper_95=hi,
            )
            for lbl, (pt, lo, hi) in zip(future_labels, raw_preds)
        ]

        combined_series = [
            {"period": h["period"], "actual": h["actual"], "predicted": None, "lower_95": None, "upper_95": None}
            for h in historical
        ] + [
            {
                "period": fp.period,
                "actual": None,
                "predicted": round(fp.predicted, 2),
                "lower_95": round(fp.lower_95, 2),
                "upper_95": round(fp.upper_95, 2),
            }
            for fp in forecasts
        ]

        assumptions = [
            f"Assumes historical patterns in `{table}.{metric_col}` continue over the next {horizon} {granularity}(s).",
            "Assumes no unrecorded structural breaks, price shocks, or external market disruptions.",
        ]
        limitations = [
            f"Based on {len(values)} historical observation(s); shorter histories carry wider uncertainty.",
            "95% prediction intervals widen further into the future to reflect compounding forecast error.",
        ]
        if horizon > len(values):
            limitations.append(
                f"Forecast horizon ({horizon} {granularity}s) exceeds observed history ({len(values)} periods); "
                "long-range extrapolation is increasingly uncertain."
            )
        if float(np.std(values)) == 0.0:
            limitations.append(
                "Historical observations have zero variance, so prediction intervals collapse to the historical level."
            )
        limitations.append(_FORECAST_DISCLAIMER)

        pred_summary = ", ".join(
            f"{fp.period}: {_fmt_num(fp.predicted)} (95% CI: {_fmt_num(fp.lower_95)}–{_fmt_num(fp.upper_95)})"
            for fp in forecasts
        )
        narrative = (
            f"Forecasted {horizon} {granularity}(s) of `{metric_col}` from `{table}` using `{method_name}` "
            f"based on {len(values)} historical observations (latest `{periods[-1]}` = {_fmt_num(values[-1])}). "
            f"Projected values: {pred_summary}. {selection_reason} {_FORECAST_DISCLAIMER}"
        )
        follow_ups = [
            "Explain the forecast assumptions and uncertainty",
            f"Predict the next {min(horizon * 2, 12)} {granularity}s of {metric_col}",
        ]

        return ForecastResult(
            status="ok",
            target_table=table,
            time_column=time_col,
            metric_column=metric_col,
            granularity=granularity,
            horizon=horizon,
            method=method_name,
            selection_reason=selection_reason,
            sql_used=val.sql,
            historical=historical,
            forecasts=forecasts,
            combined_series=combined_series,
            assumptions=assumptions,
            limitations=limitations,
            narrative=narrative,
            follow_up_prompts=follow_ups,
        )
