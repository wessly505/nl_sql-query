from dataclasses import dataclass, field
import math
import re

import pandas as pd


_ANOMALY_DISCLAIMER = (
    "Statistical anomaly only — not a confirmed data error or fraudulent activity "
    "without domain verification."
)


@dataclass
class AnomalyConfig:
    """Configurable thresholds and method selection for anomaly detection."""

    method: str = "auto"  # auto | iqr | zscore | modified_zscore
    iqr_multiplier: float = 1.5
    z_threshold: float = 2.5
    modified_z_threshold: float = 3.5
    time_change_pct_threshold: float = 100.0
    min_rows: int = 4
    max_anomalies: int = 15

    def to_dict(self):
        return {
            "method": self.method,
            "iqr_multiplier": self.iqr_multiplier,
            "z_threshold": self.z_threshold,
            "modified_z_threshold": self.modified_z_threshold,
            "time_change_pct_threshold": self.time_change_pct_threshold,
            "min_rows": self.min_rows,
            "max_anomalies": self.max_anomalies,
        }


@dataclass
class AnomalyRecord:
    """Single flagged statistical outlier or unexpected time-series shift."""

    row_index: int
    column: str
    value: float
    direction: str  # high | low | spike | drop
    method: str
    score: float
    expected_range: str
    reason: str
    entity_label: str = ""
    disclaimer: str = _ANOMALY_DISCLAIMER
    metrics: dict = field(default_factory=dict)

    def to_dict(self):
        return {
            "row_index": self.row_index,
            "column": self.column,
            "value": self.value,
            "direction": self.direction,
            "method": self.method,
            "score": round(float(self.score), 3),
            "expected_range": self.expected_range,
            "reason": self.reason,
            "entity_label": self.entity_label,
            "disclaimer": self.disclaimer,
            "metrics": dict(self.metrics),
        }


@dataclass
class AnomalyReport:
    """Full anomaly detection outcome for an executed result set."""

    status: str  # anomalies_detected | no_anomalies_detected | insufficient_data
    method_used: str
    anomalies: list = field(default_factory=list)
    summary: str = ""
    disclaimer: str = _ANOMALY_DISCLAIMER
    follow_up_prompts: list = field(default_factory=list)
    config: dict = field(default_factory=dict)

    def to_dict(self):
        return {
            "status": self.status,
            "method_used": self.method_used,
            "anomalies": [
                a.to_dict() if isinstance(a, AnomalyRecord) else dict(a)
                for a in self.anomalies
            ],
            "summary": self.summary,
            "disclaimer": self.disclaimer,
            "follow_up_prompts": list(self.follow_up_prompts),
            "config": dict(self.config),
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
    if re.search(r"(?:date|_at|month|year|quarter|week|period|time|timestamp|day)$|\b(?:date|day|month|year)\b", low):
        return True
    non_null = series.dropna()
    if non_null.empty:
        return False
    sample = non_null.astype(str).head(12)
    date_matches = sum(
        1 for s in sample if re.match(r"^\d{4}[-/]\d{1,2}(?:[-/]\d{1,2})?$", s.strip())
    )
    return date_matches >= max(2, len(sample) // 2)


def _select_detection_method(series, config):
    requested = (config.method or "auto").lower().strip()
    if requested in {"iqr", "zscore", "modified_zscore"}:
        return requested

    n = len(series)
    if n < 30:
        return "iqr"
    try:
        skew_val = abs(float(series.skew()))
    except Exception:
        skew_val = 0.0
    return "iqr" if skew_val > 1.0 else "zscore"


class AnomalyDetectionAgent:
    """Detects statistical outliers and unexpected time-series shifts on read-only query results."""

    name = "AnomalyDetectionAgent"

    def analyze(self, question, sql, execution_result, config=None):
        cfg = config or AnomalyConfig()
        columns = list(getattr(execution_result, "columns", None) or [])
        rows = list(getattr(execution_result, "rows", None) or [])

        if not columns or len(rows) < cfg.min_rows:
            return AnomalyReport(
                status="insufficient_data",
                method_used="none",
                anomalies=[],
                summary=(
                    f"Insufficient data for anomaly detection ({len(rows)} row(s); "
                    f"at least {cfg.min_rows} non-empty rows are required)."
                ),
                config=cfg.to_dict(),
            )

        df = pd.DataFrame(rows, columns=columns)

        time_cols = []
        numeric_cols = []
        label_cols = []
        for col in columns:
            if _looks_like_time_column(col, df[col]):
                time_cols.append(col)
                continue
            if pd.api.types.is_numeric_dtype(df[col]):
                if not _is_id_like(col):
                    numeric_cols.append(col)
                continue
            coerced = pd.to_numeric(df[col], errors="coerce")
            non_null_count = int(df[col].notna().sum())
            if non_null_count > 0 and int(coerced.notna().sum()) == non_null_count:
                df[col] = coerced
                if not _is_id_like(col):
                    numeric_cols.append(col)
            elif not _is_id_like(col):
                label_cols.append(col)

        if not numeric_cols:
            return AnomalyReport(
                status="insufficient_data",
                method_used="none",
                anomalies=[],
                summary="No non-identifier numeric columns were found to check for statistical anomalies.",
                config=cfg.to_dict(),
            )

        entity_col = time_cols[0] if time_cols else (label_cols[0] if label_cols else None)
        anomalies = []
        methods_used = []
        seen_keys = set()

        # 1. Univariate numerical outlier detection per numeric column
        for col in numeric_cols[:4]:
            valid = df[col].dropna()
            if len(valid) < cfg.min_rows:
                continue

            chosen = _select_detection_method(valid, cfg)
            methods_used.append(chosen)

            q1 = float(valid.quantile(0.25))
            q3 = float(valid.quantile(0.75))
            iqr = q3 - q1
            mean_val = float(valid.mean())
            std_val = float(valid.std(ddof=1)) if len(valid) > 1 else 0.0
            med_val = float(valid.median())
            mad_val = float((valid - med_val).abs().median())

            # Fallback to modified Z-score when IQR == 0 and MAD > 0 in auto mode
            active_method = chosen
            if active_method == "iqr" and iqr == 0:
                if mad_val > 0:
                    active_method = "modified_zscore"
                elif std_val > 0:
                    active_method = "zscore"
                else:
                    continue

            if active_method == "iqr":
                low_fence = q1 - cfg.iqr_multiplier * iqr
                high_fence = q3 + cfg.iqr_multiplier * iqr
                expected_str = f"[{_fmt_num(low_fence)}, {_fmt_num(high_fence)}] (IQR)"
                for idx, val in valid.items():
                    fval = float(val)
                    if fval > high_fence or fval < low_fence:
                        direction = "high" if fval > high_fence else "low"
                        score = abs(fval - med_val) / iqr if iqr > 0 else 0.0
                        ent = str(df.loc[idx, entity_col]) if entity_col else f"row {idx + 1}"
                        key = (int(idx), col, direction)
                        if key in seen_keys:
                            continue
                        seen_keys.add(key)
                        anomalies.append(
                            AnomalyRecord(
                                row_index=int(idx),
                                column=col,
                                value=fval,
                                direction=direction,
                                method="iqr",
                                score=score,
                                expected_range=expected_str,
                                entity_label=ent,
                                reason=(
                                    f"`{col}` = {_fmt_num(fval)} for `{ent}` is unusually {direction} "
                                    f"compared to the IQR expected range {expected_str} "
                                    f"(median {_fmt_num(med_val)}, Q1={_fmt_num(q1)}, Q3={_fmt_num(q3)})."
                                ),
                                metrics={
                                    "q1": q1,
                                    "q3": q3,
                                    "iqr": iqr,
                                    "median": med_val,
                                    "lower_fence": low_fence,
                                    "upper_fence": high_fence,
                                },
                            )
                        )
            elif active_method == "modified_zscore":
                if mad_val == 0:
                    continue
                low_bound = med_val - (cfg.modified_z_threshold * mad_val / 0.6745)
                high_bound = med_val + (cfg.modified_z_threshold * mad_val / 0.6745)
                expected_str = f"[{_fmt_num(low_bound)}, {_fmt_num(high_bound)}] (Modified Z)"
                for idx, val in valid.items():
                    fval = float(val)
                    mod_z = 0.6745 * (fval - med_val) / mad_val
                    if abs(mod_z) > cfg.modified_z_threshold:
                        direction = "high" if mod_z > 0 else "low"
                        ent = str(df.loc[idx, entity_col]) if entity_col else f"row {idx + 1}"
                        key = (int(idx), col, direction)
                        if key in seen_keys:
                            continue
                        seen_keys.add(key)
                        anomalies.append(
                            AnomalyRecord(
                                row_index=int(idx),
                                column=col,
                                value=fval,
                                direction=direction,
                                method="modified_zscore",
                                score=abs(mod_z),
                                expected_range=expected_str,
                                entity_label=ent,
                                reason=(
                                    f"`{col}` = {_fmt_num(fval)} for `{ent}` has modified Z-score "
                                    f"{abs(mod_z):.2f} (threshold {cfg.modified_z_threshold:.1f}, median {_fmt_num(med_val)})."
                                ),
                                metrics={"median": med_val, "mad": mad_val, "modified_z": mod_z},
                            )
                        )
            else:  # zscore
                if std_val == 0:
                    continue
                low_bound = mean_val - cfg.z_threshold * std_val
                high_bound = mean_val + cfg.z_threshold * std_val
                expected_str = f"[{_fmt_num(low_bound)}, {_fmt_num(high_bound)}] (Z-score)"
                for idx, val in valid.items():
                    fval = float(val)
                    z = (fval - mean_val) / std_val
                    if abs(z) > cfg.z_threshold:
                        direction = "high" if z > 0 else "low"
                        ent = str(df.loc[idx, entity_col]) if entity_col else f"row {idx + 1}"
                        key = (int(idx), col, direction)
                        if key in seen_keys:
                            continue
                        seen_keys.add(key)
                        anomalies.append(
                            AnomalyRecord(
                                row_index=int(idx),
                                column=col,
                                value=fval,
                                direction=direction,
                                method="zscore",
                                score=abs(z),
                                expected_range=expected_str,
                                entity_label=ent,
                                reason=(
                                    f"`{col}` = {_fmt_num(fval)} for `{ent}` has Z-score {z:+.2f} "
                                    f"(mean {_fmt_num(mean_val)}, std {_fmt_num(std_val)})."
                                ),
                                metrics={"mean": mean_val, "std": std_val, "z_score": z},
                            )
                        )

        # 2. Time-series period-over-period unexpected change detection
        if time_cols and numeric_cols:
            t_col = time_cols[0]
            m_col = numeric_cols[0]
            ts_df = df[[t_col, m_col]].dropna().copy()
            if len(ts_df) >= cfg.min_rows:
                parsed = pd.to_datetime(ts_df[t_col], errors="coerce", format="mixed")
                if parsed.notna().sum() >= max(2, int(len(ts_df) * 0.7)):
                    ts_df = ts_df.assign(_dt=parsed).sort_values("_dt").drop(columns=["_dt"])
                ts_df = ts_df.reset_index()  # preserves original `index`
                diffs = ts_df[m_col].diff()
                valid_diffs = diffs.dropna()
                if len(valid_diffs) >= 3:
                    d_q1 = float(valid_diffs.quantile(0.25))
                    d_q3 = float(valid_diffs.quantile(0.75))
                    d_iqr = d_q3 - d_q1
                    d_med = float(valid_diffs.median())
                    for pos in valid_diffs.index:
                        delta = float(diffs.loc[pos])
                        prev_val = float(ts_df.loc[pos - 1, m_col])
                        curr_val = float(ts_df.loc[pos, m_col])
                        orig_idx = int(ts_df.loc[pos, "index"])
                        period_label = str(ts_df.loc[pos, t_col])
                        pct_change = ((curr_val - prev_val) / abs(prev_val) * 100.0) if prev_val != 0 else None

                        is_delta_outlier = d_iqr > 0 and (
                            delta > d_q3 + cfg.iqr_multiplier * d_iqr
                            or delta < d_q1 - cfg.iqr_multiplier * d_iqr
                        )
                        is_pct_jump = pct_change is not None and abs(pct_change) >= cfg.time_change_pct_threshold
                        if is_delta_outlier and (pct_change is None or is_pct_jump):
                            direction = "spike" if delta > 0 else "drop"
                            key = (orig_idx, m_col, direction)
                            if not any(a.row_index == orig_idx and a.column == m_col for a in anomalies):
                                pct_note = f" ({pct_change:+.1f}%)" if pct_change is not None else ""
                                anomalies.append(
                                    AnomalyRecord(
                                        row_index=orig_idx,
                                        column=m_col,
                                        value=curr_val,
                                        direction=direction,
                                        method="time_series_delta",
                                        score=abs(delta) / d_iqr if d_iqr > 0 else 1.0,
                                        expected_range=f"median change {_fmt_num(d_med)} (IQR {_fmt_num(d_iqr)})",
                                        entity_label=period_label,
                                        reason=(
                                            f"Unexpected {direction} in `{m_col}` at `{period_label}`: "
                                            f"changed from {_fmt_num(prev_val)} to {_fmt_num(curr_val)} "
                                            f"(delta {_fmt_num(delta)}{pct_note})."
                                        ),
                                        metrics={
                                            "previous_value": prev_val,
                                            "current_value": curr_val,
                                            "delta": delta,
                                            "pct_change": round(pct_change, 2) if pct_change is not None else None,
                                        },
                                    )
                                )
                            methods_used.append("time_series_delta")

        anomalies = sorted(anomalies, key=lambda a: -a.score)[: cfg.max_anomalies]
        method_label = ", ".join(dict.fromkeys(methods_used)) if methods_used else cfg.method

        if not anomalies:
            return AnomalyReport(
                status="no_anomalies_detected",
                method_used=method_label,
                anomalies=[],
                summary=(
                    f"Checked {len(df)} row(s) using {method_label}; "
                    "no statistical anomalies exceeded the configured thresholds."
                ),
                config=cfg.to_dict(),
            )

        top = anomalies[0]
        follow_ups = [
            f"Explain why `{top.column}` = {_fmt_num(top.value)} for `{top.entity_label}` was flagged as an anomaly",
            f"Show records where {top.column} is above average",
        ]
        summary = (
            f"Flagged {len(anomalies)} potential statistical anomaly/anomalies using {method_label}. "
            f"Top outlier: {top.reason} {_ANOMALY_DISCLAIMER}"
        )
        return AnomalyReport(
            status="anomalies_detected",
            method_used=method_label,
            anomalies=anomalies,
            summary=summary,
            follow_up_prompts=follow_ups,
            config=cfg.to_dict(),
        )
