from dataclasses import dataclass, field
from datetime import datetime, timezone
import io
import os
import re
import tempfile
import zipfile
from xml.sax.saxutils import escape as _xml_escape

import matplotlib
matplotlib.use("Agg")
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.pyplot as plt
import pandas as pd

from agents.execution_agent import SQLExecutionAgent
from agents.explanation_agent import SQLExplanationAgent
from agents.validation_agent import SQLValidationAgent
from agents.visualization_agent import DataVisualizationAgent, prepare_dataframe
from database.sql_safety import quote_identifier


@dataclass
class ReportConfig:
    """Configuration for report row bounds, pagination, and output formats."""

    max_rows: int = 500
    pdf_max_table_rows: int = 40
    preview_rows: int = 20


@dataclass
class ReportResult:
    """Structured report payload with preview metadata and binary PDF/Excel outputs."""

    status: str  # ok | no_data | error
    title: str = ""
    generated_at: str = ""
    database_context: str = ""
    original_question: str = ""
    sql_used: str = ""
    filters_applied: list = field(default_factory=list)
    summary: str = ""
    insights: list = field(default_factory=list)
    anomalies: list = field(default_factory=list)
    columns: list = field(default_factory=list)
    preview_rows: list = field(default_factory=list)
    total_rows: int = 0
    truncated: bool = False
    visualization: dict | None = None
    chart_png_bytes: bytes | None = None
    pdf_bytes: bytes | None = None
    xlsx_bytes: bytes | None = None
    preferred_format: str = "pdf"
    error_message: str = ""

    def to_dict(self):
        return {
            "status": self.status,
            "title": self.title,
            "generated_at": self.generated_at,
            "database_context": self.database_context,
            "original_question": self.original_question,
            "sql_used": self.sql_used,
            "filters_applied": list(self.filters_applied),
            "summary": self.summary,
            "insights": list(self.insights),
            "anomalies": list(self.anomalies),
            "columns": list(self.columns),
            "preview_rows": list(self.preview_rows),
            "total_rows": self.total_rows,
            "truncated": self.truncated,
            "visualization": self.visualization,
            "has_pdf": bool(self.pdf_bytes),
            "has_xlsx": bool(self.xlsx_bytes),
            "preferred_format": self.preferred_format,
            "error_message": self.error_message,
        }


_TIME_COL_RE = re.compile(
    r"(?:date|_at|month|year|quarter|week|period|timestamp|day)$|\b(?:date|month|year|quarter|week|day|period)\b",
    re.IGNORECASE,
)

_METRIC_PRIORITY = (
    "sales",
    "revenue",
    "amount",
    "total",
    "price",
    "profit",
    "quantity",
    "units",
    "demand",
    "salary",
    "stock",
    "inventory",
)


def _is_id_col(col_name):
    low = (col_name or "").strip().lower()
    return low == "id" or low.endswith("_id")


def _parse_report_spec(question):
    lowered = (question or "").lower()
    preferred_format = "xlsx" if re.search(r"\b(?:excel|xlsx|spreadsheet)\b", lowered) else "pdf"

    granularity = None
    if re.search(r"\b(?:monthly|by\s+month|per\s+month)\b", lowered):
        granularity = "month"
    elif re.search(r"\b(?:quarterly|by\s+quarter|per\s+quarter)\b", lowered):
        granularity = "quarter"
    elif re.search(r"\b(?:weekly|by\s+week|per\s+week)\b", lowered):
        granularity = "week"
    elif re.search(r"\b(?:yearly|annual|annually|by\s+year)\b", lowered):
        granularity = "year"
    elif re.search(r"\b(?:daily|by\s+day|per\s+day)\b", lowered):
        granularity = "day"

    year_match = re.search(r"\b(20\d{2}|19\d{2})\b", lowered)
    year_filter = year_match.group(1) if year_match else None

    ym_match = re.search(r"\b(20\d{2}-\d{2})\b", lowered)
    ym_filter = ym_match.group(1) if ym_match else None

    return {
        "preferred_format": preferred_format,
        "granularity": granularity,
        "year_filter": year_filter,
        "ym_filter": ym_filter,
    }


def _select_report_target(question, full_schema):
    lowered = (question or "").lower()
    if not full_schema:
        return None, None, None, None

    best = None
    for tbl, cols in full_schema.items():
        tl = tbl.lower()
        score = 0
        if re.search(rf"(?<!\w)(?:{re.escape(tl)}|{re.escape(tl.rstrip('s'))})(?!\w)", lowered):
            score += 6
        time_col = next((c for c in cols if _TIME_COL_RE.search(c)), None)
        metric_col = None
        for c in cols:
            if (
                not _is_id_col(c)
                and not _TIME_COL_RE.search(c)
                and any(p in c.lower() for p in _METRIC_PRIORITY)
                and re.search(rf"(?<!\w){re.escape(c.lower())}(?!\w)", lowered)
            ):
                metric_col = c
                score += 4
                break
        if not metric_col:
            for p in _METRIC_PRIORITY:
                for c in cols:
                    if p in c.lower() and not _is_id_col(c) and not _TIME_COL_RE.search(c):
                        metric_col = c
                        break
                if metric_col:
                    break
        if any(k in tl for k in ("sales", "order", "revenue", "demand", "inventory", "product")):
            score += 2
        if time_col:
            score += 1
        cat_col = next(
            (
                c for c in cols
                if not _is_id_col(c)
                and c != time_col
                and c != metric_col
                and not any(p in c.lower() for p in _METRIC_PRIORITY)
            ),
            None,
        )
        # Check if user explicitly asked to group by a categorical column
        for c in cols:
            if not _is_id_col(c) and c != time_col and c != metric_col:
                if re.search(rf"\bby\s+{re.escape(c.lower())}\b", lowered):
                    cat_col = c
                    score += 3
                    break

        if best is None or score > best[0]:
            best = (score, tbl, time_col, metric_col, cat_col)

    if best is None:
        return None, None, None, None
    _, tbl, time_col, metric_col, cat_col = best
    return tbl, time_col, metric_col, cat_col


def _render_chart_png(df, viz_plan):
    """Render a matplotlib PNG image matching the VisualizationPlan for PDF embedding and preview."""
    if df is None or df.empty or not viz_plan or not viz_plan.get("suitable"):
        return None

    chart_type = viz_plan.get("chart_type")
    x_col = viz_plan.get("x_col")
    y_col = viz_plan.get("y_col")
    color_col = viz_plan.get("color_col")
    title = viz_plan.get("title") or "Query Results Chart"

    fig, ax = plt.subplots(figsize=(7.5, 3.6), dpi=140)
    try:
        if chart_type == "line" and x_col in df.columns and y_col in df.columns:
            if color_col and color_col in df.columns:
                for grp, sub in df.groupby(color_col):
                    ax.plot(sub[x_col].astype(str), sub[y_col], marker="o", label=str(grp))
                ax.legend(title=color_col.replace("_", " ").title(), fontsize=8)
            else:
                ax.plot(df[x_col].astype(str), df[y_col], marker="o", color="#2563eb")
            ax.set_xlabel(x_col.replace("_", " ").title())
            ax.set_ylabel(y_col.replace("_", " ").title())
            ax.tick_params(axis="x", rotation=25)
        elif chart_type == "pie" and x_col in df.columns and y_col in df.columns:
            grouped = df.groupby(x_col, as_index=False)[y_col].sum()
            ax.pie(grouped[y_col], labels=grouped[x_col].astype(str), autopct="%1.1f%%", startangle=90)
        elif chart_type == "scatter" and x_col in df.columns and y_col in df.columns:
            ax.scatter(df[x_col], df[y_col], color="#2563eb", alpha=0.8)
            ax.set_xlabel(x_col.replace("_", " ").title())
            ax.set_ylabel(y_col.replace("_", " ").title())
        elif chart_type == "histogram" and y_col in df.columns:
            ax.hist(df[y_col].dropna(), bins=min(15, max(5, len(df) // 2)), color="#2563eb", edgecolor="white")
            ax.set_xlabel(y_col.replace("_", " ").title())
            ax.set_ylabel("Count")
        elif x_col in df.columns and y_col in df.columns:
            top_df = df.head(15)
            ax.bar(top_df[x_col].astype(str), top_df[y_col], color="#2563eb")
            ax.set_xlabel(x_col.replace("_", " ").title())
            ax.set_ylabel(y_col.replace("_", " ").title())
            ax.tick_params(axis="x", rotation=25)
        else:
            plt.close(fig)
            return None

        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        fig.tight_layout()
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=140)
        return buf.getvalue()
    finally:
        plt.close(fig)


def _col_letter(idx):
    """Convert 1-based column index to Excel column letter (e.g., 1 -> A, 27 -> AA)."""
    out = []
    while idx > 0:
        idx, rem = divmod(idx - 1, 26)
        out.append(chr(65 + rem))
    return "".join(reversed(out))


def _write_sheet_xml(zf, arcname, rows_iter):
    """Stream rows directly into an OOXML worksheet XML inside a ZipFile to keep memory low."""
    with zf.open(arcname, "w") as f:
        f.write(b'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>')
        f.write(b'<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>')
        for r_idx, row in enumerate(rows_iter, start=1):
            parts = [f'<row r="{r_idx}">']
            for c_idx, val in enumerate(row, start=1):
                ref = f"{_col_letter(c_idx)}{r_idx}"
                if val is None:
                    continue
                if isinstance(val, (int, float)) and not isinstance(val, bool):
                    parts.append(f'<c r="{ref}"><v>{val}</v></c>')
                else:
                    text = _xml_escape(str(val))
                    parts.append(f'<c r="{ref}" t="inlineStr"><is><t>{text}</t></is></c>')
            parts.append("</row>")
            f.write("".join(parts).encode("utf-8"))
        f.write(b"</sheetData></worksheet>")


def _build_xlsx_bytes(report):
    """Build a multi-sheet Excel (.xlsx) workbook using temporary file handling and streaming XML."""
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".xlsx")
    tmp_path = tmp.name
    tmp.close()
    try:
        summary_rows = [
            ["Report Title", report.title],
            ["Generated At (UTC)", report.generated_at],
            ["Database Context", report.database_context],
            ["Original Question", report.original_question],
            ["Filters Applied", ", ".join(report.filters_applied) if report.filters_applied else "None"],
            ["Generated SQL", report.sql_used],
            ["Total Rows", report.total_rows],
            ["Summary", report.summary],
            [],
            ["Discovered Insights"],
        ]
        for ins in report.insights:
            summary_rows.append([ins.get("title", "Insight"), ins.get("observation", "")])
        if not report.insights:
            summary_rows.append(["None", "No automated insights generated for this result set."])

        if report.anomalies:
            summary_rows.append([])
            summary_rows.append(["Potential Anomalies"])
            for anom in report.anomalies:
                summary_rows.append([
                    f"{anom.get('column', '')} = {anom.get('value', '')}",
                    anom.get("reason", ""),
                ])

        def data_rows_iter():
            yield report.columns
            for r in report.preview_rows:
                yield r

        with zipfile.ZipFile(tmp_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr(
                "[Content_Types].xml",
                '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
                '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
                '<Default Extension="xml" ContentType="application/xml"/>'
                '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
                '<Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
                '<Override PartName="/xl/worksheets/sheet2.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
                "</Types>",
            )
            zf.writestr(
                "_rels/.rels",
                '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>'
                "</Relationships>",
            )
            zf.writestr(
                "xl/workbook.xml",
                '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
                'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
                '<sheets>'
                '<sheet name="Summary &amp; Insights" sheetId="1" r:id="rId1"/>'
                '<sheet name="Query Data" sheetId="2" r:id="rId2"/>'
                '</sheets></workbook>',
            )
            zf.writestr(
                "xl/_rels/workbook.xml.rels",
                '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/>'
                '<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet2.xml"/>'
                "</Relationships>",
            )
            _write_sheet_xml(zf, "xl/worksheets/sheet1.xml", iter(summary_rows))
            _write_sheet_xml(zf, "xl/worksheets/sheet2.xml", data_rows_iter())

        with open(tmp_path, "rb") as f:
            return f.read()
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)


def _build_pdf_bytes(report, all_rows, max_table_rows=40):
    """Build a multi-page PDF report with summary, insights, chart, and data table using secure temp cleanup."""
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".pdf")
    tmp_path = tmp.name
    tmp.close()
    try:
        with PdfPages(tmp_path) as pdf:
            # Page 1: Executive Summary, Metadata, Insights & Embedded Chart
            fig = plt.figure(figsize=(8.5, 11.0))
            fig.patch.set_facecolor("white")
            y = 0.95
            fig.text(0.06, y, report.title, fontsize=16, fontweight="bold", color="#111827")
            y -= 0.035
            fig.text(
                0.06,
                y,
                f"Generated: {report.generated_at}  |  Database: {report.database_context}",
                fontsize=9,
                color="#4b5563",
            )
            y -= 0.025
            filters_txt = ", ".join(report.filters_applied) if report.filters_applied else "None"
            fig.text(0.06, y, f"Question: {report.original_question}", fontsize=9, color="#1f2937")
            y -= 0.022
            fig.text(0.06, y, f"Filters: {filters_txt}", fontsize=9, color="#1f2937")
            y -= 0.022
            sql_short = (report.sql_used[:115] + "...") if len(report.sql_used) > 115 else report.sql_used
            fig.text(0.06, y, f"SQL: {sql_short}", fontsize=8, family="monospace", color="#374151")
            y -= 0.035

            fig.text(0.06, y, "Executive Summary", fontsize=12, fontweight="bold", color="#111827")
            y -= 0.025
            summary_lines = [report.summary[i:i + 95] for i in range(0, len(report.summary), 95)] or ["No summary available."]
            for line in summary_lines[:5]:
                fig.text(0.06, y, line, fontsize=9, color="#1f2937")
                y -= 0.02

            if report.insights:
                y -= 0.015
                fig.text(0.06, y, "Discovered Insights", fontsize=12, fontweight="bold", color="#111827")
                y -= 0.025
                for ins in report.insights[:4]:
                    txt = f"- {ins.get('title', 'Insight')}: {ins.get('observation', '')}"
                    for seg in [txt[i:i + 95] for i in range(0, min(len(txt), 190), 95)]:
                        fig.text(0.06, y, seg, fontsize=8.5, color="#1f2937")
                        y -= 0.018

            if report.chart_png_bytes:
                img = plt.imread(io.BytesIO(report.chart_png_bytes), format="png")
                ax_img = fig.add_axes([0.06, 0.06, 0.88, max(0.22, min(0.42, y - 0.09))])
                ax_img.imshow(img)
                ax_img.axis("off")

            pdf.savefig(fig)
            plt.close(fig)

            # Page 2: Data Table
            if report.columns and all_rows:
                shown_rows = all_rows[:max_table_rows]
                fig_tbl, ax_tbl = plt.subplots(figsize=(8.5, 11.0))
                ax_tbl.axis("off")
                ax_tbl.set_title(
                    f"Retrieved Data Table (showing {len(shown_rows)} of {report.total_rows} rows)",
                    fontsize=12,
                    fontweight="bold",
                    loc="left",
                    pad=12,
                )
                cell_text = [
                    [("" if v is None else str(v)[:28]) for v in r]
                    for r in shown_rows
                ]
                tbl = ax_tbl.table(
                    cellText=cell_text,
                    colLabels=[str(c)[:24] for c in report.columns],
                    loc="upper center",
                    cellLoc="left",
                )
                tbl.auto_set_font_size(False)
                tbl.set_fontsize(7.5)
                tbl.scale(1.0, 1.25)
                pdf.savefig(fig_tbl)
                plt.close(fig_tbl)

        with open(tmp_path, "rb") as f:
            return f.read()
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)


class ReportGenerationAgent:
    """Generates downloadable PDF and Excel analytical reports from validated database results."""

    name = "ReportGenerationAgent"

    def __init__(self, validation_agent=None, execution_agent=None, explanation_agent=None):
        self.validation_agent = validation_agent or SQLValidationAgent()
        self.execution_agent = execution_agent or SQLExecutionAgent(validation_agent=self.validation_agent)
        self.explanation_agent = explanation_agent or SQLExplanationAgent()

    def run(
        self,
        question,
        schema_ctx,
        adapter=None,
        dialect="MySQL",
        approved=True,
        config=None,
        auth_ctx=None,
        rbac_manager=None,
    ):
        cfg = config or ReportConfig()
        generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

        if not approved:
            return ReportResult(
                status="error",
                original_question=question,
                generated_at=generated_at,
                database_context=str(dialect),
                error_message="User permission is required to generate a database report.",
            )

        if adapter is None:
            return ReportResult(
                status="error",
                original_question=question,
                generated_at=generated_at,
                database_context=str(dialect),
                error_message="An active database connection is required to generate a report.",
            )

        full_schema = dict(getattr(schema_ctx, "full_schema", None) or {})
        if not full_schema:
            full_schema = adapter.get_schema()
        if auth_ctx is not None:
            full_schema = auth_ctx.filter_schema(full_schema)

        spec = _parse_report_spec(question)
        table, time_col, metric_col, cat_col = _select_report_target(question, full_schema)
        if not table:
            return ReportResult(
                status="error",
                original_question=question,
                generated_at=generated_at,
                database_context=str(dialect),
                error_message="No suitable database table matched your report request.",
            )

        cols = list(full_schema[table])
        tbl_sql = quote_identifier(table)
        where_parts = []
        filters_applied = []

        # Period filters
        if time_col and spec["ym_filter"]:
            where_parts.append(f"{quote_identifier(time_col)} LIKE '{spec['ym_filter']}%'")
            filters_applied.append(f"{time_col} = {spec['ym_filter']}")
        elif time_col and spec["year_filter"]:
            where_parts.append(f"{quote_identifier(time_col)} LIKE '{spec['year_filter']}%'")
            filters_applied.append(f"{time_col} in {spec['year_filter']}")

        # Entity / category filters from live sample values
        try:
            samples = adapter.get_sample_values(max_values=25).get(table, {})
        except Exception:
            samples = {}
        lowered_q = (question or "").lower()
        for c in cols:
            if _is_id_col(c) or c == time_col:
                continue
            for val in samples.get(c, []):
                sval = str(val).strip()
                if len(sval) >= 2 and re.search(rf"(?<!\w){re.escape(sval.lower())}(?!\w)", lowered_q):
                    escaped = sval.replace("'", "''")
                    where_parts.append(f"{quote_identifier(c)} = '{escaped}'")
                    filters_applied.append(f"{c} = {sval}")
                    break

        where_sql = f" WHERE {' AND '.join(where_parts)}" if where_parts else ""

        gran = spec["granularity"]
        is_sqlite = str(dialect).lower() == "sqlite"
        if gran and time_col and metric_col:
            t_sql = quote_identifier(time_col)
            m_sql = quote_identifier(metric_col)
            if gran == "year":
                p_expr = f"strftime('%Y', {t_sql})" if is_sqlite else f"DATE_FORMAT({t_sql}, '%Y')"
            elif gran == "quarter":
                p_expr = (
                    f"(strftime('%Y', {t_sql}) || '-Q' || ((CAST(strftime('%m', {t_sql}) AS INTEGER) - 1) / 3 + 1))"
                    if is_sqlite
                    else f"CONCAT(YEAR({t_sql}), '-Q', QUARTER({t_sql}))"
                )
            elif gran == "week":
                p_expr = f"strftime('%Y-W%W', {t_sql})" if is_sqlite else f"DATE_FORMAT({t_sql}, '%x-W%v')"
            elif gran == "day":
                p_expr = f"strftime('%Y-%m-%d', {t_sql})" if is_sqlite else f"DATE_FORMAT({t_sql}, '%Y-%m-%d')"
            else:
                p_expr = f"strftime('%Y-%m', {t_sql})" if is_sqlite else f"DATE_FORMAT({t_sql}, '%Y-%m')"
            alias = quote_identifier(gran)
            if cat_col and re.search(rf"\bby\s+{re.escape(cat_col.lower())}\b", lowered_q):
                c_sql = quote_identifier(cat_col)
                sql = (
                    f"SELECT {p_expr} AS {alias}, {c_sql}, SUM({m_sql}) AS {quote_identifier('total_' + metric_col)} "
                    f"FROM {tbl_sql}{where_sql} GROUP BY {alias}, {c_sql} ORDER BY {alias} ASC"
                )
            else:
                sql = (
                    f"SELECT {p_expr} AS {alias}, SUM({m_sql}) AS {quote_identifier('total_' + metric_col)} "
                    f"FROM {tbl_sql}{where_sql} GROUP BY {alias} ORDER BY {alias} ASC"
                )
        elif cat_col and metric_col and re.search(rf"\bby\s+{re.escape(cat_col.lower())}\b", lowered_q):
            c_sql = quote_identifier(cat_col)
            m_sql = quote_identifier(metric_col)
            sql = (
                f"SELECT {c_sql}, SUM({m_sql}) AS {quote_identifier('total_' + metric_col)} "
                f"FROM {tbl_sql}{where_sql} GROUP BY {c_sql} ORDER BY {quote_identifier('total_' + metric_col)} DESC"
            )
        else:
            order_col = quote_identifier(time_col) if time_col else quote_identifier(cols[0])
            sql = f"SELECT * FROM {tbl_sql}{where_sql} ORDER BY {order_col} ASC LIMIT {int(cfg.max_rows)}"

        try:
            exec_res = self.execution_agent.run(
                sql,
                adapter,
                approved=approved,
                row_limit=cfg.max_rows,
                auth_ctx=auth_ctx,
                rbac_manager=rbac_manager,
            )
        except Exception as exc:
            return ReportResult(
                status="error",
                original_question=question,
                generated_at=generated_at,
                database_context=str(dialect),
                sql_used=sql,
                filters_applied=filters_applied,
                error_message=f"Unable to retrieve report data: {exc}",
            )

        if not exec_res.rows:
            return ReportResult(
                status="no_data",
                title=f"{table.replace('_', ' ').title()} Report",
                generated_at=generated_at,
                database_context=str(dialect),
                original_question=question,
                sql_used=sql,
                filters_applied=filters_applied,
                columns=list(exec_res.columns),
                error_message="The report query returned 0 matching rows.",
            )

        exec_res.summary = self.explanation_agent.interpret_results(
            question,
            sql,
            exec_res,
        )

        df = prepare_dataframe(exec_res.columns, exec_res.rows)
        viz_plan = exec_res.visualization or DataVisualizationAgent().plan(question, sql, exec_res).to_dict()
        chart_png = _render_chart_png(df, viz_plan)

        metric_label = (metric_col or table).replace("_", " ").title()
        gran_label = f"{gran.title()}ly " if gran else ""
        year_label = f" ({spec['year_filter']})" if spec["year_filter"] else ""
        title = f"{gran_label}{metric_label} Report{year_label}"

        insights_list = (exec_res.insights or {}).get("insights") or []
        anomalies_list = (exec_res.anomalies or {}).get("anomalies") or []

        report = ReportResult(
            status="ok",
            title=title,
            generated_at=generated_at,
            database_context=f"{dialect} ({table})",
            original_question=question,
            sql_used=sql,
            filters_applied=filters_applied,
            summary=exec_res.summary,
            insights=insights_list,
            anomalies=anomalies_list,
            columns=list(exec_res.columns),
            preview_rows=[list(r) for r in exec_res.rows[:cfg.preview_rows]],
            total_rows=len(exec_res.rows),
            truncated=exec_res.truncated,
            visualization=viz_plan,
            chart_png_bytes=chart_png,
            preferred_format=spec["preferred_format"],
        )

        try:
            report.xlsx_bytes = _build_xlsx_bytes(
                ReportResult(
                    status="ok",
                    title=report.title,
                    generated_at=report.generated_at,
                    database_context=report.database_context,
                    original_question=report.original_question,
                    sql_used=report.sql_used,
                    filters_applied=report.filters_applied,
                    summary=report.summary,
                    insights=report.insights,
                    anomalies=report.anomalies,
                    columns=report.columns,
                    preview_rows=[list(r) for r in exec_res.rows],
                    total_rows=report.total_rows,
                )
            )
            report.pdf_bytes = _build_pdf_bytes(
                report,
                [list(r) for r in exec_res.rows],
                max_table_rows=cfg.pdf_max_table_rows,
            )
        except Exception as exc:
            report.status = "error"
            report.error_message = f"Failed to build report file: {exc}"

        return report
