"""
Plotly Dash Dashboard
=====================
Interactive visualization of schedule quality, resource utilization,
and fairness audit results.

Tabs:
1. Schedule Gantt — who works when, coloured by shift type
2. Fairness Audit — disparity scores, bias flags, group comparisons
3. Resource Utilization — hours per employee, coverage by role
4. Historical — fairness score trend across schedule runs
"""

import json
import logging
from datetime import datetime

import dash
import dash_bootstrap_components as dbc
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
from dash import Input, Output, callback, dcc, html

logger = logging.getLogger(__name__)

# ── Config ────────────────────────────────────────────────────────────────────
API_BASE = API_BASE = "http://api:8000/api/v1"
SHIFT_COLORS = {
    "morning": "#5DCAA5",
    "afternoon": "#378ADD",
    "night": "#7F77DD",
    "on_call": "#EF9F27",
}

# ── App ───────────────────────────────────────────────────────────────────────
app = dash.Dash(
    __name__,
    external_stylesheets=[dbc.themes.BOOTSTRAP, dbc.icons.BOOTSTRAP],
    title="Workforce Scheduler — Dashboard",
    suppress_callback_exceptions=True,
)


def fetch(path: str) -> dict:
    try:
        r = requests.get(f"{API_BASE}{path}", timeout=5)
        r.raise_for_status()
        return r.json().get("data", {})
    except Exception as e:
        logger.warning(f"API call failed: {path} — {e}")
        return {}


# ── Layout ────────────────────────────────────────────────────────────────────
app.layout = dbc.Container(
    fluid=True,
    children=[
        # Header
        dbc.Row(
            dbc.Col(
                html.Div([
                    html.H1("Workforce Scheduler", className="mb-0",
                            style={"fontSize": "1.5rem", "fontWeight": "500"}),
                    html.Small("Responsible AI · Schedule Optimization · Fairness Audit",
                               className="text-muted"),
                ], className="py-3 border-bottom"),
            )
        ),

        # Schedule selector
        dbc.Row([
            dbc.Col([
                dbc.Label("Schedule", html_for="schedule-dropdown"),
                dcc.Dropdown(id="schedule-dropdown", placeholder="Select a schedule…"),
            ], md=4, className="mt-3"),
            dbc.Col([
                dbc.Button(
                    [html.I(className="bi bi-arrow-clockwise me-1"), "Refresh"],
                    id="refresh-btn", color="light", size="sm", className="mt-4",
                ),
            ], md=2),
        ]),

        # KPI cards
        dbc.Row(id="kpi-cards", className="mt-3 g-3"),

        # Tabs
        dbc.Tabs(
            id="main-tabs",
            active_tab="tab-gantt",
            className="mt-4",
            children=[
                dbc.Tab(label="Schedule", tab_id="tab-gantt"),
                dbc.Tab(label="Fairness Audit", tab_id="tab-fairness"),
                dbc.Tab(label="Utilization", tab_id="tab-util"),
                dbc.Tab(label="History", tab_id="tab-history"),
            ],
        ),
        html.Div(id="tab-content", className="mt-3"),

        # Data stores
        dcc.Store(id="schedule-data"),
        dcc.Store(id="audit-data"),
        dcc.Interval(id="auto-refresh", interval=30_000, n_intervals=0),
    ],
    style={"maxWidth": "1400px"},
)


# ── Callbacks ─────────────────────────────────────────────────────────────────

@callback(
    Output("schedule-dropdown", "options"),
    Output("schedule-dropdown", "value"),
    Input("refresh-btn", "n_clicks"),
    Input("auto-refresh", "n_intervals"),
)
def update_schedule_list(_clicks, _intervals):
    schedules = fetch("/schedules")
    if not isinstance(schedules, list):
        return [], None
    options = [
        {"label": f"{s['name']} ({s['status']}) — {s['period_start']}", "value": s["id"]}
        for s in schedules
    ]
    default = schedules[0]["id"] if schedules else None
    return options, default


@callback(
    Output("schedule-data", "data"),
    Output("audit-data", "data"),
    Input("schedule-dropdown", "value"),
)
def load_schedule_data(schedule_id):
    if not schedule_id:
        return {}, {}
    schedule = fetch(f"/schedules/{schedule_id}")
    audit = fetch(f"/schedules/{schedule_id}/audit")
    return schedule, audit


@callback(
    Output("kpi-cards", "children"),
    Input("schedule-data", "data"),
    Input("audit-data", "data"),
)
def update_kpi_cards(schedule, audit):
    if not schedule:
        return []

    assignments = schedule.get("assignments", [])
    status = schedule.get("status", "unknown")
    solve_time = schedule.get("solve_time_seconds")
    fairness = audit.get("overall_fairness_score") if audit else None
    bias_flags = audit.get("bias_flags", []) if audit else []

    status_color = {"solved": "success", "pending": "warning", "failed": "danger"}.get(status, "secondary")
    fairness_color = "success" if fairness and fairness >= 0.8 else ("warning" if fairness and fairness >= 0.5 else "danger")

    def card(title, value, color, icon):
        return dbc.Col(
            dbc.Card([
                dbc.CardBody([
                    html.Div([
                        html.I(className=f"bi {icon} fs-3 text-{color} me-3"),
                        html.Div([
                            html.Div(str(value), className=f"fs-4 fw-500 text-{color}"),
                            html.Small(title, className="text-muted"),
                        ]),
                    ], className="d-flex align-items-center"),
                ])
            ], className="h-100"),
            md=3,
        )

    return [
        card("Assignments", len(assignments), status_color, "bi-calendar-check"),
        card("Status", status.title(), status_color, "bi-cpu"),
        card("Solve time", f"{solve_time:.1f}s" if solve_time else "—", "primary", "bi-stopwatch"),
        card(
            "Fairness score",
            f"{fairness:.2f}" if fairness is not None else "—",
            fairness_color,
            "bi-shield-check" if not bias_flags else "bi-exclamation-triangle",
        ),
    ]


@callback(
    Output("tab-content", "children"),
    Input("main-tabs", "active_tab"),
    Input("schedule-data", "data"),
    Input("audit-data", "data"),
)
def render_tab(active_tab, schedule, audit):
    if active_tab == "tab-gantt":
        return _render_gantt(schedule)
    elif active_tab == "tab-fairness":
        return _render_fairness(audit)
    elif active_tab == "tab-util":
        return _render_utilization(schedule)
    elif active_tab == "tab-history":
        return _render_history()
    return html.Div("Select a tab")


# ── Tab renderers ─────────────────────────────────────────────────────────────

def _render_gantt(schedule: dict) -> html.Div:
    assignments = schedule.get("assignments", [])
    if not assignments:
        return html.Div("No assignments to display.", className="text-muted p-3")

    # Build Gantt dataframe from assignments + shifts
    # (In a real app, we'd join with shift details from the API)
    rows = []
    for i, a in enumerate(assignments):
        rows.append({
            "Employee": a.get("employee_id", "")[:8],
            "Shift": a.get("shift_id", "")[:8],
            "Explanation": a.get("explanation", ""),
            "Index": i,
        })

    df = pd.DataFrame(rows)
    if df.empty:
        return html.Div("No assignment data.")

    # Simple bar chart as Gantt proxy (real Gantt needs shift date/time)
    fig = go.Figure()
    fig.add_trace(go.Bar(
        y=df["Employee"],
        x=[1] * len(df),
        orientation="h",
        text=df["Shift"],
        hovertext=df["Explanation"],
        hovertemplate="<b>Employee:</b> %{y}<br><b>Shift:</b> %{text}<br><b>Reason:</b> %{hovertext}<extra></extra>",
        marker_color="#5DCAA5",
    ))
    fig.update_layout(
        title="Shift Assignments (hover for XAI explanations)",
        xaxis_title="Shifts assigned",
        yaxis_title="Employee",
        height=max(400, len(df) * 20),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"family": "sans-serif", "size": 12},
    )

    return html.Div([
        dcc.Graph(figure=fig),
        html.Hr(),
        html.H6("XAI Decision Log", className="mt-3"),
        dbc.Table(
            [
                html.Thead(html.Tr([html.Th("Employee"), html.Th("Shift"), html.Th("Explanation")])),
                html.Tbody([
                    html.Tr([
                        html.Td(row["Employee"]),
                        html.Td(row["Shift"]),
                        html.Td(row["Explanation"] or "—", style={"fontSize": "0.85rem"}),
                    ])
                    for _, row in df.iterrows()
                ]),
            ],
            striped=True, hover=True, responsive=True, size="sm",
        ),
    ])


def _render_fairness(audit: dict) -> html.Div:
    if not audit:
        return html.Div("No audit data available for this schedule.", className="text-muted p-3")

    score = audit.get("overall_fairness_score", 0)
    flags = audit.get("bias_flags", [])
    disparity = audit.get("disparity_scores", {})
    narrative = audit.get("audit_narrative", "")
    desirability = audit.get("avg_desirability_by_group", {})

    # Disparity gauge
    gauge = go.Figure(go.Indicator(
        mode="gauge+number",
        value=score,
        number={"suffix": "", "font": {"size": 36}},
        gauge={
            "axis": {"range": [0, 1]},
            "bar": {"color": "#5DCAA5" if score >= 0.8 else ("#EF9F27" if score >= 0.5 else "#E24B4A")},
            "steps": [
                {"range": [0, 0.5], "color": "#FCE8E8"},
                {"range": [0.5, 0.8], "color": "#FEF6E4"},
                {"range": [0.8, 1.0], "color": "#EAF7F2"},
            ],
        },
        title={"text": "Fairness Score"},
    ))
    gauge.update_layout(height=200, paper_bgcolor="rgba(0,0,0,0)", margin={"t": 50, "b": 10})

    # Disparity bar chart
    if disparity:
        disp_fig = px.bar(
            x=list(disparity.keys()),
            y=list(disparity.values()),
            labels={"x": "Protected attribute", "y": "Max group disparity"},
            title="Disparity by protected attribute",
            color=list(disparity.values()),
            color_continuous_scale=["#5DCAA5", "#EF9F27", "#E24B4A"],
        )
        disp_fig.add_hline(
            y=0.10, line_dash="dash", line_color="#E24B4A",
            annotation_text="Alert threshold (10%)",
        )
        disp_fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            showlegend=False, height=300,
        )
    else:
        disp_fig = go.Figure()
        disp_fig.add_annotation(text="No disparity data", xref="paper", yref="paper", x=0.5, y=0.5)

    # Desirability by group charts
    desirability_charts = []
    for attr, groups in desirability.items():
        if attr == "overall_avg" or not isinstance(groups, dict):
            continue
        fig = px.bar(
            x=list(groups.keys()),
            y=list(groups.values()),
            labels={"x": attr.replace("_", " ").title(), "y": "Avg desirability"},
            title=f"Avg shift desirability by {attr}",
            color=list(groups.values()),
            color_continuous_scale=["#E24B4A", "#EF9F27", "#5DCAA5"],
            range_color=[0, 1],
        )
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                          showlegend=False, height=250)
        desirability_charts.append(dbc.Col(dcc.Graph(figure=fig), md=6))

    # Bias alert banner
    alert = dbc.Alert(
        [html.I(className="bi bi-exclamation-triangle me-2"),
         f"Bias flags raised for: {', '.join(flags)}"],
        color="warning", className="mb-3",
    ) if flags else dbc.Alert(
        [html.I(className="bi bi-shield-check me-2"), "No bias flags raised"],
        color="success", className="mb-3",
    )

    return html.Div([
        alert,
        dbc.Row([
            dbc.Col(dcc.Graph(figure=gauge), md=4),
            dbc.Col(dcc.Graph(figure=disp_fig), md=8),
        ]),
        html.Hr(),
        html.H6("Audit Narrative"),
        dbc.Card(dbc.CardBody(html.P(narrative, className="mb-0")), className="mb-3 bg-light"),
        html.H6("Desirability by demographic group"),
        dbc.Row(desirability_charts) if desirability_charts else html.Div("No group data."),
    ])


def _render_utilization(schedule: dict) -> html.Div:
    assignments = schedule.get("assignments", [])
    if not assignments:
        return html.Div("No assignment data.", className="text-muted p-3")

    from collections import Counter
    emp_counts = Counter(a["employee_id"][:8] for a in assignments)
    df = pd.DataFrame(emp_counts.items(), columns=["Employee", "Shifts"]).sort_values("Shifts", ascending=True)

    fig = px.bar(
        df, x="Shifts", y="Employee", orientation="h",
        title="Shifts per employee",
        color="Shifts",
        color_continuous_scale=["#B5D4F4", "#185FA5"],
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        showlegend=False, height=max(400, len(df) * 25),
    )

    return dcc.Graph(figure=fig)


def _render_history() -> html.Div:
    logs_data = fetch("/audit/summary")
    if not logs_data or "recent_audits" not in logs_data:
        return html.Div("No historical data yet.", className="text-muted p-3")

    recent = logs_data.get("recent_audits", [])
    stats = {
        "Total schedules audited": logs_data.get("total_audits", 0),
        "Avg fairness score": f"{logs_data.get('avg_fairness_score', 0):.2f}",
        "Schedules with bias flags": logs_data.get("schedules_with_bias_flags", 0),
        "Flag rate": f"{logs_data.get('flag_rate', 0):.1%}",
    }

    if recent:
        scores = [r["fairness_score"] for r in recent if r.get("fairness_score")]
        labels = [r["schedule_id"][:8] for r in recent]
        fig = go.Figure(go.Scatter(
            x=labels, y=scores, mode="lines+markers",
            line={"color": "#5DCAA5", "width": 2},
            marker={"size": 8},
        ))
        fig.update_layout(
            title="Fairness score over time", xaxis_title="Schedule",
            yaxis_title="Score", yaxis_range=[0, 1],
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=300,
        )
    else:
        fig = go.Figure()

    return html.Div([
        dbc.Row([
            dbc.Col(
                dbc.Card(dbc.CardBody([
                    html.Div(v, className="fs-5 fw-500"),
                    html.Small(k, className="text-muted"),
                ])),
                md=3,
            )
            for k, v in stats.items()
        ], className="g-3 mb-4"),
        dcc.Graph(figure=fig) if recent else html.Div("No recent history."),
    ])


if __name__ == "__main__":
    app.run(debug=True, port=8050, host="0.0.0.0")
