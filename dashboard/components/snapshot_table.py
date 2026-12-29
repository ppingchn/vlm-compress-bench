"""Snapshot table component."""
import dash_bootstrap_components as dbc
from dash import html
from datetime import datetime
from typing import List, Dict, Any

from dashboard.styles import COLORS
from dashboard.utils import format_ratio, format_size_mb


def create_snapshot_table(snapshots_list: List[Dict[str, Any]]) -> html.Div:
    """Create a clean, scannable table displaying loaded snapshots with quick actions."""
    if not snapshots_list:
        return html.Div(
            "No snapshots loaded yet. Upload a snapshot JSON above to get started.",
            className="text-center py-5",
            style={'color': COLORS.get('text_muted', '#6c757d')},
        )

    ordered = sorted(
        snapshots_list,
        key=lambda s: (0 if s.get('model_info', {}).get('is_baseline') else 1, s.get('label', '')),
    )

    header = html.Thead(html.Tr([
        html.Th("Model / Label"),
        html.Th("Precision"),
        html.Th("Method"),
        html.Th("Size"),
        html.Th("Ratio"),
        html.Th("Tasks"),
        html.Th("Added"),
        html.Th("Action", className="text-end"),
    ]))

    rows = []
    for snap in ordered:
        sid = snap.get('snapshot_id', '')
        info = snap.get('model_info', {})
        eff = snap.get('general_efficiency', {})
        metrics = snap.get('metrics', {})

        is_baseline = info.get('is_baseline', False)
        label_text = snap.get('label', 'Unnamed')
        badge = dbc.Badge(
            "Baseline" if is_baseline else "Compressed",
            color="primary" if is_baseline else "info",
            pill=True,
            className="ms-2",
            style={'fontSize': '0.68rem', 'fontWeight': '600'},
        )

        label_cell = html.Td([
            html.Div([
                html.Span(label_text, className="fw-semibold", style={'color': COLORS['text_primary']}),
                badge,
            ], className="d-flex align-items-center flex-wrap"),
            html.Small(
                f"{info.get('model_name', '')} · {info.get('base_llm', '')}".strip(' ·'),
                style={'color': COLORS['text_muted'], 'fontSize': '0.78rem'},
            ),
        ])

        precision = (info.get('precision') or '—').upper()
        method = info.get('compression_method') or 'None'
        size_str = format_size_mb(eff.get('model_size_mb'))
        ratio_str = format_ratio(eff.get('compression_ratio', 1.0))
        task_count = len(metrics) if isinstance(metrics, dict) else 0
        tasks_str = f"{task_count} group{'s' if task_count != 1 else ''}"

        ts_raw = snap.get('timestamp', '')
        try:
            ts_dt = datetime.fromisoformat(ts_raw.replace('Z', '+00:00'))
            ts_str = ts_dt.strftime('%Y-%m-%d')
        except (ValueError, TypeError):
            ts_str = ts_raw[:10] if ts_raw else '—'

        action_btn = dbc.Button(
            ["Compare ", html.I(className="bi bi-arrow-right ms-1")],
            id={'type': 'manager-compare-btn', 'index': sid},
            color="primary" if not is_baseline else "outline-primary",
            size="sm",
            className="py-1 px-2",
            style={'fontSize': '0.8rem', 'whiteSpace': 'nowrap'},
        )

        rows.append(html.Tr([
            label_cell,
            html.Td(dbc.Badge(precision, color="dark", className="border border-secondary")),
            html.Td(method, style={'color': COLORS['text_secondary']}),
            html.Td(size_str),
            html.Td(ratio_str, style={'color': COLORS['accent_cyan'] if not is_baseline else COLORS['text_secondary'], 'fontWeight': '600'}),
            html.Td(tasks_str, style={'color': COLORS['text_secondary']}),
            html.Td(ts_str, style={'color': COLORS['text_muted'], 'fontSize': '0.84rem'}),
            html.Td(action_btn, className="text-end"),
        ]))

    return html.Div(
        dbc.Table(
            [header, html.Tbody(rows)],
            hover=True,
            color='dark',
            responsive=True,
            className='mb-0 vlm-table',
            style={'backgroundColor': 'transparent'},
        ),
        className='vlm-card p-3',
    )
