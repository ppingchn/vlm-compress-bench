"""Deep Dive page — head-to-head metric comparison between models."""
import dash_bootstrap_components as dbc
from dash import html, dcc, callback, Input, Output
from dashboard.data_bridge import store
from dashboard.styles import METRIC_GROUP_LABELS, METRIC_LABELS, COLORS, CARD_STYLE


def layout():
    baseline_options = store.get_baseline_options()
    compressed_options = store.get_compressed_options()

    if not baseline_options or not compressed_options:
        return dbc.Container(
            html.H3("Insufficient snapshots.", className="text-white mt-4"),
            fluid=True,
        )

    default_baseline = baseline_options[0]['value'] if baseline_options else None
    default_compressed = compressed_options[0]['value'] if compressed_options else None

    controls = dbc.Row([
        dbc.Col([
            html.Label("Metric Group", className="text-white"),
            dcc.Dropdown(
                id='deep-dive-group-dropdown',
                options=[
                    {'label': v, 'value': k}
                    for k, v in METRIC_GROUP_LABELS.items()
                ],
                value=list(METRIC_GROUP_LABELS.keys())[0],
                clearable=False,
                className="text-dark",
            ),
        ], md=4),
        dbc.Col([
            html.Label("Baseline Model", className="text-white"),
            dcc.Dropdown(
                id='deep-dive-baseline-dropdown',
                options=baseline_options,
                value=default_baseline,
                clearable=False,
                className="text-dark",
            ),
        ], md=4),
        dbc.Col([
            html.Label("Compressed Model", className="text-white"),
            dcc.Dropdown(
                id='deep-dive-compressed-dropdown',
                options=compressed_options,
                value=default_compressed,
                clearable=False,
                className="text-dark",
            ),
        ], md=4),
    ], className="mt-4 mb-4")

    return dbc.Container([
        controls,
        html.Div(id='deep-dive-header', className="mb-4 text-white"),
        dbc.Row(dbc.Col(id='deep-dive-table-container')),
    ], fluid=True)


# ─── Helpers ───────────────────────────────────────────────────────────
def _format_value(val):
    """Format a metric value for display."""
    if isinstance(val, float):
        return f"{val:,.2f}" if val != int(val) else f"{int(val)}"
    return str(val)


def _delta_badge(delta, retention_pct, is_inverted):
    """Return a styled badge showing the delta and retention."""
    if delta > 0:
        color = COLORS['improvement']
        arrow = "▲"
    elif delta < 0:
        color = COLORS['degradation']
        arrow = "▼"
    else:
        color = COLORS['neutral']
        arrow = "●"

    return html.Div([
        html.Span(
            f"{arrow} {abs(delta):+.2f}".replace("+-", "-"),
            style={
                'color': color,
                'fontWeight': '700',
                'fontSize': '0.95rem',
            },
        ),
        html.Span(
            f"  ({retention_pct:.1f}%)",
            style={
                'color': COLORS['text_muted'],
                'fontSize': '0.8rem',
                'marginLeft': '6px',
            },
        ),
    ])


def _build_head_to_head_row(row, baseline_label, compressed_label):
    """Build a single head-to-head card for one metric."""
    metric_key = row['metric']
    metric_display = METRIC_LABELS.get(metric_key, metric_key)

    b_val = row['baseline']
    c_val = row['compressed']
    delta = row['delta']
    retention = row['retention_pct']
    is_inv = row['is_inverted']

    # Determine winner colour
    if delta > 0:
        b_color = COLORS['text_secondary']
        c_color = COLORS['improvement']
    elif delta < 0:
        b_color = COLORS['text_secondary']
        c_color = COLORS['degradation']
    else:
        b_color = COLORS['text_secondary']
        c_color = COLORS['text_secondary']

    return dbc.Card(
        dbc.CardBody([
            # Metric name
            html.Div(
                metric_display,
                style={
                    'color': COLORS['text_secondary'],
                    'fontSize': '0.8rem',
                    'textTransform': 'uppercase',
                    'letterSpacing': '0.5px',
                    'marginBottom': '10px',
                    'textAlign': 'center',
                },
            ),
            # Head-to-head values
            html.Div([
                # Baseline side
                html.Div([
                    html.Div(
                        _format_value(b_val),
                        style={
                            'fontSize': '1.5rem',
                            'fontWeight': '700',
                            'color': COLORS['baseline'],
                        },
                    ),
                    html.Div(
                        baseline_label,
                        style={
                            'fontSize': '0.7rem',
                            'color': COLORS['text_muted'],
                            'marginTop': '2px',
                        },
                    ),
                ], style={'flex': '1', 'textAlign': 'center'}),
                # VS divider
                html.Div(
                    "vs",
                    style={
                        'color': COLORS['text_muted'],
                        'fontSize': '0.85rem',
                        'fontWeight': '600',
                        'padding': '0 12px',
                        'alignSelf': 'center',
                    },
                ),
                # Compressed side
                html.Div([
                    html.Div(
                        _format_value(c_val),
                        style={
                            'fontSize': '1.5rem',
                            'fontWeight': '700',
                            'color': c_color,
                        },
                    ),
                    html.Div(
                        compressed_label,
                        style={
                            'fontSize': '0.7rem',
                            'color': COLORS['text_muted'],
                            'marginTop': '2px',
                        },
                    ),
                ], style={'flex': '1', 'textAlign': 'center'}),
            ], className='d-flex', style={'marginBottom': '10px'}),
            # Delta / retention badge
            html.Div(
                _delta_badge(delta, retention, is_inv),
                style={'textAlign': 'center'},
            ),
        ]),
        style={**CARD_STYLE},
        className='h-100',
    )


# ─── Callback ──────────────────────────────────────────────────────────
@callback(
    Output('deep-dive-header', 'children'),
    Output('deep-dive-table-container', 'children'),
    Input('deep-dive-group-dropdown', 'value'),
    Input('deep-dive-baseline-dropdown', 'value'),
    Input('deep-dive-compressed-dropdown', 'value'),
)
def update_deep_dive(group_id, baseline_id, compressed_id):
    if not group_id or not baseline_id or not compressed_id:
        return "", html.Div()

    baseline_snap = store.get_snapshot(baseline_id)
    compressed_snap = store.get_snapshot(compressed_id)

    if not baseline_snap or not compressed_snap:
        return "", html.Div()

    df = store.get_comparison_dataframe(baseline_id, compressed_id, group_id)
    if df is None or df.empty:
        return (
            html.H4(f"No data for {METRIC_GROUP_LABELS.get(group_id, group_id)}"),
            html.Div(),
        )

    baseline_label = baseline_snap['label']
    compressed_label = compressed_snap['label']

    header = html.H4(
        f"Head-to-Head: {METRIC_GROUP_LABELS.get(group_id, group_id)}"
    )

    cards = []
    for _, row in df.iterrows():
        cards.append(
            dbc.Col(
                _build_head_to_head_row(row, baseline_label, compressed_label),
                lg=4, md=6, sm=12,
                className='mb-3',
            )
        )

    return header, dbc.Row(cards)
