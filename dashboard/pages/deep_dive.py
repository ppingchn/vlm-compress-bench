"""Deep Dive page — head-to-head sub-metric chart and cards between any two models."""
import dash
import dash_bootstrap_components as dbc
from dash import html, dcc, callback, Input, Output, State
from dashboard.data_bridge import store
from dashboard.components.bar_charts import create_group_comparison_bars
from dashboard.components.cards import create_chart_card
from dashboard.styles import METRIC_LABELS, COLORS, CARD_STYLE
from dashboard.utils import format_score, format_delta, format_pct, group_display_name, truncate_label


def _resolve_defaults(state):
    options = store.get_model_options()
    valid_ids = {o['value'] for o in options}
    baseline = store.baseline
    compressed = store.compressed_snapshots

    default_ref = state.get('ref_id')
    default_target = state.get('target_id')

    if default_ref not in valid_ids:
        default_ref = baseline['snapshot_id'] if baseline else (options[0]['value'] if options else None)
    if default_target not in valid_ids:
        if compressed:
            default_target = compressed[0]['snapshot_id']
        elif len(options) > 1:
            default_target = options[1]['value']
        else:
            default_target = default_ref

    return options, default_ref, default_target


def layout(state=None):
    state = state or {}
    model_options, default_ref, default_target = _resolve_defaults(state)

    if len(model_options) < 2:
        return dbc.Container([
            dbc.Alert([
                html.H5("Insufficient snapshots", className="alert-heading"),
                html.P("Upload at least two model snapshots to inspect sub-metrics."),
                dbc.Button("Go to Snapshot Manager", href="/snapshots", color="primary", size="sm"),
            ], color="info", className="mt-4"),
        ], fluid=True)

    available_groups = store.get_available_metric_groups([default_ref, default_target])
    group_options = [{'label': group_display_name(g), 'value': g} for g in available_groups]
    default_group = state.get('deep_dive_group')
    if default_group not in available_groups:
        default_group = available_groups[0] if available_groups else None

    header = dbc.Row([
        dbc.Col([
            html.H3("Metric Deep Dive", className="text-white fw-bold mb-1"),
            html.P(
                "Inspect individual sub-metrics and direction-adjusted deltas within a task group.",
                className="vlm-page-subtitle",
            ),
        ], md=8, className="mb-2 mb-md-0"),
        dbc.Col([
            dbc.Button(
                [html.I(className="bi bi-arrow-left me-1"), "Back to Compare"],
                href="/compare",
                color="outline-secondary",
                size="sm",
            ),
        ], md=4, className="d-flex justify-content-md-end align-items-center"),
    ], className="mt-2 mb-4")

    controls = dbc.Card(
        dbc.CardBody([
            dbc.Row([
                dbc.Col([
                    html.Label("Metric Group", className="vlm-control-label"),
                    dcc.Dropdown(
                        id='deep-dive-group-dropdown',
                        options=group_options,
                        value=default_group,
                        clearable=False,
                    ),
                ], md=3, sm=12, className="mb-2 mb-md-0"),
                dbc.Col([
                    html.Label("Reference Model (A)", className="vlm-control-label"),
                    dcc.Dropdown(
                        id='deep-dive-ref-dropdown',
                        options=model_options,
                        value=default_ref,
                        clearable=False,
                    ),
                ], md=4, sm=12, className="mb-2 mb-md-0"),
                dbc.Col([
                    dbc.Button(
                        html.I(className="bi bi-arrow-left-right"),
                        id='deep-dive-swap-btn',
                        title="Swap Reference and Target models",
                        outline=True,
                        className="vlm-swap-btn w-100",
                    ),
                ], md=1, sm=12, className="d-flex align-items-end mb-2 mb-md-0"),
                dbc.Col([
                    html.Label("Target Model (B)", className="vlm-control-label"),
                    dcc.Dropdown(
                        id='deep-dive-target-dropdown',
                        options=model_options,
                        value=default_target,
                        clearable=False,
                    ),
                ], md=4, sm=12),
            ]),
        ], className="py-3"),
        style={**CARD_STYLE, 'padding': '4px'},
        className="mb-4 vlm-card",
    )

    return dbc.Container([
        header,
        controls,
        html.Div(id='deep-dive-warning-container'),
        html.Div(id='deep-dive-header', className="mb-3"),
        html.Div(id='deep-dive-chart-container', className="mb-4"),
        html.Div(id='deep-dive-table-container'),
    ], fluid=True)


# ─── Helpers ───────────────────────────────────────────────────────────
def _delta_badge(delta, retention_pct):
    """Return a concise styled badge showing delta and retention."""
    if delta > 0.005:
        color = COLORS['improvement']
        arrow = "▲"
    elif delta < -0.005:
        color = COLORS['degradation']
        arrow = "▼"
    else:
        color = COLORS['text_secondary']
        arrow = "●"

    return html.Div([
        html.Span(
            f"{arrow} {format_delta(delta)}",
            style={'color': color, 'fontWeight': '700', 'fontSize': '0.95rem'},
        ),
        html.Span(
            f"({format_pct(retention_pct)})",
            style={'color': COLORS['text_muted'], 'fontSize': '0.82rem', 'marginLeft': '6px'},
        ),
    ])


def _build_head_to_head_card(row, ref_label, target_label):
    """Build a single head-to-head card for one sub-metric."""
    metric_key = row['metric']
    metric_display = METRIC_LABELS.get(metric_key, metric_key.replace('_', ' ').title())

    r_val = row['baseline']
    t_val = row['compressed']
    delta = row['delta']
    retention = row['retention_pct']

    if delta > 0.005:
        t_color = COLORS['improvement']
    elif delta < -0.005:
        t_color = COLORS['degradation']
    else:
        t_color = COLORS['text_primary']

    return dbc.Card(
        dbc.CardBody([
            html.Div(
                metric_display,
                style={
                    'color': COLORS['text_secondary'],
                    'fontSize': '0.78rem',
                    'textTransform': 'uppercase',
                    'letterSpacing': '0.5px',
                    'fontWeight': '600',
                    'marginBottom': '12px',
                    'textAlign': 'center',
                },
            ),
            html.Div([
                html.Div([
                    html.Div(
                        format_score(r_val),
                        style={'fontSize': '1.45rem', 'fontWeight': '700', 'color': COLORS['baseline']},
                    ),
                    html.Div(
                        truncate_label(ref_label, 20),
                        title=ref_label,
                        style={'fontSize': '0.72rem', 'color': COLORS['text_muted'], 'marginTop': '2px'},
                    ),
                ], style={'flex': '1', 'textAlign': 'center', 'minWidth': '0'}),
                html.Div(
                    "vs",
                    style={
                        'color': COLORS['text_muted'],
                        'fontSize': '0.8rem',
                        'fontWeight': '600',
                        'padding': '0 10px',
                        'alignSelf': 'center',
                    },
                ),
                html.Div([
                    html.Div(
                        format_score(t_val),
                        style={'fontSize': '1.45rem', 'fontWeight': '700', 'color': t_color},
                    ),
                    html.Div(
                        truncate_label(target_label, 20),
                        title=target_label,
                        style={'fontSize': '0.72rem', 'color': COLORS['text_muted'], 'marginTop': '2px'},
                    ),
                ], style={'flex': '1', 'textAlign': 'center', 'minWidth': '0'}),
            ], className='d-flex', style={'marginBottom': '12px'}),
            html.Div(
                _delta_badge(delta, retention),
                style={'textAlign': 'center'},
            ),
        ]),
        style={**CARD_STYLE},
        className='h-100 vlm-card',
    )


# ─── Callbacks ─────────────────────────────────────────────────────────
@callback(
    Output('deep-dive-ref-dropdown', 'value'),
    Output('deep-dive-target-dropdown', 'value'),
    Input('deep-dive-swap-btn', 'n_clicks'),
    State('deep-dive-ref-dropdown', 'value'),
    State('deep-dive-target-dropdown', 'value'),
    prevent_initial_call=True,
)
def swap_deep_dive_models(n_clicks, ref_id, target_id):
    if not n_clicks:
        return dash.no_update, dash.no_update
    return target_id, ref_id


@callback(
    Output('deep-dive-group-dropdown', 'options'),
    Input('deep-dive-ref-dropdown', 'value'),
    Input('deep-dive-target-dropdown', 'value'),
)
def refresh_deep_dive_group_options(ref_id, target_id):
    groups = store.get_available_metric_groups([ref_id, target_id] if ref_id and target_id else None)
    return [{'label': group_display_name(g), 'value': g} for g in groups]


@callback(
    Output('deep-dive-warning-container', 'children'),
    Output('deep-dive-header', 'children'),
    Output('deep-dive-chart-container', 'children'),
    Output('deep-dive-table-container', 'children'),
    Output('app-state-store', 'data', allow_duplicate=True),
    Input('deep-dive-group-dropdown', 'value'),
    Input('deep-dive-ref-dropdown', 'value'),
    Input('deep-dive-target-dropdown', 'value'),
    State('app-state-store', 'data'),
    prevent_initial_call='initial_duplicate',
)
def update_deep_dive(group_id, ref_id, target_id, state):
    state = dict(state or {})
    if not group_id or not ref_id or not target_id:
        return html.Div(), html.Div(), html.Div(), html.Div(), state

    ref_snap = store.get_snapshot(ref_id)
    target_snap = store.get_snapshot(target_id)
    if not ref_snap or not target_snap:
        return html.Div(), html.Div(), html.Div(), html.Div(), state

    state['ref_id'] = ref_id
    state['target_id'] = target_id
    state['deep_dive_group'] = group_id

    if ref_id == target_id:
        warning = dbc.Alert(
            [html.I(className="bi bi-info-circle me-2"), "Select two different models to inspect sub-metric differences."],
            color="warning",
            className="mb-3",
        )
        return warning, html.Div(), html.Div(), html.Div(), state

    df = store.get_comparison_dataframe(ref_id, target_id, group_id)
    if df is None or df.empty:
        return (
            html.Div(),
            html.H5(f"No data for {group_display_name(group_id)}", className="text-white"),
            html.Div(),
            html.Div(),
            state,
        )

    ref_label = ref_snap['label']
    target_label = target_snap['label']

    header = html.Div([
        html.H5(
            f"{group_display_name(group_id)} — Head-to-Head Breakdown",
            className="text-white fw-semibold mb-0",
        ),
        html.Small(
            f"Positive deltas always indicate improvement by Model B ({target_label}) over Model A ({ref_label}).",
            style={'color': COLORS['text_muted']},
        ),
    ])

    bar_fig = create_group_comparison_bars(df, group_id, ref_label, target_label, title=None)
    chart_card = create_chart_card(
        title=f"{group_display_name(group_id)} — Sub-Metric Comparison",
        subtitle=f"{ref_label} vs. {target_label} (deltas oriented so positive = better)",
        icon="bi-bar-chart-steps",
        figure=bar_fig,
    )

    cards = [
        dbc.Col(
            _build_head_to_head_card(row, ref_label, target_label),
            lg=4, md=6, sm=12,
            className='mb-3',
        )
        for _, row in df.iterrows()
    ]

    return html.Div(), header, chart_card, dbc.Row(cards), state
