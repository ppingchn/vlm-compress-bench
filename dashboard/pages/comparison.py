"""Comparison page — side-by-side comparison of any two models."""
import dash
import dash_bootstrap_components as dbc
from dash import html, dcc, callback, Input, Output, State
from dashboard.data_bridge import store
from dashboard.components.efficiency import create_efficiency_panel
from dashboard.components.cards import create_chart_card
from dashboard.components.radar import create_capability_chart
from dashboard.styles import CARD_STYLE, COLORS
from dashboard.utils import group_display_name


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
                html.H5("Insufficient snapshots for comparison", className="alert-heading"),
                html.P("Please upload at least two model snapshots to compare them side by side."),
                dbc.Button("Go to Snapshot Manager", href="/snapshots", color="primary", size="sm"),
            ], color="info", className="mt-4"),
        ], fluid=True)

    available_groups = store.get_available_metric_groups([default_ref, default_target])
    group_options = [{'label': group_display_name(g), 'value': g} for g in available_groups]
    saved_groups = state.get('selected_groups')
    if saved_groups:
        default_groups = [g for g in saved_groups if g in available_groups] or available_groups
    else:
        default_groups = available_groups

    header = dbc.Row([
        dbc.Col([
            html.H3("Model Comparison", className="text-white fw-bold mb-1"),
            html.P(
                "Compare any two models — baseline vs. compressed, or compressed vs. compressed.",
                className="vlm-page-subtitle",
            ),
        ], md=8, className="mb-2 mb-md-0"),
        dbc.Col([
            dbc.Button(
                ["Open Deep Dive ", html.I(className="bi bi-arrow-right ms-1")],
                id='compare-to-deepdive-btn',
                color="primary",
                size="sm",
            ),
        ], md=4, className="d-flex justify-content-md-end align-items-center"),
    ], className="mt-2 mb-4")

    controls = dbc.Card(
        dbc.CardBody([
            dbc.Row([
                dbc.Col([
                    html.Label("Reference Model (A — 100%)", className="vlm-control-label"),
                    dcc.Dropdown(
                        id='compare-ref-dropdown',
                        options=model_options,
                        value=default_ref,
                        clearable=False,
                    ),
                ], md=5, sm=12, className="mb-2 mb-md-0"),
                dbc.Col([
                    dbc.Button(
                        html.I(className="bi bi-arrow-left-right"),
                        id='compare-swap-btn',
                        title="Swap Reference and Target models",
                        outline=True,
                        className="vlm-swap-btn w-100",
                    ),
                ], md=2, sm=12, className="d-flex align-items-end mb-2 mb-md-0"),
                dbc.Col([
                    html.Label("Target Model (B)", className="vlm-control-label"),
                    dcc.Dropdown(
                        id='compare-target-dropdown',
                        options=model_options,
                        value=default_target,
                        clearable=False,
                    ),
                ], md=5, sm=12),
            ], className="mb-3"),
            dbc.Row([
                dbc.Col([
                    html.Label("Metric Groups (3+ = Radar, 1–2 = Bar)", className="vlm-control-label"),
                    dcc.Dropdown(
                        id='compare-radar-groups-dropdown',
                        options=group_options,
                        value=default_groups,
                        multi=True,
                        placeholder="Select metric groups to display…",
                    ),
                ], md=12),
            ]),
        ], className="py-3"),
        style={**CARD_STYLE, 'padding': '4px'},
        className="mb-4 vlm-card",
    )

    return dbc.Container([
        header,
        controls,
        html.Div(id='compare-warning-container'),
        dbc.Row([
            dbc.Col(
                html.Div(id='compare-radar-container', className="h-100"),
                lg=6, md=12, className="mb-4",
            ),
            dbc.Col([
                html.H6(
                    "Efficiency Trade-Offs",
                    className="text-uppercase fw-semibold mb-3",
                    style={'color': COLORS['text_secondary'], 'fontSize': '0.78rem', 'letterSpacing': '0.05em'},
                ),
                html.Div(id='compare-efficiency-container'),
            ], lg=6, md=12, className="mb-4"),
        ]),
    ], fluid=True)


@callback(
    Output('compare-ref-dropdown', 'value'),
    Output('compare-target-dropdown', 'value'),
    Input('compare-swap-btn', 'n_clicks'),
    State('compare-ref-dropdown', 'value'),
    State('compare-target-dropdown', 'value'),
    prevent_initial_call=True,
)
def swap_compare_models(n_clicks, ref_id, target_id):
    if not n_clicks:
        return dash.no_update, dash.no_update
    return target_id, ref_id


@callback(
    Output('compare-radar-groups-dropdown', 'options'),
    Input('compare-ref-dropdown', 'value'),
    Input('compare-target-dropdown', 'value'),
)
def refresh_compare_group_options(ref_id, target_id):
    groups = store.get_available_metric_groups([ref_id, target_id] if ref_id and target_id else None)
    return [{'label': group_display_name(g), 'value': g} for g in groups]


@callback(
    Output('compare-warning-container', 'children'),
    Output('compare-radar-container', 'children'),
    Output('compare-efficiency-container', 'children'),
    Output('app-state-store', 'data', allow_duplicate=True),
    Input('compare-ref-dropdown', 'value'),
    Input('compare-target-dropdown', 'value'),
    Input('compare-radar-groups-dropdown', 'value'),
    State('app-state-store', 'data'),
    prevent_initial_call='initial_duplicate',
)
def update_compare_charts(ref_id, target_id, selected_groups, state):
    state = dict(state or {})
    if not ref_id or not target_id:
        return html.Div(), html.Div(), html.Div(), state

    ref_snap = store.get_snapshot(ref_id)
    target_snap = store.get_snapshot(target_id)
    if not ref_snap or not target_snap:
        return html.Div(), html.Div(), html.Div(), state

    state['ref_id'] = ref_id
    state['target_id'] = target_id

    if ref_id == target_id:
        warning = dbc.Alert(
            [html.I(className="bi bi-info-circle me-2"), "Select two different models to see meaningful comparisons."],
            color="warning",
            className="mb-3",
        )
        return warning, html.Div(), html.Div(), state

    available = store.get_available_metric_groups([ref_id, target_id])
    active_groups = [g for g in (selected_groups or []) if g in available]
    if not active_groups:
        active_groups = available
    state['selected_groups'] = active_groups

    efficiency_panel = create_efficiency_panel(ref_snap, target_snap)

    all_rets = store.get_retentions(ref_id, target_id)
    rets = {k: all_rets[k] for k in active_groups if k in all_rets}

    if not rets:
        radar_chart = html.Div(
            "No overlapping data for the selected metric groups.",
            className="vlm-card text-center py-5 px-4",
            style={'color': COLORS['text_muted']},
        )
        return html.Div(), radar_chart, efficiency_panel, state

    ref_rets = {k: 100.0 for k in rets}
    retentions_list = [ref_rets, rets]
    labels = [ref_snap['label'], target_snap['label']]

    num_groups = len(rets)
    view_badge = "Radar View" if num_groups >= 3 else f"Bar View · {num_groups} Task{'s' if num_groups != 1 else ''}"

    fig = create_capability_chart(retentions_list, labels)
    radar_chart = create_chart_card(
        title="Capability Retention",
        subtitle=f"Relative to Model A: {ref_snap['label']} (100%)",
        badge=view_badge,
        icon="bi-bullseye",
        figure=fig,
    )

    return html.Div(), radar_chart, efficiency_panel, state


@callback(
    Output('url', 'pathname', allow_duplicate=True),
    Input('compare-to-deepdive-btn', 'n_clicks'),
    prevent_initial_call=True,
)
def navigate_compare_to_deepdive(n_clicks):
    if not n_clicks:
        return dash.no_update
    return '/metrics'
