"""Overview page — at-a-glance summary of all loaded snapshots."""
import dash
import dash_bootstrap_components as dbc
from dash import html, dcc, callback, Input, Output, State, ALL
from dashboard.data_bridge import store
from dashboard.components.cards import create_stat_card, create_chart_card
from dashboard.components.radar import create_capability_chart
from dashboard.components.bar_charts import create_overview_bars
from dashboard.styles import COLORS, CARD_STYLE
from dashboard.utils import (
    format_ratio,
    format_pct,
    format_size_mb,
    group_display_name,
    truncate_label,
)


def layout(state=None):
    state = state or {}
    snapshots = store.all_snapshots
    if not snapshots:
        return dbc.Container([
            dbc.Alert([
                html.H5("No snapshots loaded yet", className="alert-heading"),
                html.P("Upload a baseline and at least one compressed model snapshot to explore benchmarks."),
                dbc.Button("Go to Snapshot Manager", href="/snapshots", color="primary", size="sm"),
            ], color="info", className="mt-4"),
        ], fluid=True)

    baseline = store.baseline
    compressed = store.compressed_snapshots
    num_models = len(snapshots)
    baseline_name = truncate_label(baseline['label'], 22) if baseline else "None"

    best_ratio = "N/A"
    avg_retention = "N/A"
    if compressed and baseline:
        ratios = [
            snap.get('general_efficiency', {}).get('compression_ratio', 0)
            for snap in compressed
        ]
        valid_ratios = [r for r in ratios if r is not None and r > 0]
        if valid_ratios:
            best_ratio = format_ratio(max(valid_ratios))

        all_rets = []
        for c in compressed:
            rets = store.get_retentions(baseline['snapshot_id'], c['snapshot_id'])
            all_rets.extend(rets.values())
        if all_rets:
            avg_retention = format_pct(sum(all_rets) / len(all_rets))

    # Header row with quick CTAs
    header = dbc.Row([
        dbc.Col([
            html.H3("Overview", className="text-white fw-bold mb-1"),
            html.P(
                "At-a-glance capability retention and compression trade-offs across loaded models.",
                className="vlm-page-subtitle",
            ),
        ], md=8, className="mb-2 mb-md-0"),
        dbc.Col([
            dbc.Button(
                [html.I(className="bi bi-sliders me-1"), "Compare Models"],
                href="/compare",
                color="primary",
                size="sm",
                className="me-2",
            ),
            dbc.Button(
                [html.I(className="bi bi-upload me-1"), "Manage Snapshots"],
                href="/snapshots",
                color="outline-secondary",
                size="sm",
            ),
        ], md=4, className="d-flex justify-content-md-end align-items-center"),
    ], className="mt-2 mb-4")

    # KPI cards
    cards_row = dbc.Row([
        dbc.Col(create_stat_card(
            "Models Loaded", str(num_models),
            subtitle=f"{len(compressed)} compressed",
            icon="bi-collection", color=COLORS['accent_blue'],
        ), md=3, sm=6, className="mb-3"),
        dbc.Col(create_stat_card(
            "Baseline Model", baseline_name,
            subtitle="100% reference",
            icon="bi-star", color=COLORS['accent_purple'],
        ), md=3, sm=6, className="mb-3"),
        dbc.Col(create_stat_card(
            "Best Compression", best_ratio,
            subtitle="Max size reduction",
            icon="bi-arrows-angle-contract", color=COLORS['accent_cyan'],
        ), md=3, sm=6, className="mb-3"),
        dbc.Col(create_stat_card(
            "Avg Retention", avg_retention,
            subtitle="Across active tasks",
            icon="bi-speedometer", color=COLORS['improvement'],
        ), md=3, sm=6, className="mb-3"),
    ])

    # Dynamic metric group filter
    available_groups = store.get_available_metric_groups()
    group_options = [{'label': group_display_name(g), 'value': g} for g in available_groups]
    saved_groups = state.get('selected_groups')
    if saved_groups:
        default_groups = [g for g in saved_groups if g in available_groups] or available_groups
    else:
        default_groups = available_groups

    filter_bar = dbc.Card(
        dbc.CardBody([
            dbc.Row([
                dbc.Col([
                    html.Label("Visible Task Groups", className="vlm-control-label"),
                    dcc.Dropdown(
                        id='overview-groups-dropdown',
                        options=group_options,
                        value=default_groups,
                        multi=True,
                        placeholder="Select 1–2 tasks for bar view, or 3+ for radar…",
                    ),
                ], md=9, sm=12, className="mb-2 mb-md-0"),
                dbc.Col([
                    dbc.Button(
                        [html.I(className="bi bi-arrow-counterclockwise me-1"), "Reset All"],
                        id='overview-reset-groups-btn',
                        color="outline-secondary",
                        size="sm",
                        className="w-100",
                    ),
                ], md=3, sm=12, className="d-flex align-items-end"),
            ]),
            html.Small(
                "Tip: Select 3 or more task groups for a radar chart, or 1–2 groups to automatically switch to a bar chart.",
                style={'color': COLORS['text_muted'], 'display': 'block', 'marginTop': '8px'},
            ),
        ], className="py-3"),
        style={**CARD_STYLE, 'padding': '4px'},
        className="mb-4 vlm-card",
    )

    # Quick-compare cards for compressed models
    quick_cards = []
    if baseline and compressed:
        for c in compressed:
            sid = c['snapshot_id']
            eff = c.get('general_efficiency', {})
            rets = store.get_retentions(baseline['snapshot_id'], sid)
            model_avg = sum(rets.values()) / len(rets) if rets else 0.0
            ratio_str = format_ratio(eff.get('compression_ratio', 1.0))
            size_str = format_size_mb(eff.get('model_size_mb'))
            info = c.get('model_info', {})

            quick_cards.append(dbc.Col(
                dbc.Card(
                    dbc.CardBody([
                        html.Div([
                            html.Span(c['label'], className="fw-semibold text-white"),
                            dbc.Badge(
                                (info.get('compression_method') or info.get('precision') or 'Compressed').upper(),
                                color="info",
                                pill=True,
                                style={'fontSize': '0.68rem'},
                            ),
                        ], className="d-flex justify-content-between align-items-start gap-2 mb-2"),
                        dbc.Row([
                            dbc.Col([
                                html.Div("Size", style={'color': COLORS['text_muted'], 'fontSize': '0.72rem'}),
                                html.Div(size_str, style={'color': COLORS['text_primary'], 'fontWeight': '600'}),
                            ], xs=4),
                            dbc.Col([
                                html.Div("Ratio", style={'color': COLORS['text_muted'], 'fontSize': '0.72rem'}),
                                html.Div(ratio_str, style={'color': COLORS['accent_cyan'], 'fontWeight': '600'}),
                            ], xs=4),
                            dbc.Col([
                                html.Div("Avg Ret.", style={'color': COLORS['text_muted'], 'fontSize': '0.72rem'}),
                                html.Div(format_pct(model_avg), style={'color': COLORS['improvement'], 'fontWeight': '600'}),
                            ], xs=4),
                        ], className="mb-3"),
                        dbc.Button(
                            ["Compare vs. Baseline ", html.I(className="bi bi-arrow-right ms-1")],
                            id={'type': 'overview-compare-btn', 'index': sid},
                            color="outline-primary",
                            size="sm",
                            className="w-100",
                        ),
                    ]),
                    style={**CARD_STYLE},
                    className="h-100 vlm-card vlm-card-interactive",
                ),
                lg=4, md=6, sm=12, className="mb-3",
            ))

    quick_section = html.Div([
        html.H5("Quick Compare", className="text-white fw-semibold mt-2 mb-3"),
        dbc.Row(quick_cards),
    ]) if quick_cards else html.Div()

    return dbc.Container([
        header,
        cards_row,
        filter_bar,
        dbc.Row([
            dbc.Col(
                html.Div(id='overview-capability-chart', className="h-100"),
                lg=6, md=12, className="mb-4",
            ),
            dbc.Col(
                html.Div(id='overview-bars-chart', className="h-100"),
                lg=6, md=12, className="mb-4",
            ),
        ]),
        quick_section,
    ], fluid=True)


@callback(
    Output('overview-groups-dropdown', 'value'),
    Input('overview-reset-groups-btn', 'n_clicks'),
    prevent_initial_call=True,
)
def reset_overview_groups(n_clicks):
    if not n_clicks:
        return dash.no_update
    return store.get_available_metric_groups()


@callback(
    Output('overview-capability-chart', 'children'),
    Output('overview-bars-chart', 'children'),
    Output('app-state-store', 'data', allow_duplicate=True),
    Input('overview-groups-dropdown', 'value'),
    State('app-state-store', 'data'),
    prevent_initial_call='initial_duplicate',
)
def update_overview_charts(selected_groups, state):
    state = dict(state or {})
    baseline = store.baseline
    compressed = store.compressed_snapshots

    if not baseline or not compressed:
        msg = html.Div(
            dbc.Alert(
                "Load at least one baseline and one compressed model to visualize retention.",
                color="secondary",
                className="mb-0",
            ),
            className="vlm-card p-4",
        )
        return msg, msg, state

    available = store.get_available_metric_groups()
    active_groups = [g for g in (selected_groups or []) if g in available]
    if not active_groups:
        active_groups = available

    state['selected_groups'] = active_groups

    labels = [baseline['label']]
    retentions_list = [{g: 100.0 for g in active_groups}]

    for c in compressed:
        full_rets = store.get_retentions(baseline['snapshot_id'], c['snapshot_id'])
        filtered = {g: full_rets[g] for g in active_groups if g in full_rets}
        if filtered:
            labels.append(c['label'])
            retentions_list.append(filtered)

    # Align baseline dict to groups that have data
    if len(retentions_list) > 1:
        common_groups = [g for g in active_groups if g in retentions_list[1]]
        retentions_list[0] = {g: 100.0 for g in common_groups}
        for i in range(1, len(retentions_list)):
            retentions_list[i] = {g: retentions_list[i].get(g, 0.0) for g in common_groups}

    num_groups = len(retentions_list[0]) if retentions_list else 0
    view_badge = "Radar View" if num_groups >= 3 else f"Bar View · {num_groups} Task{'s' if num_groups != 1 else ''}"

    cap_fig = create_capability_chart(retentions_list, labels)
    bars_fig = create_overview_bars(retentions_list, labels)

    return (
        create_chart_card(
            title="Capability Retention",
            subtitle="Primary metric retention relative to baseline (100%)",
            badge=view_badge,
            icon="bi-bullseye",
            figure=cap_fig,
        ),
        create_chart_card(
            title="Retention by Task Group",
            subtitle="Side-by-side retention across selected benchmark groups",
            icon="bi-bar-chart-fill",
            figure=bars_fig,
        ),
        state,
    )


@callback(
    Output('app-state-store', 'data', allow_duplicate=True),
    Output('url', 'pathname', allow_duplicate=True),
    Input({'type': 'overview-compare-btn', 'index': ALL}, 'n_clicks'),
    State('app-state-store', 'data'),
    prevent_initial_call=True,
)
def overview_quick_compare(n_clicks_list, state):
    if not n_clicks_list or not any(n_clicks_list):
        return dash.no_update, dash.no_update
    triggered = dash.ctx.triggered_id
    if not isinstance(triggered, dict) or 'index' not in triggered:
        return dash.no_update, dash.no_update

    state = dict(state or {})
    baseline = store.baseline
    if baseline:
        state['ref_id'] = baseline['snapshot_id']
    state['target_id'] = triggered['index']
    return state, '/compare'
