"""VLM-Compress-Bench Dashboard Application.

Launch with: python -m dashboard.app
"""
import sys
from pathlib import Path

# Ensure project root is on path
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import dash
from dash import html, dcc, Input, Output, State, callback

from dashboard.styles import DBC_THEME, COLORS
from dashboard.components.navbar import create_navbar
from dashboard.data_bridge import store

# Load data on startup before importing pages so callbacks register cleanly
store.load_defaults()

# Import page layouts & callbacks
from dashboard.pages import overview, comparison, deep_dive, manager

# Initialize Dash app
app = dash.Dash(
    __name__,
    external_stylesheets=[
        DBC_THEME,
        'https://cdn.jsdelivr.net/npm/bootstrap-icons@1.11.0/font/bootstrap-icons.css',
        'https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap',
    ],
    suppress_callback_exceptions=True,
    title='VLM-Compress-Bench',
    update_title='Loading...',
)

server = app.server  # For deployment

# App layout
app.layout = html.Div([
    dcc.Location(id='url', refresh=False),
    dcc.Store(id='app-state-store', storage_type='session', data={}),
    create_navbar(),
    html.Div(id='page-content', style={'minHeight': '82vh', 'paddingBottom': '3rem'}),
], style={
    'backgroundColor': COLORS['background'],
    'minHeight': '100vh',
    'fontFamily': 'Inter, system-ui, sans-serif',
})


# Page routing (passes session state cleanly into each page layout)
@callback(
    Output('page-content', 'children'),
    Input('url', 'pathname'),
    State('app-state-store', 'data'),
)
def display_page(pathname, state):
    state = state or {}
    if pathname == '/compare':
        return comparison.layout(state)
    elif pathname == '/metrics':
        return deep_dive.layout(state)
    elif pathname == '/snapshots':
        return manager.layout(state)
    else:
        return overview.layout(state)


# Responsive navbar toggle
@callback(
    Output('navbar-collapse', 'is_open'),
    Input('navbar-toggler', 'n_clicks'),
    State('navbar-collapse', 'is_open'),
    prevent_initial_call=True,
)
def toggle_navbar(n_clicks, is_open):
    if n_clicks:
        return not is_open
    return is_open


# Keep navbar model count badge in sync when route changes
@callback(
    Output('navbar-model-count', 'children'),
    Input('url', 'pathname'),
)
def update_navbar_count(_pathname):
    count = len(store.all_snapshots)
    return str(count)


if __name__ == '__main__':
    app.run(debug=True, port=8050)
