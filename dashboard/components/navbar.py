"""Top navigation bar for the VLM-Compress-Bench dashboard."""
import dash_bootstrap_components as dbc
from dash import html
from dashboard.styles import COLORS


def create_navbar():
    """Create the top navigation bar."""
    return dbc.Navbar(
        dbc.Container([
            dbc.NavbarBrand(
                [
                    html.I(className='bi bi-gpu-card me-2', style={'color': COLORS['accent_blue']}),
                    'VLM-Compress-Bench',
                ],
                href='/',
                className='fw-bold d-flex align-items-center',
                style={'fontSize': '1.15rem', 'letterSpacing': '-0.01em'},
            ),
            dbc.NavbarToggler(id='navbar-toggler', n_clicks=0),
            dbc.Collapse(
                dbc.Nav([
                    dbc.NavItem(dbc.NavLink([
                        html.I(className='bi bi-grid-1x2 me-1'),
                        'Overview',
                    ], href='/', active='exact')),
                    dbc.NavItem(dbc.NavLink([
                        html.I(className='bi bi-sliders me-1'),
                        'Compare',
                    ], href='/compare', active='exact')),
                    dbc.NavItem(dbc.NavLink([
                        html.I(className='bi bi-bar-chart-line me-1'),
                        'Deep Dive',
                    ], href='/metrics', active='exact')),
                    dbc.NavItem(dbc.NavLink([
                        html.I(className='bi bi-layers me-1'),
                        'Snapshots',
                        dbc.Badge(
                            '0',
                            id='navbar-model-count',
                            color='secondary',
                            pill=True,
                            className='ms-2',
                            style={'fontSize': '0.7rem'},
                        ),
                    ], href='/snapshots', active='exact')),
                ], className='ms-auto align-items-lg-center', navbar=True),
                id='navbar-collapse',
                is_open=False,
                navbar=True,
            ),
        ], fluid=True),
        color='dark',
        dark=True,
        sticky='top',
        className='mb-3',
        style={
            'backgroundColor': '#13161f',
            'borderBottom': f"1px solid {COLORS['card_border']}",
        },
    )
