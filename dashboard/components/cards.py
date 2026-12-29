"""Summary statistic and efficiency comparison cards for the dashboard."""
import dash_bootstrap_components as dbc
from dash import html, dcc
from dashboard.styles import COLORS, CARD_STYLE
from dashboard.utils import truncate_label


def create_stat_card(title: str, value: str, subtitle: str = '', icon: str = '', color: str = None):
    """Create a single KPI stat card."""
    if color is None:
        color = COLORS.get('accent_blue', '#8ab4f8')

    return dbc.Card(
        dbc.CardBody([
            html.Div([
                html.I(className=f'{icon} me-2', style={'fontSize': '1.25rem', 'color': color}) if icon else None,
                html.Span(
                    title,
                    style={
                        'color': COLORS['text_secondary'],
                        'fontSize': '0.78rem',
                        'textTransform': 'uppercase',
                        'letterSpacing': '0.5px',
                        'fontWeight': '600',
                    },
                ),
            ], className='d-flex align-items-center mb-2'),
            html.H4(value, style={'color': color, 'fontWeight': '700', 'marginBottom': '4px', 'wordBreak': 'break-word'}),
            html.Small(subtitle, style={'color': COLORS.get('text_muted', '#6c757d')}) if subtitle else None,
        ]),
        style={**CARD_STYLE},
        className='h-100 vlm-card',
    )


def create_efficiency_card(
    label: str,
    ref_val_str: str,
    target_val_str: str,
    pct_change: float,
    is_better: bool,
    is_neutral: bool = False,
    ref_label: str = 'Reference',
    target_label: str = 'Target',
):
    """Create a card comparing an efficiency metric between two models."""
    if is_neutral or abs(pct_change) < 0.05:
        color = COLORS['text_secondary']
        badge_text = '● 0.0%'
    else:
        color = COLORS['improvement'] if is_better else COLORS['degradation']
        arrow = '↑' if pct_change > 0 else '↓'
        badge_text = f'{arrow} {abs(pct_change):.1f}%'

    return dbc.Card(
        dbc.CardBody([
            html.Div(
                label,
                style={
                    'color': COLORS['text_secondary'],
                    'fontSize': '0.76rem',
                    'textTransform': 'uppercase',
                    'letterSpacing': '0.5px',
                    'fontWeight': '600',
                    'marginBottom': '10px',
                },
            ),
            html.Div([
                html.Div([
                    html.Div(
                        truncate_label(ref_label, 18),
                        title=ref_label,
                        style={'color': COLORS['text_muted'], 'fontSize': '0.72rem', 'marginBottom': '2px'},
                    ),
                    html.Div(
                        ref_val_str,
                        style={'color': COLORS['text_primary'], 'fontWeight': '600', 'fontSize': '1.05rem'},
                    ),
                ], style={'flex': '1', 'minWidth': '0'}),
                html.Div(
                    '→',
                    style={'color': COLORS['text_muted'], 'fontSize': '1.1rem', 'padding': '0 8px'},
                    className='d-flex align-items-center',
                ),
                html.Div([
                    html.Div(
                        truncate_label(target_label, 18),
                        title=target_label,
                        style={'color': COLORS['text_muted'], 'fontSize': '0.72rem', 'marginBottom': '2px'},
                    ),
                    html.Div(
                        target_val_str,
                        style={'color': color, 'fontWeight': '600', 'fontSize': '1.05rem'},
                    ),
                ], style={'flex': '1', 'minWidth': '0'}),
            ], className='d-flex'),
            html.Div(
                badge_text,
                style={'color': color, 'fontSize': '0.84rem', 'fontWeight': '600', 'marginTop': '10px'},
            ),
        ]),
        style={**CARD_STYLE},
        className='h-100 vlm-card',
    )


def create_chart_card(
    title: str,
    figure,
    subtitle: str = '',
    badge: str = '',
    icon: str = '',
):
    """Wrap a Plotly figure in a card with a distinct header title and clear spacing."""
    title_row = html.Div([
        html.Div([
            html.Div([
                html.I(
                    className=f'{icon} me-2',
                    style={'color': COLORS['accent_blue'], 'fontSize': '1.1rem'},
                ) if icon else None,
                html.H5(title, className='vlm-chart-title mb-0'),
            ], className='d-flex align-items-center'),
            html.Small(
                subtitle,
                style={'color': COLORS['text_muted'], 'display': 'block', 'marginTop': '4px'},
            ) if subtitle else None,
        ], style={'minWidth': '0'}),
        dbc.Badge(
            badge,
            color='dark',
            className='border border-secondary ms-2 flex-shrink-0',
            style={'color': COLORS['text_secondary'], 'fontSize': '0.72rem', 'fontWeight': '600'},
        ) if badge else None,
    ], className='vlm-chart-header d-flex justify-content-between align-items-start gap-2')

    return html.Div(
        [
            title_row,
            html.Div(
                dcc.Graph(
                    figure=figure,
                    config={'responsive': True, 'displayModeBar': False},
                ),
                className='pt-1',
            ),
        ],
        className='vlm-card p-3 p-md-4 h-100',
    )
