"""Radar and auto-adaptive capability charts for holistic model comparison."""
import math
import plotly.graph_objects as go
from typing import Dict, List, Optional
from dashboard.styles import COLORS, CHART_LAYOUT, METRIC_LABELS, MODEL_COLORS
from dashboard.utils import group_display_name


def create_radar_chart(
    retentions_list: List[Dict[str, float]],
    labels: List[str],
    title: Optional[str] = None,
    axis_labels: Optional[Dict[str, str]] = None,
) -> go.Figure:
    """Create a radar chart comparing retention across metric groups."""
    categories = list(retentions_list[0].keys()) if retentions_list else []

    if axis_labels is not None:
        display_names = [axis_labels.get(c, c) for c in categories]
    else:
        display_names = [
            METRIC_LABELS.get(c, group_display_name(c))
            for c in categories
        ]

    fig = go.Figure()
    max_val = 100.0

    for i, (retentions, label) in enumerate(zip(retentions_list, labels)):
        r_values = [retentions.get(cat, 0) for cat in categories]
        if r_values:
            max_val = max(max_val, max(r_values))
        r_values_closed = r_values + [r_values[0]] if r_values else []
        theta_closed = display_names + [display_names[0]] if display_names else []

        color = MODEL_COLORS[i % len(MODEL_COLORS)]

        fig.add_trace(go.Scatterpolar(
            r=r_values_closed,
            theta=theta_closed,
            name=label,
            line=dict(color=color, width=2.5),
            fill='toself',
            fillcolor=f'rgba({_hex_to_rgb(color)}, 0.12)',
            hovertemplate='%{theta}: %{r:.1f}%<extra>' + label + '</extra>',
        ))

    r_max = max(120, int(math.ceil((max_val + 10) / 10.0) * 10))

    layout_kwargs = {
        **CHART_LAYOUT,
        'margin': dict(l=50, r=50, t=95 if title else 55, b=40),
        'polar': dict(
            bgcolor=COLORS['chart_bg'],
            radialaxis=dict(
                visible=True,
                range=[0, r_max],
                ticksuffix='%',
                gridcolor=COLORS['grid_color'],
                linecolor=COLORS['grid_color'],
                tickfont=dict(size=10, color=COLORS.get('text_muted', '#6c757d')),
            ),
            angularaxis=dict(
                gridcolor=COLORS['grid_color'],
                linecolor=COLORS['grid_color'],
                tickfont=dict(size=12, color=COLORS['text_secondary']),
            ),
        ),
        'showlegend': True,
        'legend': dict(
            orientation='h',
            yanchor='bottom',
            y=1.06,
            xanchor='center',
            x=0.5,
            bgcolor='rgba(0,0,0,0)',
            font=dict(size=11),
        ),
    }
    if title:
        layout_kwargs['title'] = dict(text=title, font=dict(size=15), x=0.02, y=0.96, pad=dict(b=18))

    fig.update_layout(**layout_kwargs)

    return fig


def create_capability_chart(
    retentions_list: List[Dict[str, float]],
    labels: List[str],
    title: Optional[str] = None,
    axis_labels: Optional[Dict[str, str]] = None,
) -> go.Figure:
    """Auto-select Radar (3+ groups) or Horizontal Grouped Bar (1–2 groups)."""
    categories = list(retentions_list[0].keys()) if retentions_list else []

    if len(categories) >= 3:
        return create_radar_chart(retentions_list, labels, title=title, axis_labels=axis_labels)

    if axis_labels is not None:
        display_names = [axis_labels.get(c, c) for c in categories]
    else:
        display_names = [
            METRIC_LABELS.get(c, group_display_name(c))
            for c in categories
        ]

    fig = go.Figure()
    max_val = 100.0

    for i, (retentions, label) in enumerate(zip(retentions_list, labels)):
        vals = [retentions.get(cat, 0) for cat in categories]
        if vals:
            max_val = max(max_val, max(vals))

        fig.add_trace(go.Bar(
            y=display_names,
            x=vals,
            name=label,
            orientation='h',
            marker_color=MODEL_COLORS[i % len(MODEL_COLORS)],
            text=[f"{v:.1f}%" for v in vals],
            textposition='auto',
            hovertemplate='%{y}: %{x:.1f}%<extra>' + label + '</extra>',
        ))

    fig.add_vline(
        x=100,
        line_dash='dash',
        line_color=COLORS['text_muted'],
        annotation_text='100% (Ref)',
        annotation_position='top',
        annotation_font_color=COLORS['text_muted'],
    )

    x_max = max(120, int(math.ceil((max_val + 15) / 10.0) * 10))
    task_word = 'Task' if len(categories) == 1 else 'Tasks'

    bar_layout = {
        **CHART_LAYOUT,
        'barmode': 'group',
        'margin': dict(l=120, r=40, t=95 if title else 55, b=50),
        'xaxis': dict(
            title='Retention (%)',
            range=[0, x_max],
            gridcolor=COLORS['grid_color'],
        ),
        'yaxis': dict(autorange='reversed', gridcolor=COLORS['grid_color']),
        'showlegend': True,
        'legend': dict(
            orientation='h',
            yanchor='bottom',
            y=1.06,
            xanchor='center',
            x=0.5,
            bgcolor='rgba(0,0,0,0)',
            font=dict(size=11),
        ),
    }
    if title:
        bar_layout['title'] = dict(
            text=f"{title} (Bar View — {len(categories)} {task_word})",
            font=dict(size=15),
            x=0.02,
            y=0.96,
            pad=dict(b=18),
        )

    fig.update_layout(**bar_layout)

    return fig


def _hex_to_rgb(hex_color: str) -> str:
    """Convert '#RRGGBB' to 'R, G, B' string for rgba()."""
    hex_color = hex_color.lstrip('#')
    r, g, b = int(hex_color[:2], 16), int(hex_color[2:4], 16), int(hex_color[4:6], 16)
    return f'{r}, {g}, {b}'
