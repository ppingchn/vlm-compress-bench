"""Bar chart components for metric comparisons."""
import math
import plotly.graph_objects as go
from typing import Dict, List, Optional
import pandas as pd

from dashboard.styles import COLORS, CHART_LAYOUT, METRIC_LABELS, MODEL_COLORS
from dashboard.utils import format_delta, format_score, group_display_name


def create_group_comparison_bars(
    comparison_df: pd.DataFrame,
    group_name: str,
    ref_label: str,
    target_label: str,
    title: Optional[str] = None,
) -> go.Figure:
    """Create a grouped horizontal bar chart for sub-metrics in a group.

    Args:
        comparison_df: DataFrame from SnapshotStore.get_comparison_dataframe().
            Columns: metric, baseline, compressed, delta, retention_pct,
            normalized, is_inverted.
        group_name: Name of the metric group.
        ref_label: Label for the reference model (Model A).
        target_label: Label for the target model (Model B).
    """
    fig = go.Figure()

    metrics = comparison_df['metric'].tolist()
    display_metrics = [METRIC_LABELS.get(m, m.replace('_', ' ').title()) for m in metrics]

    ref_vals = comparison_df['baseline'].tolist()
    target_vals = comparison_df['compressed'].tolist()
    deltas = comparison_df['delta'].tolist()

    fig.add_trace(go.Bar(
        y=display_metrics,
        x=ref_vals,
        name=ref_label,
        orientation='h',
        marker_color=MODEL_COLORS[0],
        text=[format_score(v) for v in ref_vals],
        textposition='auto',
        hovertemplate='%{y}: %{x:.1f}<extra>' + ref_label + '</extra>',
    ))

    fig.add_trace(go.Bar(
        y=display_metrics,
        x=target_vals,
        name=target_label,
        orientation='h',
        marker_color=MODEL_COLORS[1],
        text=[format_score(v) for v in target_vals],
        textposition='auto',
        hovertemplate='%{y}: %{x:.1f}<extra>' + target_label + '</extra>',
    ))

    max_overall = max(
        [abs(v) for v in ref_vals + target_vals if v is not None and not pd.isna(v)] or [10.0]
    )

    # Add concise delta annotations
    for i, (r_val, t_val, d) in enumerate(zip(ref_vals, target_vals, deltas)):
        if r_val is None or t_val is None or pd.isna(r_val) or pd.isna(t_val):
            continue

        is_better = d > 0.005
        is_worse = d < -0.005
        color = COLORS['improvement'] if is_better else (
            COLORS['degradation'] if is_worse else COLORS['text_muted']
        )
        text = format_delta(d)
        max_val = max(abs(r_val), abs(t_val))

        fig.add_annotation(
            y=display_metrics[i],
            x=max_val + (0.03 * max_overall),
            text=text,
            showarrow=False,
            font=dict(color=color, size=11, family='Inter, system-ui, sans-serif'),
            xanchor='left',
        )

    height = max(300, 62 * len(display_metrics) + 100)

    layout_kwargs = {
        **CHART_LAYOUT,
        'barmode': 'group',
        'height': height,
        'margin': dict(l=140, r=70, t=95 if title else 55, b=45),
        'yaxis': dict(autorange='reversed'),
        'xaxis': dict(
            range=[0, max_overall * 1.18],
            gridcolor=COLORS['grid_color'],
        ),
        'legend': dict(
            orientation='h',
            yanchor='bottom',
            y=1.06,
            xanchor='right',
            x=1,
            bgcolor='rgba(0,0,0,0)',
            font=dict(size=11),
        ),
    }
    if title:
        layout_kwargs['title'] = dict(text=title, font=dict(size=15), x=0.02, y=0.95, pad=dict(b=18))

    fig.update_layout(**layout_kwargs)

    return fig


def create_overview_bars(
    retentions_list: List[Dict[str, float]],
    labels_list: List[str],
    title: Optional[str] = None,
) -> go.Figure:
    """Create vertical bar chart for group retentions across models.

    Categories are derived dynamically from the provided retentions dicts.
    """
    fig = go.Figure()

    categories = list(retentions_list[0].keys()) if retentions_list else []
    display_names = [group_display_name(c) for c in categories]

    all_vals = []
    for i, (retentions, label) in enumerate(zip(retentions_list, labels_list)):
        vals = [retentions.get(cat, 0) for cat in categories]
        all_vals.extend(vals)

        fig.add_trace(go.Bar(
            x=display_names,
            y=vals,
            name=label,
            marker_color=MODEL_COLORS[i % len(MODEL_COLORS)],
            hovertemplate='%{x}: %{y:.1f}%<extra>' + label + '</extra>',
        ))

    # Add 100% reference line
    fig.add_hline(
        y=100,
        line_dash='dash',
        line_color=COLORS['text_muted'],
        annotation_text='100% (Baseline)',
        annotation_position='top right',
        annotation_font_color=COLORS['text_muted'],
    )

    y_max = max(all_vals) if all_vals else 110
    y_upper = min(max(120, int(math.ceil((y_max + 12) / 10.0) * 10)), 210)

    overview_layout = {
        **CHART_LAYOUT,
        'barmode': 'group',
        'margin': dict(l=55, r=30, t=95 if title else 55, b=55),
        'yaxis': dict(
            title='Retention (%)',
            range=[0, y_upper],
            gridcolor=COLORS['grid_color'],
        ),
        'xaxis': dict(gridcolor=COLORS['grid_color']),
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
        overview_layout['title'] = dict(text=title, font=dict(size=15), x=0.02, y=0.96, pad=dict(b=18))

    fig.update_layout(**overview_layout)

    return fig
