"""Efficiency metrics comparison panel."""
import dash_bootstrap_components as dbc
from dashboard.components.cards import create_efficiency_card
from dashboard.utils import (
    format_size_mb,
    format_latency,
    format_throughput,
    format_ratio,
    format_params,
)


def create_efficiency_panel(ref_snap: dict, target_snap: dict):
    """Create a panel comparing efficiency metrics between any two snapshots."""
    r_eff = ref_snap.get('general_efficiency', {})
    t_eff = target_snap.get('general_efficiency', {})
    ref_label = ref_snap.get('label', 'Reference')
    target_label = target_snap.get('label', 'Target')

    metrics = [
        ('Model Size', 'model_size_mb', format_size_mb, 'lower'),
        ('GPU Memory', 'gpu_memory_mb', format_size_mb, 'lower'),
        ('Latency', 'inference_latency_ms', format_latency, 'lower'),
        ('Throughput', 'throughput_tokens_per_sec', format_throughput, 'higher'),
        ('Compression Ratio', 'compression_ratio', format_ratio, 'higher'),
        ('Parameters', 'parameter_count', format_params, 'lower'),
    ]

    cards = []
    for label, key, formatter, better in metrics:
        r_val = r_eff.get(key, 0) or 0
        t_val = t_eff.get(key, 0) or 0

        if r_val != 0:
            pct_change = ((t_val - r_val) / r_val) * 100.0
        else:
            pct_change = 0.0

        is_neutral = abs(pct_change) < 0.05
        if better == 'lower':
            is_better = t_val < r_val
        else:
            is_better = t_val > r_val

        cards.append(
            dbc.Col(
                create_efficiency_card(
                    label=label,
                    ref_val_str=formatter(r_val),
                    target_val_str=formatter(t_val),
                    pct_change=pct_change,
                    is_better=is_better,
                    is_neutral=is_neutral,
                    ref_label=ref_label,
                    target_label=target_label,
                ),
                md=4, sm=6, xs=12,
                className='mb-3',
            )
        )

    return dbc.Row(cards)
