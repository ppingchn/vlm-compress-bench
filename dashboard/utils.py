"""Centralized human-readable formatting helpers for the dashboard."""
from typing import Any
from dashboard.styles import METRIC_GROUP_LABELS


def format_score(val: Any) -> str:
    """Format a metric score concisely (max 1 decimal, or 2 if |val| < 1)."""
    if val is None:
        return "—"
    if isinstance(val, bool):
        return str(val)
    if isinstance(val, (int, float)):
        if val == 0:
            return "0"
        if abs(val) < 1:
            formatted = f"{val:.2f}".rstrip('0').rstrip('.')
            return formatted or "0"
        rounded = round(float(val), 1)
        if rounded == int(rounded):
            return f"{int(rounded):,}"
        return f"{rounded:,.1f}"
    return str(val)


def format_pct(val: float) -> str:
    """Format a percentage with 1 decimal place."""
    if val is None:
        return "—"
    return f"{float(val):.1f}%"


def format_delta(val: float) -> str:
    """Format a signed delta concisely (1 decimal, or 2 if small non-zero)."""
    if val is None:
        return "—"
    v = float(val)
    if abs(v) < 0.005:
        return "0.0"
    if abs(v) < 0.1:
        return f"{v:+.2f}"
    return f"{v:+.1f}"


def format_size_mb(val: float) -> str:
    """Format memory/model size in MB, auto-scaling to GB at >= 1024 MB."""
    if val is None:
        return "—"
    v = float(val)
    if v >= 1024:
        return f"{v / 1024:.1f} GB"
    return f"{v:.0f} MB"


def format_params(val: float) -> str:
    """Format parameter count in B or M."""
    if val is None:
        return "—"
    v = float(val)
    if v >= 1e9:
        return f"{v / 1e9:.1f}B"
    if v >= 1e6:
        return f"{v / 1e6:.0f}M"
    return f"{v:,.0f}"


def format_ratio(val: float) -> str:
    """Format compression ratio with 1 decimal place."""
    if val is None:
        return "—"
    return f"{float(val):.1f}×"


def format_latency(val: float) -> str:
    """Format latency in ms (integer when >= 100 ms)."""
    if val is None:
        return "—"
    v = float(val)
    if v >= 100:
        return f"{v:.0f} ms"
    return f"{v:.1f} ms"


def format_throughput(val: float) -> str:
    """Format throughput in tokens per second."""
    if val is None:
        return "—"
    return f"{float(val):.1f} tok/s"


def group_display_name(group_key: str) -> str:
    """Return a friendly display name for any metric group key."""
    return METRIC_GROUP_LABELS.get(group_key, group_key.replace('_', ' ').title())


def truncate_label(text: str, max_len: int = 24) -> str:
    """Truncate long model labels cleanly for compact cards."""
    if not text:
        return ""
    if len(text) <= max_len:
        return text
    return text[: max_len - 1].rstrip() + "…"
