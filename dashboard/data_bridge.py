"""Data bridge between benchmarker APIs and Dash dashboard.

Provides cached data access, DataFrame conversions, and Dash-friendly
data transformations.
"""
import sys
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import pandas as pd

# Add project root to path so we can import benchmarker
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from benchmarker.snapshot import load_snapshot, load_snapshots, compare_snapshots
from benchmarker.normalization import (
    compute_group_retentions,
    compute_all_deltas,
    compute_retention,
    compute_delta,
    normalize_delta,
    PRIMARY_METRICS,
    INVERTED_METRICS,
)
from benchmarker.schema import validate_snapshot, create_empty_snapshot

# Default directories
BASELINES_DIR = _PROJECT_ROOT / 'baselines'
SNAPSHOTS_DIR = _PROJECT_ROOT / 'snapshots'

# Non-score keys to skip
_NON_SCORE_KEYS = {'dataset', 'num_samples'}


class SnapshotStore:
    """Manages loading and caching of snapshots for the dashboard."""

    def __init__(self):
        self._snapshots: Dict[str, dict] = {}  # snapshot_id -> snapshot
        self._baseline_id: Optional[str] = None

    def load_defaults(self) -> None:
        """Load all snapshots from baselines/ and snapshots/ directories."""
        for directory in [BASELINES_DIR, SNAPSHOTS_DIR]:
            if directory.is_dir():
                for snap in load_snapshots(str(directory)):
                    sid = snap['snapshot_id']
                    self._snapshots[sid] = snap
                    if snap['model_info'].get('is_baseline'):
                        self._baseline_id = sid

    def add_snapshot(self, snap: dict) -> str:
        """Add a snapshot to the store. Returns snapshot_id."""
        validate_snapshot(snap)
        sid = snap['snapshot_id']
        self._snapshots[sid] = snap
        if snap['model_info'].get('is_baseline'):
            self._baseline_id = sid
        return sid

    @property
    def baseline(self) -> Optional[dict]:
        if self._baseline_id:
            return self._snapshots.get(self._baseline_id)
        return None

    @property
    def all_snapshots(self) -> List[dict]:
        return list(self._snapshots.values())

    @property
    def compressed_snapshots(self) -> List[dict]:
        return [s for s in self._snapshots.values() if not s['model_info'].get('is_baseline')]

    def get_snapshot(self, snapshot_id: str) -> Optional[dict]:
        return self._snapshots.get(snapshot_id)

    def get_dropdown_options(self) -> List[dict]:
        """Return options for Dash dropdown components."""
        return [
            {'label': s['label'], 'value': s['snapshot_id']}
            for s in self._snapshots.values()
        ]

    def get_baseline_options(self) -> List[dict]:
        return [
            {'label': s['label'], 'value': s['snapshot_id']}
            for s in self._snapshots.values()
            if s['model_info'].get('is_baseline')
        ]

    def get_compressed_options(self) -> List[dict]:
        return [
            {'label': s['label'], 'value': s['snapshot_id']}
            for s in self._snapshots.values()
            if not s['model_info'].get('is_baseline')
        ]

    def get_model_options(self) -> List[dict]:
        """Return dropdown options for all snapshots, baselines first, with role tags."""
        ordered = sorted(
            self._snapshots.values(),
            key=lambda s: (0 if s['model_info'].get('is_baseline') else 1, s.get('label', '')),
        )
        return [
            {
                'label': f"{s['label']} [{'Baseline' if s['model_info'].get('is_baseline') else 'Compressed'}]",
                'value': s['snapshot_id'],
            }
            for s in ordered
        ]

    def get_available_metric_groups(self, snapshot_ids: Optional[List[str]] = None) -> List[str]:
        """Return ordered list of metric group keys across the given (or all) snapshots.

        Preserves PRIMARY_METRICS order first, then appends any additional custom
        groups sorted alphabetically.
        """
        if snapshot_ids:
            snaps = [self._snapshots[sid] for sid in snapshot_ids if sid in self._snapshots]
        else:
            snaps = list(self._snapshots.values())

        if not snaps:
            return list(PRIMARY_METRICS.keys())

        if snapshot_ids and len(snaps) > 1:
            # Intersection when comparing specific models
            common = set(snaps[0].get('metrics', {}).keys())
            for s in snaps[1:]:
                common &= set(s.get('metrics', {}).keys())
            found = common
        else:
            found = set()
            for s in snaps:
                found.update(s.get('metrics', {}).keys())

        ordered = [g for g in PRIMARY_METRICS if g in found]
        extras = sorted(g for g in found if g not in PRIMARY_METRICS)
        return ordered + extras

    def get_sample_snapshot_template(self) -> dict:
        """Return a valid sample snapshot JSON template for user downloads."""
        tpl = create_empty_snapshot()
        tpl['label'] = 'My-Model-INT4 (Example)'
        tpl['notes'] = 'Replace these placeholder values with your evaluation results.'
        tpl['model_info']['model_name'] = 'My-VLM-7B'
        tpl['model_info']['precision'] = 'int4'
        tpl['model_info']['compression_method'] = 'AWQ'
        tpl['model_info']['is_baseline'] = False
        return tpl

    def compare(self, baseline_id: str, compressed_id: str) -> dict:
        baseline = self._snapshots[baseline_id]
        compressed = self._snapshots[compressed_id]
        return compare_snapshots(baseline, compressed)

    def get_retentions(self, baseline_id: str, compressed_id: str) -> Dict[str, float]:
        baseline = self._snapshots[baseline_id]
        compressed = self._snapshots[compressed_id]
        return compute_group_retentions(baseline['metrics'], compressed['metrics'])

    def get_metric_retentions(
        self,
        baseline_id: str,
        compressed_id: str,
        metric_key: str,
    ) -> Dict[str, float]:
        """Compute retention for a specific sub-metric across all groups.

        For each metric group that contains *metric_key*, compute the
        retention of that metric.  Groups that lack the key are skipped.

        Args:
            baseline_id: Snapshot ID of the baseline model.
            compressed_id: Snapshot ID of the compressed model.
            metric_key: The sub-metric name (e.g. ``'accuracy'``).

        Returns:
            Dict mapping group name -> retention percentage.
        """
        baseline = self._snapshots[baseline_id]
        compressed = self._snapshots[compressed_id]
        b_metrics = baseline['metrics']
        c_metrics = compressed['metrics']

        retentions: Dict[str, float] = {}
        for group_name in b_metrics:
            b_val = b_metrics[group_name].get(metric_key)
            c_val = c_metrics.get(group_name, {}).get(metric_key)
            if b_val is None or c_val is None:
                continue
            retentions[group_name] = compute_retention(b_val, c_val, metric_key)
        return retentions

    def get_all_metric_keys(self) -> List[str]:
        """Return a sorted list of unique sub-metric keys across all groups."""
        keys: set = set()
        for snap in self._snapshots.values():
            for group_data in snap['metrics'].values():
                for k in group_data:
                    if k not in _NON_SCORE_KEYS:
                        keys.add(k)
        return sorted(keys)

    def get_all_deltas(self, baseline_id: str, compressed_id: str) -> Dict[str, Dict[str, float]]:
        baseline = self._snapshots[baseline_id]
        compressed = self._snapshots[compressed_id]
        return compute_all_deltas(baseline['metrics'], compressed['metrics'])

    def get_metrics_dataframe(self, snapshot_id: str, group: str) -> pd.DataFrame:
        """Get a DataFrame of metrics for a specific group."""
        snap = self._snapshots[snapshot_id]
        group_data = snap['metrics'].get(group, {})
        rows = []
        for key, val in group_data.items():
            if key in _NON_SCORE_KEYS or val is None:
                continue
            rows.append({'metric': key, 'value': val})
        return pd.DataFrame(rows)

    def get_comparison_dataframe(
        self, baseline_id: str, compressed_id: str, group: str
    ) -> pd.DataFrame:
        """Get a comparison DataFrame for a metric group."""
        baseline = self._snapshots[baseline_id]
        compressed = self._snapshots[compressed_id]
        b_group = baseline['metrics'].get(group, {})
        c_group = compressed['metrics'].get(group, {})

        rows = []
        for key in b_group:
            if key in _NON_SCORE_KEYS:
                continue
            b_val = b_group.get(key)
            c_val = c_group.get(key)
            if b_val is None or c_val is None:
                continue
            delta = compute_delta(b_val, c_val, key)
            retention = compute_retention(b_val, c_val, key)
            norm = normalize_delta(delta, b_val, key)
            rows.append({
                'metric': key,
                'baseline': b_val,
                'compressed': c_val,
                'delta': delta,
                'retention_pct': retention,
                'normalized': norm,
                'is_inverted': key in INVERTED_METRICS,
            })
        return pd.DataFrame(rows)


# Singleton store
store = SnapshotStore()
