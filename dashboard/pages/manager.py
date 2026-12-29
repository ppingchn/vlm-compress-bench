"""Snapshot Manager page — guided upload, template download, and quick compare."""
import base64
import json
import dash
import dash_bootstrap_components as dbc
from dash import html, dcc, callback, Input, Output, State, ALL
from dashboard.data_bridge import store
from dashboard.components.snapshot_table import create_snapshot_table
from dashboard.styles import COLORS, CARD_STYLE

SCHEMA_GUIDE_SNIPPET = """{
  "schema_version": "1.0",
  "snapshot_id": "unique-uuid-string",
  "timestamp": "2026-10-15T12:00:00Z",
  "label": "LLaVA-1.5-7B (INT4-AWQ)",
  "notes": "Optional notes about this run",
  "model_info": {
    "model_name": "LLaVA-1.5-7B",
    "model_family": "LLaVA-1.5",
    "base_llm": "Vicuna-7B-v1.5",
    "vision_encoder": "CLIP-ViT-L/14-336px",
    "precision": "int4",
    "compression_method": "AWQ",       // null for baseline
    "compression_config": null,
    "is_baseline": false               // true for reference baseline
  },
  "general_efficiency": {
    "model_size_mb": 4120.5,
    "parameter_count": 7062845440,
    "compression_ratio": 3.3,
    "inference_latency_ms": 112.4,
    "gpu_memory_mb": 5210.0,
    "throughput_tokens_per_sec": 92.5
  },
  "metrics": {
    "vqa": { "accuracy": 76.4, "dataset": "VQA-v2", "num_samples": 214354, ... },
    "captioning": { "cider": 112.1, ... },
    "visual_reasoning": { "accuracy": 59.8, ... },
    "ocr_document": { "anls": 55.2, ... },
    "hallucination": { "chair_s": 56.1, ... },  // lower is better
    "spatial_awareness": { "accuracy": 61.0, ... }
    // Custom extra task groups are also supported automatically!
  },
  "evaluation_config": {
    "device": "cuda", "batch_size": 1, "max_new_tokens": 128, "seed": 42
  }
}"""


def layout(_state=None):
    header = dbc.Row([
        dbc.Col([
            html.H3("Snapshot Manager", className="text-white fw-bold mb-1"),
            html.P(
                "Upload evaluation JSON snapshots, download a ready-to-edit template, or jump straight into comparison.",
                className="vlm-page-subtitle",
            ),
        ], md=12),
    ], className="mt-2 mb-4")

    upload_card = dbc.Card(
        dbc.CardBody([
            dcc.Upload(
                id='manager-upload',
                children=html.Div([
                    html.I(
                        className="bi bi-cloud-arrow-up",
                        style={'fontSize': '2.3rem', 'color': COLORS['accent_blue']},
                    ),
                    html.Div(
                        "Drag & Drop a Snapshot JSON or Click to Browse",
                        className="fw-semibold text-white mt-2",
                        style={'fontSize': '1.02rem'},
                    ),
                    html.Small(
                        "Accepts schema v1.0 .json evaluation files (validated automatically on upload)",
                        style={'color': COLORS['text_muted']},
                    ),
                ]),
                className='vlm-upload-zone',
                multiple=False,
                accept='.json,application/json',
            ),
            dbc.Row([
                dbc.Col([
                    dbc.Button(
                        [html.I(className="bi bi-download me-2"), "Download Sample Template (.json)"],
                        id='manager-download-template-btn',
                        color="outline-primary",
                        size="sm",
                        className="me-2 mb-2 mb-sm-0",
                    ),
                    dbc.Button(
                        [html.I(className="bi bi-code-square me-2"), "View JSON Schema Guide"],
                        id='manager-schema-toggle-btn',
                        color="outline-secondary",
                        size="sm",
                    ),
                    dcc.Download(id='manager-template-download'),
                ], md=9, className="mt-3"),
                dbc.Col([
                    html.Small(
                        [html.I(className="bi bi-info-circle me-1"), "Session upload only"],
                        style={'color': COLORS['text_muted']},
                        className="d-block text-md-end mt-3",
                    ),
                ], md=3),
            ]),
            dbc.Collapse(
                html.Div([
                    html.Div([
                        html.Span("Required Snapshot Format (Schema v1.0)", className="fw-semibold text-white"),
                        html.Small(
                            "Tip: Set is_baseline to true for reference models. Extra metric groups beyond the default 6 are picked up automatically.",
                            style={'color': COLORS['text_secondary'], 'display': 'block'},
                        ),
                    ], className="mb-2 mt-3"),
                    html.Pre(SCHEMA_GUIDE_SNIPPET, className='vlm-schema-pre'),
                ]),
                id='manager-schema-collapse',
                is_open=False,
            ),
        ]),
        style={**CARD_STYLE},
        className="mb-4 vlm-card",
    )

    table_header = html.Div([
        html.H5("Loaded Snapshots", className="text-white fw-semibold mb-1"),
        html.Small(
            "Click 'Compare' on any row to open the Comparison view pre-filled with that model.",
            style={'color': COLORS['text_muted']},
        ),
    ], className="mb-3")

    return dbc.Container([
        header,
        upload_card,
        html.Div(id='manager-upload-feedback'),
        table_header,
        html.Div(
            id='manager-snapshot-table',
            children=create_snapshot_table(store.all_snapshots),
        ),
    ], fluid=True)


@callback(
    Output('manager-schema-collapse', 'is_open'),
    Input('manager-schema-toggle-btn', 'n_clicks'),
    State('manager-schema-collapse', 'is_open'),
    prevent_initial_call=True,
)
def toggle_schema_guide(n_clicks, is_open):
    if n_clicks:
        return not is_open
    return is_open


@callback(
    Output('manager-template-download', 'data'),
    Input('manager-download-template-btn', 'n_clicks'),
    prevent_initial_call=True,
)
def download_template(n_clicks):
    if not n_clicks:
        return dash.no_update
    tpl = store.get_sample_snapshot_template()
    return dict(
        content=json.dumps(tpl, indent=2),
        filename='snapshot_template.json',
        type='application/json',
    )


@callback(
    Output('manager-upload-feedback', 'children'),
    Output('manager-snapshot-table', 'children'),
    Output('navbar-model-count', 'children', allow_duplicate=True),
    Input('manager-upload', 'contents'),
    State('manager-upload', 'filename'),
    prevent_initial_call=True,
)
def handle_upload(contents, filename):
    if contents is None:
        return '', create_snapshot_table(store.all_snapshots), str(len(store.all_snapshots))

    try:
        _, content_string = contents.split(',', 1)
        decoded = base64.b64decode(content_string)
        snap = json.loads(decoded)
        store.add_snapshot(snap)
        feedback = dbc.Alert(
            [
                html.I(className="bi bi-check-circle me-2"),
                f"Successfully loaded '{snap.get('label', filename)}' from {filename}.",
            ],
            color='success',
            dismissable=True,
            className='mb-3',
        )
    except json.JSONDecodeError as e:
        feedback = dbc.Alert(
            [
                html.I(className="bi bi-exclamation-triangle me-2"),
                html.Strong("Invalid JSON file: "),
                str(e),
            ],
            color='danger',
            dismissable=True,
            className='mb-3',
        )
    except Exception as e:
        feedback = dbc.Alert(
            [
                html.I(className="bi bi-exclamation-triangle me-2"),
                html.Strong("Schema validation failed: "),
                str(e),
                html.Div(
                    "Download the sample template above to verify required fields.",
                    className="small mt-1",
                ),
            ],
            color='danger',
            dismissable=True,
            className='mb-3',
        )

    return feedback, create_snapshot_table(store.all_snapshots), str(len(store.all_snapshots))


@callback(
    Output('app-state-store', 'data', allow_duplicate=True),
    Output('url', 'pathname', allow_duplicate=True),
    Input({'type': 'manager-compare-btn', 'index': ALL}, 'n_clicks'),
    State('app-state-store', 'data'),
    prevent_initial_call=True,
)
def manager_quick_compare(n_clicks_list, state):
    if not n_clicks_list or not any(n_clicks_list):
        return dash.no_update, dash.no_update
    triggered = dash.ctx.triggered_id
    if not isinstance(triggered, dict) or 'index' not in triggered:
        return dash.no_update, dash.no_update

    clicked_id = triggered['index']
    clicked_snap = store.get_snapshot(clicked_id)
    if not clicked_snap:
        return dash.no_update, dash.no_update

    state = dict(state or {})
    if clicked_snap.get('model_info', {}).get('is_baseline'):
        state['ref_id'] = clicked_id
        compressed = store.compressed_snapshots
        if compressed:
            state['target_id'] = compressed[0]['snapshot_id']
    else:
        baseline = store.baseline
        if baseline:
            state['ref_id'] = baseline['snapshot_id']
        state['target_id'] = clicked_id

    return state, '/compare'
