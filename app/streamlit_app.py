import io
import json
import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image, ImageOps, UnidentifiedImageError

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import CLASS_NAMES, IMG_SIZE, MODELS_DIR, RESULTS_DIR, SPLITS_DIR
from src.gradcam import GradCAM, overlay_gradcam
from src.models import build_model, get_target_conv_layer
from src.preprocessing import apply_clahe_rgb, preprocess_pil_image

MODEL_META = {
    "mobilenet_v2_rgb": {
        "label": "MobileNetV2 (RGB Standar)",
        "csv_name": "MobileNetV2 (RGB)",
        "arch_label": "MobileNetV2 Transfer Learning",
        "preproc_short": "RGB Standar",
        "history_file": "history_mobilenet_v2_rgb.json",
    },
    "mobilenet_v2_clahe": {
        "label": "MobileNetV2 (CLAHE)",
        "csv_name": "MobileNetV2 (CLAHE)",
        "arch_label": "MobileNetV2 Transfer Learning",
        "preproc_short": "CLAHE (LAB-L)",
        "history_file": "history_mobilenet_v2_clahe.json",
    },
    "custom_cnn_rgb": {
        "label": "Custom CNN (RGB Standar)",
        "csv_name": "Custom CNN (RGB)",
        "arch_label": "Custom CNN 4-Blok",
        "preproc_short": "RGB Standar",
        "history_file": "history_custom_cnn_rgb.json",
    },
    "custom_cnn_clahe": {
        "label": "Custom CNN (CLAHE)",
        "csv_name": "Custom CNN (CLAHE)",
        "arch_label": "Custom CNN 4-Blok",
        "preproc_short": "CLAHE (LAB-L)",
        "history_file": "history_custom_cnn_clahe.json",
    },
}

PALETTE = {
    "canvas": "#F7F8F7",
    "surface": "#FFFFFF",
    "sidebar": "#EEF2F0",
    "ink": "#0F172A",
    "muted": "#475569",
    "border": "#DCE2DF",
    "border_strong": "#5B6B7E",
    "emerald": "#0B4F3A",
    "emerald_dark": "#083B2B",
    "emerald_tint": "#ECF6F1",
    "crimson": "#9F1D22",
    "crimson_tint": "#FDF2F2",
    "brass": "#7C5308",
    "brass_tint": "#FDF8EC",
}

SVG_ICONS = {
    "asli": '<span class="verdict-svg icon-asli" aria-hidden="true"></span>',
    "palsu": '<span class="verdict-svg icon-palsu" aria-hidden="true"></span>',
}

st.set_page_config(
    page_title="Verifikasi Keaslian Uang Rupiah (CNN)",
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_styles() -> None:
    st.html(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@500;600&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

        :root {
            --bg-canvas: #F7F8F7;
            --bg-surface: #FFFFFF;
            --bg-sidebar: #EEF2F0;
            --bg-subtle: #F2F5F3;
            --ink: #0F172A;
            --muted: #475569;
            --border: #DCE2DF;
            --border-strong: #5B6B7E;
            --emerald: #0B4F3A;
            --emerald-dark: #083B2B;
            --emerald-tint: #ECF6F1;
            --crimson: #9F1D22;
            --crimson-tint: #FDF2F2;
            --brass: #7C5308;
            --brass-tint: #FDF8EC;
            --font-sans: "Plus Jakarta Sans", "Segoe UI", system-ui, -apple-system, sans-serif;
            --font-mono: "IBM Plex Mono", Consolas, monospace;
        }

        html, body, .stApp {
            font-family: var(--font-sans);
            color: var(--ink);
            background-color: var(--bg-canvas);
            -webkit-font-smoothing: antialiased;
            text-rendering: optimizeLegibility;
        }

        header[data-testid="stHeader"] {
            background-color: var(--bg-canvas);
            border-bottom: 1px solid transparent;
        }

        .block-container {
            padding-top: 2.2rem;
            padding-bottom: 3.5rem;
            max-width: 1160px;
        }

        /* Widget typography harmony */
        .stApp label,
        .stApp [data-testid="stWidgetLabel"] p {
            font-family: var(--font-sans) !important;
            font-size: 0.88rem !important;
            font-weight: 600 !important;
            color: var(--ink) !important;
        }

        .stApp [data-testid="stCaptionContainer"] p {
            font-size: 0.84rem !important;
            line-height: 1.55 !important;
            color: var(--muted) !important;
        }

        .stRadio div[role="radiogroup"] {
            gap: 0.75rem 1.4rem;
        }

        .stRadio div[role="radiogroup"] label p {
            font-size: 0.9rem !important;
            font-weight: 500 !important;
            color: var(--ink) !important;
        }

        /* Sidebar: calm institutional console */
        section[data-testid="stSidebar"] {
            background-color: var(--bg-sidebar);
            border-right: 1px solid var(--border);
        }

        section[data-testid="stSidebar"] .block-container {
            padding-top: 1.4rem;
            padding-left: 1.15rem;
            padding-right: 1.15rem;
            padding-bottom: 2rem;
        }

        .sb-head {
            padding-bottom: 1rem;
            margin-bottom: 1.1rem;
            border-bottom: 1px solid var(--border);
        }

        .sb-title {
            font-size: 1.08rem;
            font-weight: 700;
            letter-spacing: -0.015em;
            color: var(--ink);
            margin: 0;
        }

        .sb-sub {
            font-size: 0.84rem;
            color: var(--muted);
            line-height: 1.5;
            margin: 0.3rem 0 0 0;
        }

        .sb-group-label {
            font-size: 0.78rem;
            font-weight: 700;
            color: var(--emerald);
            margin: 1.35rem 0 0.5rem 0;
            padding-top: 0.95rem;
            border-top: 1px solid var(--border);
        }

        .sb-group-label.first {
            margin-top: 0;
            padding-top: 0;
            border-top: none;
        }

        .sb-metrics {
            display: grid;
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: 0.5rem;
            margin: 0.65rem 0 0.7rem 0;
        }

        .sb-metric-cell {
            background-color: var(--bg-surface);
            border: 1px solid var(--border);
            border-radius: 6px;
            padding: 0.55rem 0.68rem;
        }

        .sb-metric-k {
            font-size: 0.75rem;
            color: var(--muted);
            margin-bottom: 0.12rem;
        }

        .sb-metric-v {
            font-family: var(--font-mono);
            font-variant-numeric: tabular-nums;
            font-size: 0.96rem;
            font-weight: 600;
            color: var(--emerald);
        }

        .sb-spec-list {
            display: flex;
            flex-direction: column;
            gap: 0.38rem;
            font-size: 0.84rem;
        }

        .sb-spec-row {
            display: flex;
            justify-content: space-between;
            gap: 0.5rem;
            padding: 0.18rem 0;
            border-bottom: 1px solid var(--border);
        }

        .sb-spec-row:last-child {
            border-bottom: none;
        }

        .sb-spec-k {
            color: var(--muted);
        }

        .sb-spec-v {
            font-family: var(--font-mono);
            font-variant-numeric: tabular-nums;
            font-weight: 600;
            color: var(--ink);
            text-align: right;
        }

        .sb-guide {
            font-size: 0.85rem;
            color: var(--muted);
            line-height: 1.6;
            margin: 0;
        }

        /* Editorial institutional header (no heavy box) */
        .app-header {
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            align-items: flex-end;
            gap: 1rem 2rem;
            padding-bottom: 1.1rem;
            margin-bottom: 1.15rem;
            border-bottom: 1px solid var(--border);
        }

        .app-header-main {
            flex: 1 1 420px;
            min-width: 0;
        }

        .app-title {
            font-size: clamp(1.45rem, 2.2vw, 1.85rem);
            font-weight: 700;
            letter-spacing: -0.025em;
            color: var(--ink);
            line-height: 1.2;
            margin: 0 0 0.3rem 0;
        }

        .app-subtitle {
            font-size: 0.94rem;
            color: var(--muted);
            line-height: 1.55;
            margin: 0;
            max-width: 64ch;
        }

        .header-ledger {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            gap: 0.65rem 0;
            background-color: var(--bg-surface);
            border: 1px solid var(--border);
            border-radius: 8px;
            padding: 0.55rem 0.2rem;
        }

        .ledger-item {
            padding: 0.1rem 0.9rem;
            border-right: 1px solid var(--border);
        }

        .ledger-item:last-child {
            border-right: none;
        }

        .ledger-k {
            font-size: 0.72rem;
            font-weight: 600;
            color: var(--muted);
            margin-bottom: 0.08rem;
        }

        .ledger-v {
            font-size: 0.86rem;
            font-weight: 600;
            color: var(--ink);
            white-space: nowrap;
        }

        .mono {
            font-family: var(--font-mono);
            font-variant-numeric: tabular-nums;
        }

        /* Minimal underlined navigation tabs */
        .stTabs [data-baseweb="tab-list"],
        .stTabs [role="tablist"] {
            gap: 0.25rem;
            background-color: transparent;
            border-bottom: 1px solid var(--border);
            padding: 0;
            margin-bottom: 1.35rem;
            overflow-x: auto;
        }

        .stTabs [data-baseweb="tab"],
        .stTabs [role="tab"] {
            min-height: 44px;
            border-radius: 0;
            padding: 0.6rem 1.05rem;
            font-family: var(--font-sans);
            font-weight: 600;
            font-size: 0.91rem;
            color: var(--muted);
            background-color: transparent;
            border-bottom: 2px solid transparent;
            white-space: nowrap;
            transition: color 140ms ease, border-color 140ms ease;
        }

        .stTabs [data-baseweb="tab"]:hover,
        .stTabs [role="tab"]:hover {
            color: var(--ink);
            background-color: transparent;
        }

        .stTabs [aria-selected="true"] {
            background-color: transparent !important;
            color: var(--emerald) !important;
            border-bottom: 2.5px solid var(--emerald) !important;
        }

        .stTabs [data-baseweb="tab-highlight"] {
            display: none !important;
        }

        /* Clean section divider headings */
        .sec-head {
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            align-items: baseline;
            gap: 0.5rem;
            margin: 1.85rem 0 0.95rem 0;
            padding-bottom: 0.45rem;
            border-bottom: 1px solid var(--border);
        }

        .sec-head.first {
            margin-top: 0.2rem;
        }

        .sec-title {
            font-size: clamp(1.06rem, 1.45vw, 1.2rem);
            font-weight: 700;
            letter-spacing: -0.015em;
            color: var(--ink);
            margin: 0;
        }

        .sec-note {
            font-size: 0.84rem;
            color: var(--muted);
        }

        /* Functional status labels */
        .status-chip {
            display: inline-flex;
            align-items: center;
            font-size: 0.78rem;
            font-weight: 600;
            padding: 0.18rem 0.55rem;
            border-radius: 4px;
            border: 1px solid;
            line-height: 1.35;
        }

        .chip-emerald {
            background-color: var(--emerald-tint);
            color: var(--emerald);
            border-color: var(--emerald);
        }

        .chip-crimson {
            background-color: var(--crimson-tint);
            color: var(--crimson);
            border-color: var(--crimson);
        }

        .chip-brass {
            background-color: var(--brass-tint);
            color: var(--brass);
            border-color: var(--brass);
        }

        /* Primary focal point: Verdict Banner */
        .verdict-panel {
            background-color: var(--bg-surface);
            border: 1px solid var(--border);
            border-left-width: 4px;
            border-radius: 8px;
            padding: 1.45rem 1.65rem;
            margin: 1rem 0 1.45rem 0;
            box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
        }

        .verdict-panel.is-asli {
            border-left-color: var(--emerald);
        }

        .verdict-panel.is-palsu {
            border-left-color: var(--crimson);
        }

        .verdict-header {
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            align-items: center;
            gap: 1rem 1.5rem;
            margin-bottom: 1.15rem;
        }

        .verdict-id {
            display: flex;
            align-items: center;
            gap: 0.85rem;
            min-width: 0;
        }

        .verdict-icon-box {
            width: 44px;
            height: 44px;
            border-radius: 8px;
            display: flex;
            align-items: center;
            justify-content: center;
            flex-shrink: 0;
        }

        .is-asli .verdict-icon-box {
            background-color: var(--emerald-tint);
        }

        .is-palsu .verdict-icon-box {
            background-color: var(--crimson-tint);
        }

        .verdict-svg {
            display: inline-block;
            width: 24px;
            height: 24px;
            background-repeat: no-repeat;
            background-position: center;
            background-size: contain;
        }

        .icon-asli {
            background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%230B4F3A' stroke-width='2.2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z'/%3E%3Cpolyline points='9 12 11 14 15 10'/%3E%3C/svg%3E");
        }

        .icon-palsu {
            background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%239F1D22' stroke-width='2.2' stroke-linecap='round' stroke-linejoin='round'%3E%3Ccircle cx='12' cy='12' r='10'/%3E%3Cline x1='12' y1='8' x2='12' y2='12'/%3E%3Cline x1='12' y1='16' x2='12.01' y2='16'/%3E%3C/svg%3E");
        }

        .verdict-kicker {
            font-size: 0.8rem;
            font-weight: 600;
            color: var(--muted);
            margin-bottom: 0.12rem;
        }

        .verdict-headline {
            font-size: clamp(1.4rem, 2.3vw, 1.85rem);
            font-weight: 700;
            letter-spacing: -0.02em;
            line-height: 1.15;
            margin: 0;
        }

        .is-asli .verdict-headline {
            color: var(--emerald);
        }

        .is-palsu .verdict-headline {
            color: var(--crimson);
        }

        .verdict-confidence {
            text-align: right;
        }

        .verdict-conf-label {
            font-size: 0.78rem;
            font-weight: 600;
            color: var(--muted);
            margin-bottom: 0.1rem;
        }

        .verdict-conf-num {
            font-family: var(--font-mono);
            font-variant-numeric: tabular-nums;
            font-size: clamp(1.75rem, 2.8vw, 2.3rem);
            font-weight: 600;
            line-height: 1.05;
        }

        .is-asli .verdict-conf-num {
            color: var(--emerald);
        }

        .is-palsu .verdict-conf-num {
            color: var(--crimson);
        }

        .prob-strip-labels {
            display: flex;
            justify-content: space-between;
            gap: 0.75rem;
            font-size: 0.88rem;
            font-weight: 600;
            margin-bottom: 0.45rem;
        }

        .prob-track {
            position: relative;
            height: 12px;
            border-radius: 6px;
            background-color: var(--bg-subtle);
            display: flex;
            overflow: hidden;
        }

        .prob-fill-asli {
            background-color: var(--emerald);
            height: 100%;
        }

        .prob-fill-palsu {
            background-color: var(--crimson);
            height: 100%;
        }

        .prob-tick {
            position: absolute;
            top: 0;
            bottom: 0;
            width: 3px;
            background-color: var(--brass);
            box-shadow: 0 0 0 1.5px var(--bg-surface);
        }

        .verdict-meta-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.4rem 1.4rem;
            font-size: 0.83rem;
            color: var(--muted);
            margin-top: 0.95rem;
            padding-top: 0.8rem;
            border-top: 1px solid var(--border);
        }

        .verdict-meta-row strong {
            color: var(--ink);
            font-weight: 600;
        }

        /* Integrated image frame label */
        .frame-label {
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 0.5rem;
            padding-bottom: 0.4rem;
            margin-bottom: 0.45rem;
            border-bottom: 1px solid var(--border);
            font-size: 0.88rem;
            font-weight: 600;
            color: var(--ink);
        }

        .frame-tag {
            font-family: var(--font-mono);
            font-size: 0.76rem;
            font-weight: 600;
            color: var(--muted);
        }

        /* Compact telemetry strip below specimen */
        .telemetry-strip {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
            background-color: var(--bg-surface);
            border: 1px solid var(--border);
            border-radius: 8px;
            margin: 0.85rem 0 1.1rem 0;
            overflow: hidden;
        }

        .telemetry-cell {
            padding: 0.7rem 0.95rem;
            border-right: 1px solid var(--border);
        }

        .telemetry-cell:last-child {
            border-right: none;
        }

        .telemetry-k {
            font-size: 0.76rem;
            color: var(--muted);
            margin-bottom: 0.15rem;
        }

        .telemetry-v {
            font-family: var(--font-mono);
            font-variant-numeric: tabular-nums;
            font-size: 0.9rem;
            font-weight: 600;
            color: var(--ink);
            word-break: break-word;
        }

        /* Clean editorial panels (Tab 2, 3, 4) */
        .panel-flat {
            background-color: var(--bg-surface);
            border: 1px solid var(--border);
            border-radius: 8px;
            padding: 1.25rem 1.4rem;
            margin-bottom: 1rem;
        }

        .panel-flat code {
            font-family: var(--font-mono);
            font-size: 0.86em;
            background-color: var(--bg-subtle);
            color: var(--emerald);
            padding: 0.1rem 0.35rem;
            border-radius: 4px;
            border: 1px solid var(--border);
        }

        .panel-heading {
            font-size: 1.02rem;
            font-weight: 700;
            color: var(--ink);
            margin: 0 0 0.45rem 0;
        }

        .panel-text {
            font-size: 0.91rem;
            color: var(--muted);
            line-height: 1.65;
            margin: 0;
        }

        .spotlight-layout {
            display: grid;
            grid-template-columns: minmax(0, 1.35fr) minmax(0, 1fr);
            gap: 1.1rem;
            margin-bottom: 1.25rem;
        }

        .kpi-strip {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 0.6rem;
            margin-top: 1rem;
        }

        .kpi-cell {
            background-color: var(--bg-subtle);
            border: 1px solid var(--border);
            border-radius: 6px;
            padding: 0.7rem 0.8rem;
        }

        .kpi-k {
            font-size: 0.76rem;
            color: var(--muted);
        }

        .kpi-v {
            font-family: var(--font-mono);
            font-variant-numeric: tabular-nums;
            font-size: clamp(1.1rem, 1.5vw, 1.32rem);
            font-weight: 600;
            color: var(--emerald);
            margin-top: 0.18rem;
        }

        /* Audit ledger flow (Tab 3) */
        .audit-ledger {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            background-color: var(--bg-surface);
            border: 1px solid var(--border);
            border-radius: 8px;
            margin: 0.6rem 0 1.25rem 0;
            overflow: hidden;
        }

        .audit-cell {
            padding: 1rem 1.15rem;
            border-right: 1px solid var(--border);
        }

        .audit-cell:last-child {
            border-right: none;
        }

        .audit-cell.highlight {
            background-color: var(--emerald-tint);
        }

        .audit-k {
            font-size: 0.79rem;
            font-weight: 600;
            color: var(--muted);
        }

        .audit-v {
            font-family: var(--font-mono);
            font-variant-numeric: tabular-nums;
            font-size: clamp(1.25rem, 1.8vw, 1.55rem);
            font-weight: 600;
            color: var(--ink);
            margin: 0.25rem 0;
        }

        .audit-note {
            font-size: 0.82rem;
            color: var(--muted);
            line-height: 1.5;
        }

        /* Empty state callout */
        .empty-state {
            background-color: var(--bg-surface);
            border: 1px dashed var(--border-strong);
            border-radius: 8px;
            padding: 1.6rem 1.5rem;
            margin: 0.75rem 0 1rem 0;
        }

        .empty-title {
            font-size: 1.05rem;
            font-weight: 700;
            color: var(--ink);
            margin: 0 0 0.35rem 0;
        }

        .empty-copy {
            font-size: 0.91rem;
            color: var(--muted);
            line-height: 1.6;
            margin: 0;
        }

        /* Native Streamlit controls */
        div[data-baseweb="select"] > div {
            background-color: var(--bg-surface) !important;
            border-color: var(--border-strong) !important;
            border-radius: 6px !important;
            min-height: 44px;
            font-size: 0.9rem !important;
        }

        div[data-baseweb="select"] > div:hover {
            border-color: var(--emerald) !important;
        }

        section[data-testid="stFileUploaderDropzone"] {
            background-color: var(--bg-surface) !important;
            border: 1.5px dashed var(--border-strong) !important;
            border-radius: 8px !important;
            padding: 1.15rem !important;
        }

        div[data-testid="stExpander"] {
            background-color: var(--bg-surface);
            border: 1px solid var(--border);
            border-radius: 6px;
        }

        .stButton > button,
        .stDownloadButton > button {
            min-height: 44px;
            border-radius: 6px;
            font-family: var(--font-sans);
            font-weight: 600;
            font-size: 0.88rem;
            padding: 0.45rem 0.95rem;
            background-color: var(--bg-surface);
            color: var(--ink);
            border: 1px solid var(--border-strong);
            transition: background-color 140ms ease, border-color 140ms ease, color 140ms ease;
        }

        .stButton > button:hover,
        .stDownloadButton > button:hover {
            background-color: var(--bg-subtle);
            border-color: var(--emerald);
            color: var(--emerald);
        }

        .stButton > button[kind="primary"],
        .stButton > button[data-testid="stBaseButton-primary"] {
            background-color: var(--emerald);
            color: #FFFFFF;
            border-color: var(--emerald);
        }

        .stButton > button[kind="primary"]:hover,
        .stButton > button[data-testid="stBaseButton-primary"]:hover {
            background-color: var(--emerald-dark);
            border-color: var(--emerald-dark);
            color: #FFFFFF;
        }

        button:focus-visible,
        [tabindex]:focus-visible,
        input:focus-visible,
        select:focus-visible {
            outline: 2.5px solid var(--emerald) !important;
            outline-offset: 2px !important;
        }

        /* Tablet & small laptop state */
        @media (max-width: 960px) {
            .block-container {
                padding-left: 1.25rem;
                padding-right: 1.25rem;
            }
            .spotlight-layout {
                grid-template-columns: 1fr;
            }
            .kpi-strip {
                grid-template-columns: repeat(2, minmax(0, 1fr));
            }
            .audit-ledger {
                grid-template-columns: repeat(2, minmax(0, 1fr));
            }
            .audit-cell {
                border-bottom: 1px solid var(--border);
            }
            .telemetry-strip {
                grid-template-columns: repeat(2, minmax(0, 1fr));
            }
            .telemetry-cell {
                border-bottom: 1px solid var(--border);
            }
        }

        /* Mobile phone state */
        @media (max-width: 640px) {
            .block-container {
                padding-top: 1.6rem;
                padding-left: 0.9rem;
                padding-right: 0.9rem;
            }
            .header-ledger {
                width: 100%;
            }
            .ledger-item {
                flex: 1 1 30%;
                padding: 0.2rem 0.65rem;
            }
            .verdict-panel {
                padding: 1.15rem 1.1rem;
            }
            .verdict-confidence {
                text-align: left;
                width: 100%;
            }
            .audit-ledger {
                grid-template-columns: 1fr;
            }
            .audit-cell {
                border-right: none;
            }
            .telemetry-strip {
                grid-template-columns: 1fr 1fr;
            }
        }
        </style>
        """
    )


@st.cache_data(show_spinner=False)
def _load_json_cached(path_str: str, _mtime: float) -> dict:
    with Path(path_str).open("r", encoding="utf-8") as f:
        return json.load(f)


def load_json_if_exists(path_str: str) -> dict | None:
    path = Path(path_str)
    if not path.exists():
        return None
    return _load_json_cached(str(path), path.stat().st_mtime)


@st.cache_data(show_spinner=False)
def _load_csv_cached(path_str: str, _mtime: float) -> pd.DataFrame:
    return pd.read_csv(Path(path_str))


def load_csv_if_exists(path_str: str) -> pd.DataFrame | None:
    path = Path(path_str)
    if not path.exists():
        return None
    return _load_csv_cached(str(path), path.stat().st_mtime)


@st.cache_resource(show_spinner=False)
def _load_trained_model_cached(checkpoint_path_str: str, _mtime: float):
    ckpt_path = Path(checkpoint_path_str)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    class_names = list(ckpt.get("class_names", CLASS_NAMES))
    model = build_model(arch=ckpt["arch"], num_classes=len(class_names), pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


def load_trained_model(checkpoint_path_str: str):
    ckpt_path = Path(checkpoint_path_str)
    return _load_trained_model_cached(str(ckpt_path), ckpt_path.stat().st_mtime)


def get_class_indices(ckpt: dict) -> tuple[int, int]:
    class_names = list(ckpt.get("class_names", CLASS_NAMES))
    asli_idx = class_names.index("Asli") if "Asli" in class_names else 0
    palsu_idx = class_names.index("Palsu") if "Palsu" in class_names else 1
    return asli_idx, palsu_idx


def list_available_models() -> list[tuple[str, Path]]:
    found = []
    for key in MODEL_META:
        p = MODELS_DIR / f"{key}.pt"
        if p.exists():
            found.append((key, p))
    return found


def resolve_clean_image_path(row) -> Path:
    raw = Path(str(row["clean_path"]))
    if raw.exists():
        return raw
    return PROJECT_ROOT / "data" / "clean" / str(row["class_name"]) / str(row["clean_filename"])


def compute_image_stats(pil_img: Image.Image) -> dict:
    rgb = np.array(pil_img.convert("RGB"))
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    l_chan = lab[:, :, 0].astype(np.float32)
    h, w = rgb.shape[:2]
    return {
        "width": w,
        "height": h,
        "aspect": round(w / max(h, 1), 2),
        "mean_l": round(float(np.mean(l_chan)), 1),
        "std_l": round(float(np.std(l_chan)), 1),
    }


def run_prediction(
    pil_img: Image.Image,
    model,
    ckpt: dict,
    compute_cam: bool,
    cam_alpha: float = 0.42,
    palsu_threshold: float = 0.50,
):
    use_clahe = bool(ckpt.get("use_clahe", False))
    img_size = int(ckpt.get("img_size", IMG_SIZE))
    asli_idx, palsu_idx = get_class_indices(ckpt)
    input_tensor, processed_rgb = preprocess_pil_image(pil_img, use_clahe=use_clahe, img_size=img_size)

    with torch.no_grad():
        logits = model(input_tensor)
        probs = torch.softmax(logits, dim=1).cpu().numpy()[0]

    target_idx = palsu_idx if float(probs[palsu_idx]) >= palsu_threshold else asli_idx

    if compute_cam:
        target_layer = get_target_conv_layer(model, ckpt["arch"])
        cam_engine = GradCAM(model, target_layer)
        try:
            heatmap, _, probs = cam_engine.generate(input_tensor, class_idx=target_idx)
            gradcam_overlay = overlay_gradcam(processed_rgb, heatmap, alpha=cam_alpha)
        finally:
            cam_engine.remove_hooks()
    else:
        gradcam_overlay = None

    return probs, processed_rgb, gradcam_overlay


def pil_to_png_bytes(img_array_or_pil) -> bytes:
    if isinstance(img_array_or_pil, np.ndarray):
        img = Image.fromarray(img_array_or_pil.astype(np.uint8))
    else:
        img = img_array_or_pil
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def style_matplotlib_ax(ax) -> None:
    ax.set_facecolor(PALETTE["surface"])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(PALETTE["border_strong"])
    ax.spines["bottom"].set_color(PALETTE["border_strong"])
    ax.tick_params(colors=PALETTE["ink"], labelsize=8.8)
    ax.grid(axis="y", color=PALETTE["border"], linestyle="--", linewidth=0.7, alpha=0.85)
    ax.set_axisbelow(True)


def make_luminance_histogram_fig(pil_img: Image.Image, clip_limit: float = 2.0, tile_size: int = 8):
    rgb = np.array(pil_img.convert("RGB"))
    rgb_clahe = apply_clahe_rgb(rgb, clip_limit=clip_limit, tile_grid_size=(tile_size, tile_size))

    l_orig = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)[:, :, 0].ravel()
    l_enh = cv2.cvtColor(rgb_clahe, cv2.COLOR_RGB2LAB)[:, :, 0].ravel()

    fig, ax = plt.subplots(figsize=(7.2, 3.1), dpi=130)
    fig.patch.set_facecolor(PALETTE["surface"])
    style_matplotlib_ax(ax)

    bins = np.linspace(0, 255, 48)
    ax.hist(
        l_orig,
        bins=bins,
        density=True,
        alpha=0.45,
        color=PALETTE["muted"],
        edgecolor=PALETTE["ink"],
        linewidth=0.5,
        label=f"RGB Asli (SD={np.std(l_orig):.1f})",
    )
    ax.hist(
        l_enh,
        bins=bins,
        density=True,
        alpha=0.55,
        color=PALETTE["emerald"],
        edgecolor=PALETTE["emerald"],
        linewidth=0.7,
        label=f"CLAHE clip={clip_limit:.1f}, tile={tile_size}x{tile_size} (SD={np.std(l_enh):.1f})",
    )
    ax.set_title(
        "Distribusi Luminance (Kanal L pada Ruang LAB) Sebelum vs Sesudah CLAHE",
        fontsize=10,
        fontweight="bold",
        color=PALETTE["ink"],
        pad=10,
    )
    ax.set_xlabel("Intensitas Luminance (0 = gelap, 255 = terang)", fontsize=8.8, color=PALETTE["ink"])
    ax.set_ylabel("Kepadatan Piksel", fontsize=8.8, color=PALETTE["ink"])
    ax.legend(frameon=True, facecolor=PALETTE["surface"], edgecolor=PALETTE["border"], fontsize=8.3)
    fig.tight_layout()
    return fig, rgb_clahe


def make_metric_comparison_fig(summary_df: pd.DataFrame, split_mode: str):
    fig, ax = plt.subplots(figsize=(7.8, 3.6), dpi=130)
    fig.patch.set_facecolor(PALETTE["surface"])
    style_matplotlib_ax(ax)

    models = summary_df["model"].tolist()
    x = np.arange(len(models))
    width = 0.24

    if split_mode == "cv4":
        m1 = summary_df["cv4_acc"].values * 100
        m2 = summary_df["cv4_f1_macro"].values * 100
        m3 = summary_df["cv4_recall_palsu"].values * 100
        title = "Seberapa Konsisten Keempat Model pada 4-Fold Group Cross-Validation (200 Citra Unik)?"
    else:
        m1 = summary_df["test_acc"].values * 100
        m2 = summary_df["test_f1_macro"].values * 100
        m3 = summary_df["test_recall_palsu"].values * 100
        title = "Bagaimana Performa Keempat Model pada Holdout Test (35 Citra Tak Terlihat)?"

    b1 = ax.bar(x - width, m1, width, label="Accuracy (%)", color=PALETTE["emerald"])
    b2 = ax.bar(x, m2, width, label="Macro F1 (%)", color=PALETTE["brass"])
    b3 = ax.bar(x + width, m3, width, label="Recall Kelas Palsu (%)", color=PALETTE["muted"])

    for bars in (b1, b2, b3):
        for bar in bars:
            val = bar.get_height()
            ax.annotate(
                f"{val:.1f}",
                xy=(bar.get_x() + bar.get_width() / 2, val),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.8,
                color=PALETTE["ink"],
            )

    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=8.8, color=PALETTE["ink"])
    ax.set_ylim(0, 114)
    ax.set_ylabel("Skor (%)", fontsize=9, color=PALETTE["ink"])
    ax.set_title(title, fontsize=10, fontweight="bold", color=PALETTE["ink"], pad=12)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.15),
        ncol=3,
        frameon=True,
        facecolor=PALETTE["surface"],
        edgecolor=PALETTE["border"],
        fontsize=8.5,
    )
    fig.tight_layout()
    return fig


def make_learning_curve_fig(model_keys: list[str]):
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.5), dpi=130)
    fig.patch.set_facecolor(PALETTE["surface"])

    line_colors = [PALETTE["emerald"], PALETTE["brass"], PALETTE["crimson"], PALETTE["muted"]]

    for ax in axes:
        style_matplotlib_ax(ax)

    plotted_any = False
    for idx, key in enumerate(model_keys):
        hist_path = RESULTS_DIR / MODEL_META[key]["history_file"]
        hist = load_json_if_exists(str(hist_path))
        if not hist:
            continue
        plotted_any = True
        epochs = list(range(1, len(hist["train_loss"]) + 1))
        color = line_colors[idx % len(line_colors)]
        short_name = MODEL_META[key]["csv_name"]

        axes[0].plot(
            epochs,
            hist["train_loss"],
            linestyle="--",
            marker="o",
            markersize=3.2,
            color=color,
            alpha=0.65,
            label=f"{short_name} (Train)",
        )
        axes[0].plot(
            epochs,
            hist["val_loss"],
            linestyle="-",
            marker="s",
            markersize=3.8,
            linewidth=1.8,
            color=color,
            label=f"{short_name} (Val)",
        )

        axes[1].plot(
            epochs,
            [v * 100 for v in hist["train_acc"]],
            linestyle="--",
            marker="o",
            markersize=3.2,
            color=color,
            alpha=0.65,
            label=f"{short_name} (Train Acc)",
        )
        axes[1].plot(
            epochs,
            [v * 100 for v in hist["val_f1_macro"]],
            linestyle="-",
            marker="s",
            markersize=3.8,
            linewidth=1.8,
            color=color,
            label=f"{short_name} (Val F1)",
        )

    if not plotted_any:
        plt.close(fig)
        return None

    axes[0].set_title("Penurunan Loss Training vs Validasi per Epoch", fontsize=9.6, fontweight="bold", color=PALETTE["ink"])
    axes[0].set_xlabel("Epoch", fontsize=8.6)
    axes[0].set_ylabel("Cross-Entropy Loss", fontsize=8.6)
    axes[0].legend(frameon=True, facecolor=PALETTE["surface"], edgecolor=PALETTE["border"], fontsize=7.4)

    axes[1].set_title("Akurasi Training vs Macro F1 Validasi per Epoch", fontsize=9.6, fontweight="bold", color=PALETTE["ink"])
    axes[1].set_xlabel("Epoch", fontsize=8.6)
    axes[1].set_ylabel("Skor (%)", fontsize=8.6)
    axes[1].set_ylim(0, 108)
    axes[1].legend(frameon=True, facecolor=PALETTE["surface"], edgecolor=PALETTE["border"], fontsize=7.4)

    fig.tight_layout()
    return fig


def make_all_models_prob_fig(results_df: pd.DataFrame, palsu_threshold: float):
    fig, ax = plt.subplots(figsize=(7.0, 2.8), dpi=130)
    fig.patch.set_facecolor(PALETTE["surface"])
    style_matplotlib_ax(ax)

    y = np.arange(len(results_df))
    probs_palsu = results_df["Prob. Palsu (%)"].values
    bar_colors = [PALETTE["crimson"] if p >= palsu_threshold * 100 else PALETTE["emerald"] for p in probs_palsu]

    bars = ax.barh(y, probs_palsu, color=bar_colors, height=0.5)
    ax.axvline(
        palsu_threshold * 100,
        color=PALETTE["brass"],
        linestyle="--",
        linewidth=1.7,
        label=f"Ambang Palsu ({palsu_threshold * 100:.0f}%)",
    )

    for bar, val in zip(bars, probs_palsu):
        ax.text(
            min(val + 1.8, 94),
            bar.get_y() + bar.get_height() / 2,
            f"{val:.2f}%",
            va="center",
            fontsize=8.3,
            color=PALETTE["ink"],
            fontweight="bold",
        )

    ax.set_yticks(y)
    ax.set_yticklabels(results_df["Model"].tolist(), fontsize=8.5)
    ax.set_xlim(0, 106)
    ax.set_xlabel("Probabilitas Kelas Palsu (%)", fontsize=8.6)
    ax.set_title("Perbandingan Probabilitas Palsu dari Keempat Model pada Citra Aktif", fontsize=9.6, fontweight="bold", color=PALETTE["ink"], pad=8)
    ax.legend(loc="lower right", frameon=True, facecolor=PALETTE["surface"], edgecolor=PALETTE["border"], fontsize=8.0)
    ax.invert_yaxis()
    fig.tight_layout()
    return fig


def get_model_summary_row(summary_df: pd.DataFrame | None, model_key: str) -> dict | None:
    if summary_df is None or model_key not in MODEL_META:
        return None
    csv_name = MODEL_META[model_key]["csv_name"]
    matched = summary_df[summary_df["model"] == csv_name]
    if matched.empty:
        return None
    return matched.iloc[0].to_dict()


def render_header(
    selected_key: str,
    palsu_threshold: float,
    audit: dict | None,
    summary_df: pd.DataFrame | None,
) -> None:
    meta = MODEL_META[selected_key]
    row = get_model_summary_row(summary_df, selected_key)
    cv4_f1 = f"{row['cv4_f1_macro'] * 100:.1f}%" if row else "N/A"
    clean_total = audit["clean_total"] if audit else 200
    asli_total = audit["class_counts_clean"].get("Asli", 0) if audit else 180
    palsu_total = audit["class_counts_clean"].get("Palsu", 0) if audit else 20

    st.html(
        f"""
        <div class="app-header">
            <div class="app-header-main">
                <h1 class="app-title">Verifikasi Keaslian Uang Rupiah</h1>
                <p class="app-subtitle">
                    Inspeksi citra tanda air pecahan Rp 50.000 dan Rp 100.000 berbasis CNN, CLAHE, dan Grad-CAM
                    (dataset bersih {clean_total} citra: {asli_total} Asli, {palsu_total} Palsu).
                </p>
            </div>
            <div class="header-ledger" aria-label="Status konfigurasi model aktif">
                <div class="ledger-item">
                    <div class="ledger-k">Model Aktif</div>
                    <div class="ledger-v">{meta['csv_name']}</div>
                </div>
                <div class="ledger-item">
                    <div class="ledger-k">Ambang Palsu</div>
                    <div class="ledger-v mono">{palsu_threshold * 100:.0f}%</div>
                </div>
                <div class="ledger-item">
                    <div class="ledger-k">CV4 Macro F1</div>
                    <div class="ledger-v mono" style="color:var(--emerald);">{cv4_f1}</div>
                </div>
            </div>
        </div>
        """
    )


def _reset_holdout_filters() -> None:
    st.session_state["holdout_class_filter"] = "Semua"
    st.session_state["holdout_denom_filter"] = "Semua"


def _quick_select_class(target_class: str, test_df: pd.DataFrame) -> None:
    st.session_state["holdout_class_filter"] = target_class
    st.session_state["holdout_denom_filter"] = "Semua"
    subset = test_df[test_df["class_name"] == target_class]
    if not subset.empty:
        st.session_state["holdout_sample_select"] = subset.iloc[0]["clean_filename"]


def render_classification_tab(
    selected_key: str,
    selected_path: Path,
    available_models: list[tuple[str, Path]],
    show_gradcam: bool,
    cam_alpha: float,
    palsu_threshold: float,
) -> None:
    df_splits = load_csv_if_exists(str(SPLITS_DIR / "dataset_splits.csv"))
    test_df = df_splits[df_splits["split"] == "test"].reset_index(drop=True) if df_splits is not None else None

    pil_img = None
    source_caption = ""
    specimen_name = ""
    ground_truth = None
    ground_truth_class = None

    st.html(
        '<div class="sec-head first"><h2 class="sec-title">Pilih Spesimen Citra</h2>'
        '<span class="sec-note">Gunakan sampel data uji holdout atau unggah foto area watermark</span></div>'
    )

    src_col, quick_col = st.columns([1.6, 1.0], gap="large")
    with src_col:
        input_mode = st.radio(
            "Sumber citra uji",
            options=["Gunakan sampel uji (Holdout)", "Unggah foto uang sendiri"],
            horizontal=True,
            key="input_mode_radio",
        )
    with quick_col:
        if input_mode == "Gunakan sampel uji (Holdout)" and test_df is not None and not test_df.empty:
            st.caption("Pintasan demo cepat:")
            qb1, qb2 = st.columns(2, gap="small")
            with qb1:
                st.button(
                    "Contoh Asli",
                    key="btn_quick_asli",
                    width="stretch",
                    on_click=_quick_select_class,
                    args=("Asli", test_df),
                )
            with qb2:
                st.button(
                    "Contoh Palsu",
                    key="btn_quick_palsu",
                    width="stretch",
                    on_click=_quick_select_class,
                    args=("Palsu", test_df),
                )

    if input_mode == "Unggah foto uang sendiri":
        uploaded = st.file_uploader(
            "Unggah foto close-up area watermark uang Rupiah (JPG atau PNG)",
            type=["jpg", "jpeg", "png"],
            help="Gunakan foto close-up tanda air pecahan Rp 50.000 atau Rp 100.000 saat diterawang.",
        )
        if uploaded is not None:
            try:
                pil_img = ImageOps.exif_transpose(Image.open(uploaded))
                pil_img.load()
                specimen_name = uploaded.name
                source_caption = f"Unggahan pengguna: {uploaded.name}"
            except (UnidentifiedImageError, OSError) as exc:
                st.error(
                    f"Berkas tidak dapat dibaca sebagai citra yang valid ({exc}). "
                    "Pastikan file berformat JPG atau PNG dan tidak rusak."
                )
                return
        else:
            st.html(
                """
                <div class="empty-state">
                    <div class="empty-title">Belum ada foto yang diunggah</div>
                    <p class="empty-copy">
                        Pilih file foto close-up area tanda air pecahan Rp 50.000 atau Rp 100.000 di kotak unggah di atas,
                        atau pindah ke mode <strong>Gunakan sampel uji (Holdout)</strong> untuk langsung mencoba data uji bawaan.
                    </p>
                </div>
                """
            )
            return
    else:
        if test_df is None or test_df.empty:
            st.error(
                "Data uji holdout tidak ditemukan di data/splits/dataset_splits.csv. "
                "Jalankan python -m src.data_audit terlebih dahulu."
            )
            return

        c1, c2, c3 = st.columns([0.85, 0.95, 1.8], gap="medium")
        with c1:
            class_filter = st.selectbox(
                "Filter kelas aktual",
                options=["Semua", "Asli", "Palsu"],
                key="holdout_class_filter",
            )
        with c2:
            denom_options = ["Semua"] + sorted(test_df["denomination"].unique().tolist())
            denom_filter = st.selectbox(
                "Filter pecahan",
                options=denom_options,
                key="holdout_denom_filter",
            )

        filtered_df = test_df.copy()
        if class_filter != "Semua":
            filtered_df = filtered_df[filtered_df["class_name"] == class_filter]
        if denom_filter != "Semua":
            filtered_df = filtered_df[filtered_df["denomination"] == denom_filter]
        filtered_df = filtered_df.reset_index(drop=True)

        if filtered_df.empty:
            st.warning(
                "Tidak ada sampel holdout yang cocok dengan kombinasi filter tersebut. "
                "Pada split holdout, seluruh 5 sampel Palsu berasal dari pecahan Rp 50.000 (grup 50P_1)."
            )
            st.button("Reset Filter Sampel", key="reset_holdout_filter", on_click=_reset_holdout_filters)
            return

        filenames = filtered_df["clean_filename"].tolist()
        label_map = {
            row["clean_filename"]: f"{row['clean_filename']} ({row['class_name']}, {row['denomination']}, grup {row['group_id']})"
            for _, row in filtered_df.iterrows()
        }
        if st.session_state.get("holdout_sample_select") not in filenames:
            st.session_state["holdout_sample_select"] = filenames[0]

        with c3:
            selected_filename = st.selectbox(
                f"Spesimen uji ({len(filenames)} tersedia)",
                options=filenames,
                format_func=lambda fn: label_map.get(fn, fn),
                key="holdout_sample_select",
            )

        row = filtered_df[filtered_df["clean_filename"] == selected_filename].iloc[0]
        sample_path = resolve_clean_image_path(row)
        if not sample_path.exists():
            st.error(f"File sampel tidak ditemukan di {sample_path}.")
            return
        try:
            pil_img = ImageOps.exif_transpose(Image.open(sample_path))
            pil_img.load()
            specimen_name = row["clean_filename"]
            source_caption = f"Holdout Test: {row['clean_filename']} (grup {row['group_id']})"
            ground_truth = f"{row['class_name']} ({row['denomination']})"
            ground_truth_class = row["class_name"]
        except (UnidentifiedImageError, OSError) as exc:
            st.error(f"Gagal membuka sampel uji: {exc}")
            return

    # Run inference on selected model
    with st.spinner(f"Menjalankan inferensi {MODEL_META[selected_key]['label']}..."):
        try:
            model, ckpt = load_trained_model(str(selected_path))
            probs, processed_rgb, gradcam_overlay = run_prediction(
                pil_img,
                model,
                ckpt,
                compute_cam=show_gradcam,
                cam_alpha=cam_alpha,
                palsu_threshold=palsu_threshold,
            )
        except Exception as exc:
            st.error(
                f"Inferensi gagal dijalankan ({exc}). "
                "Periksa kembali kelengkapan file model di folder models/."
            )
            return

    asli_idx, palsu_idx = get_class_indices(ckpt)
    prob_asli = float(probs[asli_idx])
    prob_palsu = float(probs[palsu_idx])
    pred_is_palsu = prob_palsu >= palsu_threshold
    pred_class = "Palsu" if pred_is_palsu else "Asli"
    pred_headline = "Terindikasi Palsu" if pred_is_palsu else "Terverifikasi Asli"
    confidence = (prob_palsu if pred_is_palsu else prob_asli) * 100.0
    margin_pct = abs(prob_palsu - palsu_threshold) * 100.0
    state_cls = "is-palsu" if pred_is_palsu else "is-asli"
    verdict_icon = SVG_ICONS["palsu"] if pred_is_palsu else SVG_ICONS["asli"]
    preproc_text = "CLAHE (LAB Luminance)" if ckpt.get("use_clahe") else "RGB Standar"

    match_chip = ""
    if ground_truth_class is not None:
        is_correct = pred_class == ground_truth_class
        chip_cls = "chip-emerald" if is_correct else "chip-crimson"
        chip_txt = f"Sesuai label aktual ({ground_truth})" if is_correct else f"Berbeda dari label aktual ({ground_truth})"
        match_chip = f'<div style="margin-top:0.35rem;"><span class="status-chip {chip_cls}">{chip_txt}</span></div>'

    # PRIMARY FOCAL POINT: Clean architectural verdict panel
    st.html(
        f"""
        <div class="verdict-panel {state_cls}">
            <div class="verdict-header">
                <div class="verdict-id">
                    <div class="verdict-icon-box">{verdict_icon}</div>
                    <div>
                        <div class="verdict-kicker">Hasil Klasifikasi Model</div>
                        <div class="verdict-headline">{pred_headline}</div>
                        {match_chip}
                    </div>
                </div>
                <div class="verdict-confidence">
                    <div class="verdict-conf-label">Keyakinan Prediksi</div>
                    <div class="verdict-conf-num">{confidence:.2f}%</div>
                </div>
            </div>
            <div class="prob-strip-labels">
                <span style="color:var(--emerald);">Asli: <span class="mono">{prob_asli * 100:.2f}%</span></span>
                <span style="color:var(--crimson);">Palsu: <span class="mono">{prob_palsu * 100:.2f}%</span></span>
            </div>
            <div class="prob-track" role="img" aria-label="Proporsi probabilitas Asli {prob_asli * 100:.1f} persen dan Palsu {prob_palsu * 100:.1f} persen">
                <div class="prob-fill-asli" style="width:{prob_asli * 100:.2f}%;"></div>
                <div class="prob-fill-palsu" style="width:{prob_palsu * 100:.2f}%;"></div>
                <div class="prob-tick" style="left:{(1.0 - palsu_threshold) * 100:.1f}%;" title="Batas ambang Palsu"></div>
            </div>
            <div class="verdict-meta-row">
                <span>Model: <strong>{MODEL_META[selected_key]['label']}</strong></span>
                <span>Pra-pemrosesan: <strong>{preproc_text}</strong></span>
                <span>Ambang Palsu: <strong class="mono">{palsu_threshold * 100:.0f}%</strong> (garis kuning)</span>
                <span>Jarak dari ambang: <strong class="mono">{margin_pct:.2f} poin %</strong></span>
            </div>
        </div>
        """
    )

    # UNIFIED VISUAL INSPECTION STAGE (specimen shown once, never duplicated)
    st.html(
        '<div class="sec-head"><h2 class="sec-title">Inspeksi Visual & Area Fokus Grad-CAM</h2>'
        '<span class="sec-note">Perbandingan citra spesimen dan peta aktivasi konvolusi terakhir</span></div>'
    )

    view_mode = st.radio(
        "Mode inspeksi visual",
        options=["Citra Spesimen & Grad-CAM", "Analisis CLAHE & Histogram Luminance"],
        horizontal=True,
        label_visibility="collapsed",
        key="inspection_view_mode",
    )

    if view_mode == "Citra Spesimen & Grad-CAM":
        col_left, col_right = st.columns(2, gap="large")
        with col_left:
            st.html(
                f'<div class="frame-label"><span>Citra Spesimen (Input)</span>'
                f'<span class="frame-tag">{pil_img.size[0]} x {pil_img.size[1]} px</span></div>'
            )
            st.image(pil_img.convert("RGB"), width="stretch")
            st.caption(f"Sumber: {source_caption}")

        with col_right:
            if show_gradcam and gradcam_overlay is not None:
                st.html(
                    f'<div class="frame-label"><span>Overlay Grad-CAM</span>'
                    f'<span class="frame-tag">alpha {cam_alpha:.2f}</span></div>'
                )
                st.image(gradcam_overlay, width="stretch")
                st.caption(
                    "Area merah dan kuning menunjukkan bagian gambar dengan kontribusi aktivasi tertinggi terhadap putusan model."
                )
            else:
                st.html(
                    f'<div class="frame-label"><span>Input Jaringan CNN</span>'
                    f'<span class="frame-tag">{IMG_SIZE} x {IMG_SIZE} px</span></div>'
                )
                st.image(processed_rgb, width="stretch")
                st.caption(f"Citra setelah pra-pemrosesan {preproc_text}. Aktifkan Grad-CAM di sidebar untuk melihat peta fokus.")

        if show_gradcam and gradcam_overlay is not None:
            with st.expander(f"Lihat citra masukan CNN ({IMG_SIZE}x{IMG_SIZE}, {preproc_text})", expanded=False):
                pc1, pc2 = st.columns([0.9, 1.4], gap="large")
                with pc1:
                    st.image(processed_rgb, width="stretch")
                with pc2:
                    st.markdown(
                        f"**Pra-pemrosesan aktif:** {preproc_text}\n\n"
                        f"Citra dinormalisasi orientasinya (EXIF), diubah ukurannya menjadi **{IMG_SIZE} x {IMG_SIZE} piksel** "
                        "menggunakan filter LANCZOS, lalu dinormalisasi dengan statistik ImageNet sebelum masuk ke CNN."
                    )
    else:
        fig_hist, rgb_clahe_vis = make_luminance_histogram_fig(pil_img, clip_limit=2.0, tile_size=8)
        col_left, col_right = st.columns(2, gap="large")
        with col_left:
            st.html('<div class="frame-label"><span>Citra RGB Asli</span><span class="frame-tag">Sebelum</span></div>')
            st.image(pil_img.convert("RGB"), width="stretch")
        with col_right:
            st.html('<div class="frame-label"><span>Hasil CLAHE (LAB-L)</span><span class="frame-tag">clip=2.0, tile=8x8</span></div>')
            st.image(rgb_clahe_vis, width="stretch")
        st.pyplot(fig_hist, width="stretch")
        plt.close(fig_hist)
        st.caption("CLAHE meratakan distribusi kanal Luminance (L) secara lokal tanpa menggeser rona warna pada kanal a dan b.")

    # Compact inline telemetry strip for active image
    stats = compute_image_stats(pil_img)
    gt_cell = ground_truth if ground_truth else "Tidak berlabel (Unggahan)"
    st.html(
        f"""
        <div class="telemetry-strip">
            <div class="telemetry-cell">
                <div class="telemetry-k">Resolusi Asli</div>
                <div class="telemetry-v">{stats['width']} x {stats['height']} px</div>
            </div>
            <div class="telemetry-cell">
                <div class="telemetry-k">Luminance (L)</div>
                <div class="telemetry-v">{stats['mean_l']} / 255</div>
            </div>
            <div class="telemetry-cell">
                <div class="telemetry-k">Kontras (SD-L)</div>
                <div class="telemetry-v">{stats['std_l']}</div>
            </div>
            <div class="telemetry-cell">
                <div class="telemetry-k">Label Aktual</div>
                <div class="telemetry-v" style="font-family:var(--font-sans);">{gt_cell}</div>
            </div>
        </div>
        """
    )

    # Action bar & 4-model cross-check
    st.html(
        '<div class="sec-head"><h2 class="sec-title">Uji Konsensus 4 Model & Ekspor Laporan</h2>'
        '<span class="sec-note">Bandingkan prediksi keempat model sekaligus atau simpan bukti uji</span></div>'
    )

    report_payload = {
        "spesimen": specimen_name,
        "sumber": source_caption,
        "label_aktual": ground_truth,
        "model_aktif": MODEL_META[selected_key]["label"],
        "pra_pemrosesan": preproc_text,
        "ambang_batas_palsu": palsu_threshold,
        "prediksi": pred_class,
        "probabilitas_asli": round(prob_asli, 6),
        "probabilitas_palsu": round(prob_palsu, 6),
    }

    a1, a2, a3 = st.columns([1.2, 1.0, 1.0], gap="medium")
    with a1:
        run_all_clicked = st.button(
            "Bandingkan Keempat Model",
            type="primary",
            width="stretch",
            key="btn_compare_all_models",
        )
    with a2:
        st.download_button(
            label="Unduh Laporan (JSON)",
            data=json.dumps(report_payload, indent=2, ensure_ascii=False),
            file_name=f"laporan_inspeksi_{Path(specimen_name).stem}.json",
            mime="application/json",
            width="stretch",
        )
    with a3:
        if show_gradcam and gradcam_overlay is not None:
            st.download_button(
                label="Unduh Grad-CAM (PNG)",
                data=pil_to_png_bytes(gradcam_overlay),
                file_name=f"gradcam_{selected_key}_{Path(specimen_name).stem}.png",
                mime="image/png",
                width="stretch",
            )
        else:
            st.button(
                "Aktifkan Grad-CAM untuk Unduh",
                disabled=True,
                width="stretch",
                key="disabled_cam_dl",
            )

    if run_all_clicked:
        st.session_state["consensus_specimen_id"] = f"{specimen_name}|{palsu_threshold:.2f}"
        rows = []
        with st.spinner("Menjalankan inferensi pada keempat model terlatih..."):
            for m_key, m_path in available_models:
                m_obj, m_ckpt = load_trained_model(str(m_path))
                m_asli_idx, m_palsu_idx = get_class_indices(m_ckpt)
                m_probs, _, _ = run_prediction(
                    pil_img,
                    m_obj,
                    m_ckpt,
                    compute_cam=False,
                    palsu_threshold=palsu_threshold,
                )
                m_asli = float(m_probs[m_asli_idx])
                m_palsu = float(m_probs[m_palsu_idx])
                m_pred = "Palsu" if m_palsu >= palsu_threshold else "Asli"
                rows.append(
                    {
                        "Model": MODEL_META[m_key]["label"],
                        "Pra-pemrosesan": MODEL_META[m_key]["preproc_short"],
                        "Putusan": m_pred,
                        "Prob. Asli (%)": round(m_asli * 100, 2),
                        "Prob. Palsu (%)": round(m_palsu * 100, 2),
                    }
                )
        st.session_state["consensus_results"] = rows

    active_sig = f"{specimen_name}|{palsu_threshold:.2f}"
    if st.session_state.get("consensus_specimen_id") == active_sig and st.session_state.get("consensus_results"):
        comp_df = pd.DataFrame(st.session_state["consensus_results"])
        palsu_votes = int((comp_df["Putusan"] == "Palsu").sum())
        asli_votes = int((comp_df["Putusan"] == "Asli").sum())
        if palsu_votes == len(comp_df):
            consensus_text = f"Konsensus penuh: {palsu_votes}/{len(comp_df)} model menyatakan Palsu"
            consensus_cls = "chip-crimson"
        elif asli_votes == len(comp_df):
            consensus_text = f"Konsensus penuh: {asli_votes}/{len(comp_df)} model menyatakan Asli"
            consensus_cls = "chip-emerald"
        else:
            consensus_text = f"Putusan terbelah: {asli_votes} Asli, {palsu_votes} Palsu"
            consensus_cls = "chip-brass"

        st.html(
            f'<div style="display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; '
            f'gap:0.5rem; margin:1rem 0 0.65rem 0;">'
            f'<span style="font-weight:700; font-size:0.96rem; color:var(--ink);">Hasil Uji Silang Keempat Model</span>'
            f'<span class="status-chip {consensus_cls}">{consensus_text}</span></div>'
        )
        cc1, cc2 = st.columns([1.05, 1.0], gap="large")
        with cc1:
            st.dataframe(comp_df, hide_index=True, width="stretch")
        with cc2:
            fig_comp = make_all_models_prob_fig(comp_df, palsu_threshold)
            st.pyplot(fig_comp, width="stretch")
            plt.close(fig_comp)


def render_evaluation_tab() -> None:
    summary_df = load_csv_if_exists(str(RESULTS_DIR / "experiment_summary.csv"))
    exp_json = load_json_if_exists(str(RESULTS_DIR / "experiment_results.json"))

    if summary_df is None or exp_json is None:
        st.warning(
            "Hasil evaluasi belum tersedia di folder results/. "
            "Jalankan python -m src.train lalu python -m src.evaluate untuk menghasilkan metrik."
        )
        return

    best_key = exp_json.get("best_model_name", "mobilenet_v2_rgb")
    best_row = get_model_summary_row(summary_df, best_key)
    best_label = MODEL_META.get(best_key, {}).get("label", best_key)

    st.html(
        '<div class="sec-head first"><h2 class="sec-title">Ringkasan Model Terbaik</h2>'
        '<span class="sec-note">Hasil evaluasi bebas kebocoran lembar uang (Group-Aware)</span></div>'
    )

    if best_row is not None:
        def _fmt_cv4_f1(model_key: str) -> str:
            r = get_model_summary_row(summary_df, model_key)
            if r is None or "cv4_f1_macro" not in r:
                return "N/A"
            return f"{r['cv4_f1_macro'] * 100:.2f}%".replace(".", ",")

        mn_rgb_f1 = _fmt_cv4_f1("mobilenet_v2_rgb")
        mn_clahe_f1 = _fmt_cv4_f1("mobilenet_v2_clahe")
        cnn_rgb_f1 = _fmt_cv4_f1("custom_cnn_rgb")
        cnn_clahe_f1 = _fmt_cv4_f1("custom_cnn_clahe")

        st.html(
            f"""
            <div class="spotlight-layout">
                <div class="panel-flat" style="margin-bottom:0; border-left:4px solid var(--emerald);">
                    <div style="display:flex; justify-content:space-between; align-items:center; gap:0.5rem; margin-bottom:0.4rem;">
                        <span class="panel-heading" style="margin:0;">{best_label}</span>
                        <span class="status-chip chip-brass">Peringkat 1 CV4</span>
                    </div>
                    <p class="panel-text">
                        Konfigurasi paling konsisten pada 4-Fold Group Cross-Validation (seluruh 200 citra unik)
                        dan Holdout Test (35 citra tak terlihat).
                    </p>
                    <div class="kpi-strip">
                        <div class="kpi-cell">
                            <div class="kpi-k">Accuracy (CV4)</div>
                            <div class="kpi-v">{best_row['cv4_acc'] * 100:.2f}%</div>
                        </div>
                        <div class="kpi-cell">
                            <div class="kpi-k">Macro F1 (CV4)</div>
                            <div class="kpi-v">{best_row['cv4_f1_macro'] * 100:.2f}%</div>
                        </div>
                        <div class="kpi-cell">
                            <div class="kpi-k">Recall Palsu</div>
                            <div class="kpi-v">{best_row['cv4_recall_palsu'] * 100:.2f}%</div>
                        </div>
                        <div class="kpi-cell">
                            <div class="kpi-k">ROC-AUC</div>
                            <div class="kpi-v">{best_row['cv4_roc_auc']:.4f}</div>
                        </div>
                    </div>
                </div>
                <div class="panel-flat" style="margin-bottom:0;">
                    <div class="panel-heading">Temuan Perbandingan RGB vs CLAHE</div>
                    <p class="panel-text" style="margin-bottom:0.6rem;">
                        Pada 4-Fold Group CV, MobileNetV2 meraih Macro F1 <strong>{mn_rgb_f1}</strong> (RGB)
                        dan <strong>{mn_clahe_f1}</strong> (CLAHE), sementara Custom CNN meraih
                        <strong>{cnn_rgb_f1}</strong> (RGB) dan <strong>{cnn_clahe_f1}</strong> (CLAHE).
                    </p>
                    <p class="panel-text">
                        Augmentasi orientasi, keseimbangan warna, dan bobot kelas minoritas pada pipeline training
                        menjaga sensitivitas deteksi uang palsu tanpa bergantung pada bias pencahayaan kamera.
                    </p>
                </div>
            </div>
            """
        )

    st.html(
        '<div class="sec-head"><h2 class="sec-title">Perbandingan Metrik Keempat Model</h2>'
        '<span class="sec-note">Pilih cakupan pengujian CV4 atau Holdout</span></div>'
    )

    metric_scope = st.radio(
        "Cakupan evaluasi",
        options=["4-Fold Group CV (200 citra unik)", "Holdout Test (35 citra)"],
        horizontal=True,
        label_visibility="collapsed",
        key="eval_scope_radio",
    )
    split_code = "cv4" if metric_scope.startswith("4-Fold") else "holdout"

    fig_bar = make_metric_comparison_fig(summary_df, split_code)
    st.pyplot(fig_bar, width="stretch")
    plt.close(fig_bar)

    if split_code == "cv4":
        cols_show = ["model", "total_params", "cv4_acc", "cv4_f1_macro", "cv4_precision_palsu", "cv4_recall_palsu", "cv4_roc_auc"]
        rename_map = {
            "model": "Model",
            "total_params": "Parameter",
            "cv4_acc": "Acc CV4",
            "cv4_f1_macro": "Macro F1",
            "cv4_precision_palsu": "Prec. Palsu",
            "cv4_recall_palsu": "Recall Palsu",
            "cv4_roc_auc": "ROC-AUC",
        }
    else:
        cols_show = ["model", "best_epoch", "train_time_sec", "test_acc", "test_f1_macro", "test_recall_palsu", "test_roc_auc"]
        rename_map = {
            "model": "Model",
            "best_epoch": "Epoch Terbaik",
            "train_time_sec": "Durasi (dtk)",
            "test_acc": "Acc Test",
            "test_f1_macro": "Macro F1",
            "test_recall_palsu": "Recall Palsu",
            "test_roc_auc": "ROC-AUC",
        }
    existing_cols = [c for c in cols_show if c in summary_df.columns]
    styled_df = summary_df[existing_cols].rename(columns=rename_map)
    st.dataframe(styled_df, hide_index=True, width="stretch")
    st.caption("Skala metrik pada tabel berada pada rentang 0 hingga 1 (sumber: results/experiment_summary.csv).")

    st.html(
        '<div class="sec-head"><h2 class="sec-title">Kurva Pelatihan per Epoch</h2>'
        '<span class="sec-note">Pantau konvergensi loss dan Macro F1 validasi</span></div>'
    )

    selected_curve_keys = st.multiselect(
        "Pilih model yang ditampilkan pada kurva",
        options=list(MODEL_META.keys()),
        default=["mobilenet_v2_rgb", "custom_cnn_clahe"],
        format_func=lambda k: MODEL_META[k]["label"],
    )
    if not selected_curve_keys:
        st.info("Pilih minimal satu konfigurasi model untuk menampilkan kurva training dan validasi.")
    else:
        fig_curve = make_learning_curve_fig(selected_curve_keys)
        if fig_curve is not None:
            st.pyplot(fig_curve, width="stretch")
            plt.close(fig_curve)
        else:
            st.warning("Berkas riwayat pelatihan (history_*.json) tidak ditemukan di folder results/.")

    st.html(
        '<div class="sec-head"><h2 class="sec-title">Galeri Confusion Matrix & Grad-CAM</h2>'
        '<span class="sec-note">Artefak evaluasi resmi dari folder results/</span></div>'
    )

    gallery_items = [
        ("eval_cm_cv4.png", "Confusion Matrix 4-Fold Group CV (200 Citra Unik)"),
        ("eval_cm_holdout.png", "Confusion Matrix Holdout Test (30 Asli, 5 Palsu)"),
        ("eval_model_comparison.png", "Perbandingan Performa 4 Konfigurasi Model (CV4)"),
        ("eval_gradcam_samples.png", "Sampel Visualisasi Grad-CAM pada Data Holdout Test"),
    ]
    g1, g2 = st.columns(2, gap="large")
    for idx, (filename, caption) in enumerate(gallery_items):
        img_path = RESULTS_DIR / filename
        target_col = g1 if idx % 2 == 0 else g2
        with target_col:
            if img_path.exists():
                st.image(str(img_path), caption=caption, width="stretch")
            else:
                st.info(f"Gambar {filename} belum tersedia di folder results/.")


def render_dataset_tab() -> None:
    audit = load_json_if_exists(str(RESULTS_DIR / "audit_summary.json"))
    splits = load_json_if_exists(str(RESULTS_DIR / "split_summary.json"))
    df_splits = load_csv_if_exists(str(SPLITS_DIR / "dataset_splits.csv"))

    if audit is None:
        st.warning("Ringkasan audit dataset belum tersedia. Jalankan python -m src.data_audit terlebih dahulu.")
        return

    st.html(
        '<div class="sec-head first"><h2 class="sec-title">Audit Integritas & Deduplikasi MD5</h2>'
        '<span class="sec-note">Pembersihan duplikat identik sebelum pemodelan</span></div>'
    )

    asli_clean = audit["class_counts_clean"].get("Asli", 0)
    palsu_clean = audit["class_counts_clean"].get("Palsu", 0)
    med_w, med_h = audit.get("resolution_median", [0, 0])

    st.html(
        f"""
        <div class="audit-ledger">
            <div class="audit-cell">
                <div class="audit-k">Berkas Mentah Awal</div>
                <div class="audit-v">{audit['raw_total']}</div>
                <div class="audit-note">180 berkas Asli dan 180 berkas Palsu sebelum audit hash.</div>
            </div>
            <div class="audit-cell">
                <div class="audit-k">Duplikat Identik (MD5)</div>
                <div class="audit-v" style="color:var(--crimson);">-{audit['duplicate_total']}</div>
                <div class="audit-note">80 duplikat pada folder 100 P dan 80 pada folder 50 P.</div>
            </div>
            <div class="audit-cell highlight">
                <div class="audit-k" style="color:var(--emerald);">Dataset Bersih Unik</div>
                <div class="audit-v" style="color:var(--emerald);">{audit['clean_total']}</div>
                <div class="audit-note">{asli_clean} Asli dan {palsu_clean} Palsu (0 berkas korup).</div>
            </div>
            <div class="audit-cell">
                <div class="audit-k">Resolusi Median</div>
                <div class="audit-v">{med_w} x {med_h}</div>
                <div class="audit-note">Format RGB sebelum diubah ke {IMG_SIZE}x{IMG_SIZE} piksel.</div>
            </div>
        </div>
        """
    )

    folder_rows = []
    for folder_name, info in audit["folders"].items():
        folder_rows.append(
            {
                "Folder Sumber": folder_name,
                "Kelas": info["class_name"],
                "Pecahan": info["denomination"],
                "File Mentah": info["raw_count"],
                "Duplikat MD5": info["duplicate_count"],
                "Citra Unik": info["unique_count"],
                "Jumlah Lembar/Grup": info["num_groups"],
            }
        )
    st.dataframe(pd.DataFrame(folder_rows), hide_index=True, width="stretch")

    if splits is not None:
        st.html(
            '<div class="sec-head"><h2 class="sec-title">Pembagian Data Group-Aware</h2>'
            '<span class="sec-note">Setiap lembar uang (5 foto) dipisahkan penuh antar partisi</span></div>'
        )
        split_view = st.radio(
            "Skema pembagian data",
            options=["Holdout Split (Train / Val / Test)", "4-Fold Group Cross-Validation"],
            horizontal=True,
            label_visibility="collapsed",
            key="split_view_radio",
        )
        if split_view.startswith("Holdout"):
            split_rows = []
            for split_name, info in splits["holdout_splits"].items():
                split_rows.append(
                    {
                        "Split": split_name.capitalize(),
                        "Total Citra": info["total"],
                        "Asli": info["Asli"],
                        "Palsu": info["Palsu"],
                        "Total Grup Lembar": info["num_groups"],
                        "Grup Palsu": ", ".join(info["palsu_groups"]),
                    }
                )
            st.dataframe(pd.DataFrame(split_rows), hide_index=True, width="stretch")
        else:
            cv_rows = []
            for fold_name, info in splits["cv_folds"].items():
                cv_rows.append(
                    {
                        "Fold": fold_name.replace("_", " ").upper(),
                        "Total Citra Uji": info["total"],
                        "Asli": info["Asli"],
                        "Palsu": info["Palsu"],
                        "Grup Palsu di Fold Ini": ", ".join(info["palsu_groups"]),
                    }
                )
            st.dataframe(pd.DataFrame(cv_rows), hide_index=True, width="stretch")

    st.html(
        '<div class="sec-head"><h2 class="sec-title">Simulasi Parameter CLAHE</h2>'
        '<span class="sec-note">Amati pengaruh Clip Limit dan Grid Tile pada kontras tanda air</span></div>'
    )

    if df_splits is not None and not df_splits.empty:
        test_only = df_splits[df_splits["split"] == "test"].reset_index(drop=True)
        c1, c2, c3 = st.columns([1.5, 1.0, 0.9], gap="medium")
        with c1:
            lab_idx = st.selectbox(
                "Pilih citra sampel",
                options=list(range(len(test_only))),
                format_func=lambda i: f"{test_only.iloc[i]['clean_filename']} ({test_only.iloc[i]['class_name']}, {test_only.iloc[i]['denomination']})",
                key="clahe_lab_sample",
            )
        with c2:
            clip_val = st.slider("Clip Limit CLAHE", min_value=1.0, max_value=6.0, value=2.0, step=0.5, key="clahe_clip_slider")
        with c3:
            tile_val = st.selectbox("Grid Tile", options=[4, 8, 16], index=1, format_func=lambda t: f"{t} x {t}", key="clahe_tile_select")

        sample_p = resolve_clean_image_path(test_only.iloc[lab_idx])
        if sample_p.exists():
            with Image.open(sample_p) as sim_img:
                sim_rgb = ImageOps.exif_transpose(sim_img).convert("RGB")
                fig_sim, sim_clahe = make_luminance_histogram_fig(sim_rgb, clip_limit=clip_val, tile_size=tile_val)
                s1, s2 = st.columns(2, gap="large")
                with s1:
                    st.html('<div class="frame-label"><span>Citra RGB Asli</span><span class="frame-tag">Sebelum</span></div>')
                    st.image(sim_rgb, width="stretch")
                with s2:
                    st.html(
                        f'<div class="frame-label"><span>Hasil CLAHE</span>'
                        f'<span class="frame-tag">clip={clip_val:.1f}, tile={tile_val}x{tile_val}</span></div>'
                    )
                    st.image(sim_clahe, width="stretch")
                st.pyplot(fig_sim, width="stretch")
                plt.close(fig_sim)
            st.caption("Model CLAHE terlatih menggunakan parameter baku clipLimit=2.0 dan tileGridSize=8x8 pada resolusi 224x224.")

    st.html(
        '<div class="sec-head"><h2 class="sec-title">Galeri Eksplorasi Data (EDA)</h2>'
        '<span class="sec-note">Visualisasi distribusi dataset Money2</span></div>'
    )
    eda_images = [
        ("eda_duplicate_audit.png", "Distribusi File Unik vs Duplikat MD5 per Folder"),
        ("eda_sample_grid.png", "Sampel Citra Area Watermark per Kategori"),
        ("eda_clahe_comparison.png", "Perbandingan RGB Standar vs CLAHE pada Kanal L (LAB)"),
        ("eda_split_distribution.png", "Distribusi Group-Aware Split (Train, Validation, Test)"),
    ]
    d1, d2 = st.columns(2, gap="large")
    for idx, (filename, caption) in enumerate(eda_images):
        img_path = RESULTS_DIR / filename
        target_col = d1 if idx % 2 == 0 else d2
        with target_col:
            if img_path.exists():
                st.image(str(img_path), caption=caption, width="stretch")


def render_methodology_tab() -> None:
    st.html(
        '<div class="sec-head first"><h2 class="sec-title">Arsitektur, Pra-pemrosesan, dan Batasan Sistem</h2>'
        '<span class="sec-note">Ringkasan teknis untuk dokumentasi dan presentasi</span></div>'
    )

    m1, m2 = st.columns([1.2, 1.0], gap="large")
    with m1:
        st.html(
            f"""
            <div class="panel-flat" style="border-left:4px solid var(--emerald);">
                <div class="panel-heading">Dua Arsitektur Pembanding</div>
                <p class="panel-text" style="margin-bottom:0.7rem;">
                    <strong>1. CustomWatermarkCNN (405.474 parameter):</strong> Empat blok konvolusi (32, 64, 128, 256 kanal)
                    dengan BatchNorm, ReLU, MaxPooling 2x2, Global Average Pooling, dan Dropout (0,4 dan 0,3)
                    untuk menekan overfitting pada dataset berukuran kecil.
                </p>
                <p class="panel-text" style="margin-bottom:0.7rem;">
                    <strong>2. MobileNetV2 Transfer Learning (2.226.434 parameter):</strong> Bobot pretrained ImageNet
                    dengan fine-tuning pada 5 blok konvolusi terakhir memakai differential learning rate dan
                    kepala klasifikasi biner (Dropout 0,4 + Linear 2 kelas).
                </p>
                <p class="panel-text">
                    <strong>Alur Pra-pemrosesan Identik:</strong> Koreksi orientasi EXIF, konversi RGB, resize LANCZOS ke
                    {IMG_SIZE}x{IMG_SIZE} piksel, opsional CLAHE pada kanal L ruang warna LAB (clipLimit=2,0, tile=8x8),
                    serta normalisasi statistik ImageNet.
                </p>
            </div>
            """
        )
        st.html(
            """
            <div class="panel-flat">
                <div class="panel-heading">Interpretabilitas Grad-CAM</div>
                <p class="panel-text">
                    Grad-CAM membaca gradien kelas prediksi terhadap peta aktivasi lapisan konvolusi terakhir
                    (<code>block4[2]</code> pada Custom CNN dan <code>features[-1]</code> pada MobileNetV2) untuk
                    memverifikasi bahwa keputusan model bertumpu pada pola tanda air, bukan latar belakang.
                </p>
            </div>
            """
        )
    with m2:
        st.html(
            """
            <div class="panel-flat" style="border-left:4px solid var(--crimson);">
                <div class="panel-heading">Ruang Lingkup & Keterbatasan</div>
                <p class="panel-text" style="margin-bottom:0.7rem;">
                    Model dilatih pada foto close-up area tanda air (watermark) uang kertas Rupiah pecahan
                    Rp 50.000 dan Rp 100.000 dalam kondisi diterawang dari dataset Money2.
                </p>
                <p class="panel-text" style="margin-bottom:0.7rem;">
                    Setelah deduplikasi MD5, dataset memiliki 20 citra palsu unik yang berasal dari 4 lembar uang palsu
                    (rasio 9:1 terhadap 180 citra Asli). Generalisasi ke pecahan lain atau foto satu lembar utuh tanpa
                    penerawangan berada di luar cakupan pelatihan.
                </p>
                <p class="panel-text">
                    <strong>Catatan Verifikasi Resmi:</strong> Aplikasi ini adalah purwarupa eksperimen Pengolahan Citra Digital
                    dan tidak menggantikan pemeriksaan resmi Bank Indonesia melalui metode 3D (Dilihat, Diraba, Diterawang)
                    serta pemeriksaan lampu UV dan tinta magnetik.
                </p>
            </div>
            """
        )


def main() -> None:
    inject_styles()

    available = list_available_models()
    if not available:
        st.error(
            "Belum ada file model terlatih di folder models/. "
            "Jalankan python -m src.data_audit lalu python -m src.train terlebih dahulu."
        )
        return

    exp_json = load_json_if_exists(str(RESULTS_DIR / "experiment_results.json"))
    audit = load_json_if_exists(str(RESULTS_DIR / "audit_summary.json"))
    summary_df = load_csv_if_exists(str(RESULTS_DIR / "experiment_summary.csv"))

    default_key = exp_json.get("best_model_name") if exp_json else available[0][0]
    keys = [k for k, _ in available]
    default_idx = keys.index(default_key) if default_key in keys else 0

    with st.sidebar:
        st.html(
            """
            <div class="sb-head">
                <div class="sb-title">Konsol Inspeksi CNN</div>
                <p class="sb-sub">Pilih model, kalibrasi ambang deteksi, dan atur peta fokus Grad-CAM.</p>
            </div>
            """
        )

        st.html('<div class="sb-group-label first">Model Klasifikasi</div>')
        selected_key = st.selectbox(
            "Model terlatih",
            options=keys,
            index=default_idx,
            format_func=lambda k: (
                f"{MODEL_META[k]['label']} [Terbaik]" if k == default_key else MODEL_META[k]["label"]
            ),
        )

        sel_row = get_model_summary_row(summary_df, selected_key)
        if sel_row is not None:
            params_fmt = f"{int(sel_row['total_params']):,}".replace(",", ".")
            st.html(
                f"""
                <div class="sb-metrics">
                    <div class="sb-metric-cell">
                        <div class="sb-metric-k">Macro F1 (CV4)</div>
                        <div class="sb-metric-v">{sel_row['cv4_f1_macro'] * 100:.1f}%</div>
                    </div>
                    <div class="sb-metric-cell">
                        <div class="sb-metric-k">Recall Palsu</div>
                        <div class="sb-metric-v">{sel_row['cv4_recall_palsu'] * 100:.1f}%</div>
                    </div>
                </div>
                """
            )
            with st.expander("Spesifikasi Model", expanded=False):
                st.html(
                    f"""
                    <div class="sb-spec-list">
                        <div class="sb-spec-row">
                            <span class="sb-spec-k">Arsitektur</span>
                            <span class="sb-spec-v">{MODEL_META[selected_key]['arch_label']}</span>
                        </div>
                        <div class="sb-spec-row">
                            <span class="sb-spec-k">Akurasi CV4</span>
                            <span class="sb-spec-v">{sel_row['cv4_acc'] * 100:.1f}%</span>
                        </div>
                        <div class="sb-spec-row">
                            <span class="sb-spec-k">Parameter</span>
                            <span class="sb-spec-v">{params_fmt}</span>
                        </div>
                    </div>
                    """
                )

        st.html('<div class="sb-group-label">Kalibrasi & Grad-CAM</div>')
        palsu_threshold = st.slider(
            "Ambang batas klasifikasi Palsu",
            min_value=0.10,
            max_value=0.90,
            value=0.50,
            step=0.05,
            help="Citra dinyatakan Palsu apabila probabilitas Palsu mencapai atau melebihi nilai ambang ini.",
        )
        show_gradcam = st.checkbox("Tampilkan overlay Grad-CAM", value=True)
        cam_alpha = st.slider(
            "Opasitas heatmap Grad-CAM",
            min_value=0.15,
            max_value=0.75,
            value=0.42,
            step=0.03,
            disabled=not show_gradcam,
            help="Mengatur ketebalan warna peta fokus di atas citra tanda air.",
        )

        st.html('<div class="sb-group-label">Panduan Pengambilan Foto</div>')
        with st.expander("Tips Foto Area Watermark", expanded=False):
            st.html(
                """
                <p class="sb-guide">
                    Ambil foto close-up khusus area tanda air (watermark) pecahan Rp 50.000 atau Rp 100.000
                    saat diterawang terhadap sumber cahaya merata. Hindari pantulan lampu langsung di atas kertas.
                </p>
                """
            )

    render_header(selected_key, palsu_threshold, audit, summary_df)

    selected_path = dict(available)[selected_key]

    tab_inspect, tab_eval, tab_data, tab_method = st.tabs(
        [
            "Uji Keaslian",
            "Evaluasi Model",
            "Audit Dataset & CLAHE",
            "Metodologi & Batasan",
        ]
    )

    with tab_inspect:
        render_classification_tab(
            selected_key=selected_key,
            selected_path=selected_path,
            available_models=available,
            show_gradcam=show_gradcam,
            cam_alpha=cam_alpha,
            palsu_threshold=palsu_threshold,
        )
    with tab_eval:
        render_evaluation_tab()
    with tab_data:
        render_dataset_tab()
    with tab_method:
        render_methodology_tab()


if __name__ == "__main__":
    main()
