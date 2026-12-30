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
    "canvas": "#F4F6F5",
    "surface": "#FFFFFF",
    "secondary": "#ECF0EE",
    "ink": "#111827",
    "muted": "#4B5563",
    "border": "#E2E8E5",
    "border_strong": "#526071",
    "emerald": "#0F5132",
    "emerald_tint": "#E8F5EE",
    "crimson": "#B42318",
    "crimson_tint": "#FEF2F2",
    "brass": "#8C5A00",
}

SVG_ICONS = {
    "model": '<span class="ui-icon icon-model" aria-hidden="true"></span>',
    "calibration": '<span class="ui-icon icon-calibration" aria-hidden="true"></span>',
    "guide": '<span class="ui-icon icon-guide" aria-hidden="true"></span>',
    "asli": '<span class="ui-icon-lg icon-asli" aria-hidden="true"></span>',
    "palsu": '<span class="ui-icon-lg icon-palsu" aria-hidden="true"></span>',
}

st.set_page_config(
    page_title="Laboratorium Verifikasi Keaslian Uang Rupiah (CNN)",
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_styles() -> None:
    st.html(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=DM+Sans:ital,opsz,wght@0,9..40,400;0,9..40,500;0,9..40,600;0,9..40,700;1,9..40,400&family=Source+Code+Pro:wght@500;600&family=Source+Serif+4:opsz,wght@8..60,600;8..60,700&display=swap');

        :root {
            --bg-canvas: #F4F6F5;
            --bg-surface: #FFFFFF;
            --bg-secondary: #ECF0EE;
            --bg-tint: #F7F9F8;
            --ink-primary: #111827;
            --ink-secondary: #4B5563;
            --border-subtle: #E2E8E5;
            --border-strong: #526071;
            --emerald: #0F5132;
            --emerald-dark: #0B3D26;
            --emerald-tint: #E8F5EE;
            --crimson: #B42318;
            --crimson-tint: #FEF2F2;
            --brass: #8C5A00;
            --brass-tint: #FEF9EC;
            --font-serif: "Source Serif 4", Georgia, "Times New Roman", serif;
            --font-sans: "DM Sans", "Segoe UI", system-ui, sans-serif;
            --font-mono: "Source Code Pro", Consolas, monospace;
        }

        html, body, .stApp {
            font-family: var(--font-sans);
            font-size: 16px;
            color: var(--ink-primary);
            -webkit-font-smoothing: antialiased;
            text-rendering: optimizeLegibility;
        }

        .stApp,
        header[data-testid="stHeader"] {
            background-color: var(--bg-canvas);
        }

        .block-container {
            padding-top: 3.6rem;
            padding-bottom: 4rem;
            max-width: 1220px;
        }

        /* Enlarge Streamlit native widget labels and captions for comfortable readability */
        .stApp label,
        .stApp [data-testid="stWidgetLabel"] p {
            font-size: 0.94rem !important;
            font-weight: 600 !important;
            color: var(--ink-primary) !important;
        }

        .stApp [data-testid="stCaptionContainer"] p {
            font-size: 0.88rem !important;
            line-height: 1.55 !important;
            color: var(--ink-secondary) !important;
        }

        .stRadio div[role="radiogroup"] label p {
            font-size: 0.95rem !important;
            font-weight: 500 !important;
        }

        /* Crisp CSS data-URI SVG icons (immune to DOMPurify SVG stripping) */
        .ui-icon {
            display: inline-block;
            width: 18px;
            height: 18px;
            flex-shrink: 0;
            background-repeat: no-repeat;
            background-position: center;
            background-size: contain;
        }

        .ui-icon-lg {
            display: inline-block;
            width: 28px;
            height: 28px;
            flex-shrink: 0;
            background-repeat: no-repeat;
            background-position: center;
            background-size: contain;
        }

        .icon-model {
            background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%230F5132' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpolygon points='12 2 2 7 12 12 22 7 12 2'/%3E%3Cpolyline points='2 17 12 22 22 17'/%3E%3Cpolyline points='2 12 12 17 22 12'/%3E%3C/svg%3E");
        }

        .icon-calibration {
            background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%230F5132' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cline x1='4' y1='21' x2='4' y2='14'/%3E%3Cline x1='4' y1='10' x2='4' y2='3'/%3E%3Cline x1='12' y1='21' x2='12' y2='12'/%3E%3Cline x1='12' y1='8' x2='12' y2='3'/%3E%3Cline x1='20' y1='21' x2='20' y2='16'/%3E%3Cline x1='20' y1='12' x2='20' y2='3'/%3E%3Cline x1='1' y1='14' x2='7' y2='14'/%3E%3Cline x1='9' y1='8' x2='15' y2='8'/%3E%3Cline x1='17' y1='16' x2='23' y2='16'/%3E%3C/svg%3E");
        }

        .icon-guide {
            background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%230F5132' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M23 19a2 2 0 0 1-2 2H3a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h4l2-3h6l2 3h4a2 2 0 0 1 2 2z'/%3E%3Ccircle cx='12' cy='13' r='4'/%3E%3C/svg%3E");
        }

        .icon-asli {
            background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%230F5132' stroke-width='2.2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z'/%3E%3Cpolyline points='9 12 11 14 15 10'/%3E%3C/svg%3E");
        }

        .icon-palsu {
            background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%23B42318' stroke-width='2.2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpolygon points='7.86 2 16.14 2 22 7.86 22 16.14 16.14 22 7.86 22 2 16.14 2 7.86 7.86 2'/%3E%3Cline x1='12' y1='8' x2='12' y2='12'/%3E%3Cline x1='12' y1='16' x2='12.01' y2='16'/%3E%3C/svg%3E");
        }

        /* Sidebar: clean, structured, breathable console */
        section[data-testid="stSidebar"] {
            background-color: var(--bg-secondary);
            border-right: 1px solid var(--border-subtle);
        }

        section[data-testid="stSidebar"] .block-container {
            padding-top: 1.5rem;
            padding-left: 1.25rem;
            padding-right: 1.25rem;
            padding-bottom: 2rem;
        }

        .sidebar-brand {
            padding-bottom: 1.15rem;
            margin-bottom: 0.5rem;
            border-bottom: 1px solid var(--border-subtle);
        }

        .sidebar-brand-accent {
            width: 36px;
            height: 4px;
            border-radius: 2px;
            background-color: var(--emerald);
            margin-bottom: 0.7rem;
        }

        .sidebar-brand-title {
            font-family: var(--font-serif);
            font-size: 1.32rem;
            font-weight: 700;
            letter-spacing: -0.015em;
            color: var(--ink-primary);
            line-height: 1.25;
            margin: 0;
        }

        .sidebar-brand-sub {
            font-size: 0.9rem;
            color: var(--ink-secondary);
            margin-top: 0.35rem;
            line-height: 1.55;
        }

        .sidebar-section-head {
            display: flex;
            align-items: center;
            gap: 0.55rem;
            font-size: 0.92rem;
            font-weight: 700;
            color: var(--emerald);
            margin: 1.55rem 0 0.7rem 0;
            padding-top: 1rem;
            border-top: 1px solid var(--border-subtle);
        }

        .sidebar-section-head.first {
            margin-top: 0.75rem;
            padding-top: 0;
            border-top: none;
        }

        .sidebar-kpi-strip {
            display: grid;
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: 0.55rem;
            margin: 0.65rem 0 0.75rem 0;
        }

        .sidebar-kpi-box {
            background-color: var(--bg-surface);
            border: 1px solid var(--border-subtle);
            border-radius: 8px;
            padding: 0.6rem 0.7rem;
        }

        .sidebar-kpi-label {
            font-size: 0.78rem;
            color: var(--ink-secondary);
            margin-bottom: 0.15rem;
        }

        .sidebar-kpi-val {
            font-family: var(--font-mono);
            font-variant-numeric: tabular-nums;
            font-size: 0.98rem;
            font-weight: 600;
            color: var(--emerald);
        }

        .sidebar-detail-list {
            display: flex;
            flex-direction: column;
            gap: 0.4rem;
            font-size: 0.88rem;
        }

        .sidebar-detail-row {
            display: flex;
            justify-content: space-between;
            gap: 0.5rem;
            padding: 0.2rem 0;
        }

        .sidebar-detail-k {
            color: var(--ink-secondary);
        }

        .sidebar-detail-v {
            font-family: var(--font-mono);
            font-variant-numeric: tabular-nums;
            font-weight: 600;
            color: var(--ink-primary);
            text-align: right;
        }

        .sidebar-guide-copy {
            font-size: 0.9rem;
            color: var(--ink-secondary);
            line-height: 1.62;
            margin: 0;
        }

        /* Clean, streamlined laboratory masthead */
        .masthead {
            background-color: var(--bg-surface);
            border: 1px solid var(--border-subtle);
            border-top: 4px solid var(--emerald);
            border-radius: 14px;
            padding: 1.5rem 1.85rem;
            margin-bottom: 1.5rem;
            box-shadow: 0 1px 3px rgba(17, 24, 39, 0.04);
        }

        .masthead-grid {
            display: grid;
            grid-template-columns: minmax(0, 1.8fr) minmax(260px, 1fr);
            gap: 1.5rem;
            align-items: center;
        }

        .masthead-title {
            font-family: var(--font-serif);
            font-size: clamp(1.65rem, 2.4vw, 2.2rem);
            font-weight: 700;
            letter-spacing: -0.02em;
            color: var(--ink-primary);
            line-height: 1.18;
            margin: 0 0 0.45rem 0;
        }

        .masthead-desc {
            font-size: 0.98rem;
            color: var(--ink-secondary);
            line-height: 1.6;
            margin: 0 0 0.75rem 0;
            max-width: 64ch;
        }

        .masthead-meta-line {
            display: flex;
            flex-wrap: wrap;
            gap: 0.45rem 1.25rem;
            font-size: 0.88rem;
            color: var(--ink-secondary);
        }

        .masthead-fact-num {
            font-family: var(--font-mono);
            font-variant-numeric: tabular-nums;
            font-weight: 600;
            color: var(--ink-primary);
        }

        .engine-status-pill {
            background-color: var(--bg-tint);
            border: 1px solid var(--border-subtle);
            border-radius: 10px;
            padding: 0.95rem 1.15rem;
        }

        .engine-status-top {
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 0.5rem;
            margin-bottom: 0.35rem;
        }

        .engine-status-label {
            font-size: 0.8rem;
            font-weight: 600;
            color: var(--ink-secondary);
        }

        .engine-status-name {
            font-family: var(--font-serif);
            font-size: 1.12rem;
            font-weight: 600;
            color: var(--ink-primary);
            margin-bottom: 0.4rem;
        }

        .engine-status-sub {
            font-size: 0.86rem;
            color: var(--ink-secondary);
        }

        /* Functional status badges */
        .tag-functional {
            display: inline-flex;
            align-items: center;
            font-size: 0.8rem;
            font-weight: 600;
            padding: 0.2rem 0.6rem;
            border-radius: 6px;
            border: 1px solid;
            line-height: 1.35;
        }

        .tag-emerald {
            background-color: var(--emerald-tint);
            color: var(--emerald);
            border-color: var(--emerald);
        }

        .tag-crimson {
            background-color: var(--crimson-tint);
            color: var(--crimson);
            border-color: var(--crimson);
        }

        .tag-brass {
            background-color: var(--brass-tint);
            color: var(--brass);
            border-color: var(--brass);
        }

        /* Clean, breathable section headers */
        .section-head {
            display: flex;
            align-items: baseline;
            gap: 0.7rem;
            margin: 2.1rem 0 1.15rem 0;
            padding-bottom: 0.55rem;
            border-bottom: 1px solid var(--border-subtle);
        }

        .section-head.compact-top {
            margin-top: 1.1rem;
        }

        .section-num {
            font-family: var(--font-mono);
            font-variant-numeric: tabular-nums;
            font-size: 0.9rem;
            font-weight: 600;
            color: var(--emerald);
        }

        .section-title {
            font-family: var(--font-serif);
            font-size: clamp(1.3rem, 1.8vw, 1.55rem);
            font-weight: 700;
            letter-spacing: -0.015em;
            color: var(--ink-primary);
            margin: 0;
        }

        .sub-step-label {
            font-size: 0.84rem;
            font-weight: 700;
            color: var(--emerald);
            margin: 1rem 0 0.35rem 0;
        }

        .sub-step-label.first {
            margin-top: 0;
        }

        /* HERO FOCAL POINT: Forensic Verdict Panel */
        .verdict-card {
            border-radius: 16px;
            padding: 1.85rem 2rem;
            border: 2px solid;
            margin: 0.75rem 0 1.75rem 0;
            box-shadow: 0 4px 20px rgba(17, 24, 39, 0.06);
        }

        .verdict-asli {
            background-color: var(--emerald-tint);
            border-color: var(--emerald);
        }

        .verdict-palsu {
            background-color: var(--crimson-tint);
            border-color: var(--crimson);
        }

        .verdict-top {
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            align-items: center;
            gap: 1.25rem;
            margin-bottom: 1.35rem;
        }

        .verdict-status-row {
            display: flex;
            align-items: center;
            gap: 0.85rem;
        }

        .verdict-icon-wrap {
            width: 52px;
            height: 52px;
            border-radius: 12px;
            display: flex;
            align-items: center;
            justify-content: center;
            flex-shrink: 0;
            background-color: var(--bg-surface);
            border: 1.5px solid;
        }

        .verdict-asli .verdict-icon-wrap {
            color: var(--emerald);
            border-color: var(--emerald);
        }

        .verdict-palsu .verdict-icon-wrap {
            color: var(--crimson);
            border-color: var(--crimson);
        }

        .verdict-kicker {
            font-size: 0.9rem;
            font-weight: 600;
            color: var(--ink-secondary);
            margin-bottom: 0.15rem;
        }

        .verdict-headline {
            font-family: var(--font-serif);
            font-size: clamp(1.75rem, 2.8vw, 2.35rem);
            font-weight: 700;
            letter-spacing: -0.02em;
            line-height: 1.12;
            margin: 0;
        }

        .verdict-asli .verdict-headline {
            color: var(--emerald);
        }

        .verdict-palsu .verdict-headline {
            color: var(--crimson);
        }

        .verdict-score-block {
            background-color: var(--bg-surface);
            border: 1px solid var(--border-subtle);
            border-radius: 12px;
            padding: 0.85rem 1.35rem;
            text-align: right;
            min-width: 195px;
        }

        .verdict-score-label {
            font-size: 0.84rem;
            font-weight: 600;
            color: var(--ink-secondary);
            margin-bottom: 0.15rem;
        }

        .verdict-score-num {
            font-family: var(--font-mono);
            font-variant-numeric: tabular-nums;
            font-size: clamp(2.1rem, 3.2vw, 2.75rem);
            font-weight: 600;
            line-height: 1.05;
            color: var(--ink-primary);
        }

        .verdict-asli .verdict-score-num {
            color: var(--emerald);
        }

        .verdict-palsu .verdict-score-num {
            color: var(--crimson);
        }

        /* Clean, spacious probability bar */
        .prob-bar-wrap {
            background-color: var(--bg-surface);
            border: 1px solid var(--border-subtle);
            border-radius: 10px;
            padding: 1rem 1.15rem;
        }

        .prob-bar-labels {
            display: flex;
            justify-content: space-between;
            gap: 0.75rem;
            font-size: 0.96rem;
            font-weight: 600;
            margin-bottom: 0.55rem;
        }

        .prob-bar-track {
            position: relative;
            height: 16px;
            border-radius: 8px;
            background-color: var(--bg-secondary);
            display: flex;
            overflow: hidden;
        }

        .prob-seg-asli {
            background-color: var(--emerald);
            height: 100%;
        }

        .prob-seg-palsu {
            background-color: var(--crimson);
            height: 100%;
        }

        .prob-threshold-marker {
            position: absolute;
            top: 0;
            bottom: 0;
            width: 3px;
            background-color: var(--brass);
            box-shadow: 0 0 0 1.5px var(--bg-surface);
        }

        .verdict-support-meta {
            display: flex;
            flex-wrap: wrap;
            gap: 0.45rem 1.5rem;
            font-size: 0.86rem;
            color: var(--ink-secondary);
            margin-top: 1rem;
            padding-top: 0.85rem;
            border-top: 1px solid rgba(17, 24, 39, 0.08);
        }

        .mono-val {
            font-family: var(--font-mono);
            font-variant-numeric: tabular-nums;
            font-weight: 600;
            color: var(--ink-primary);
        }

        /* Minimalist cards & dossier */
        .surface-panel {
            background-color: var(--bg-surface);
            border: 1px solid var(--border-subtle);
            border-radius: 12px;
            padding: 1.35rem 1.5rem;
            margin-bottom: 1rem;
        }

        .surface-panel-accent {
            background-color: var(--bg-surface);
            border: 1px solid var(--border-subtle);
            border-top: 3px solid var(--emerald);
            border-radius: 12px;
            padding: 1.35rem 1.5rem;
            margin-bottom: 1rem;
        }

        .surface-panel code,
        .surface-panel-accent code {
            font-family: var(--font-mono);
            font-size: 0.88em;
            background-color: var(--bg-tint);
            color: var(--emerald);
            padding: 0.12rem 0.4rem;
            border-radius: 5px;
            border: 1px solid var(--border-subtle);
        }

        .panel-title {
            font-family: var(--font-serif);
            font-size: 1.2rem;
            font-weight: 700;
            color: var(--ink-primary);
            margin: 0 0 0.5rem 0;
        }

        .panel-copy {
            font-size: 0.97rem;
            color: var(--ink-secondary);
            line-height: 1.68;
            margin: 0;
        }

        /* Simplified specimen dossier */
        .dossier-header-row {
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            align-items: center;
            gap: 0.5rem;
            margin-bottom: 0.35rem;
        }

        .dossier-source {
            font-size: 0.92rem;
            color: var(--ink-secondary);
            margin: 0 0 0.9rem 0;
            word-break: break-word;
        }

        .meta-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(135px, 1fr));
            gap: 0.75rem;
            padding-top: 0.85rem;
            border-top: 1px solid var(--border-subtle);
        }

        .meta-item {
            padding: 0.25rem 0;
        }

        .meta-item-k {
            font-size: 0.82rem;
            color: var(--ink-secondary);
        }

        .meta-item-v {
            font-family: var(--font-mono);
            font-variant-numeric: tabular-nums;
            font-size: 0.96rem;
            font-weight: 600;
            color: var(--ink-primary);
            margin-top: 0.15rem;
        }

        /* Visual Inspection comparison headers */
        .compare-card-head {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 0.65rem;
            background-color: var(--bg-surface);
            border: 1px solid var(--border-subtle);
            border-radius: 10px;
            padding: 0.75rem 1rem;
            margin-bottom: 0.55rem;
        }

        .compare-card-title {
            font-size: 0.98rem;
            font-weight: 700;
            color: var(--ink-primary);
        }

        .compare-card-badge {
            font-family: var(--font-mono);
            font-size: 0.8rem;
            font-weight: 600;
            color: var(--emerald);
            background-color: var(--emerald-tint);
            padding: 0.18rem 0.55rem;
            border-radius: 5px;
            white-space: nowrap;
        }

        /* Tab 2 & Tab 3 clean KPI cards */
        .spotlight-grid {
            display: grid;
            grid-template-columns: minmax(0, 1.35fr) minmax(0, 1fr);
            gap: 1.25rem;
            margin-bottom: 1.25rem;
        }

        .kpi-row {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 0.7rem;
            margin-top: 1rem;
        }

        .kpi-tile {
            background-color: var(--bg-tint);
            border: 1px solid var(--border-subtle);
            border-radius: 10px;
            padding: 0.8rem 0.9rem;
        }

        .kpi-label {
            font-size: 0.83rem;
            color: var(--ink-secondary);
        }

        .kpi-num {
            font-family: var(--font-mono);
            font-variant-numeric: tabular-nums;
            font-size: clamp(1.2rem, 1.65vw, 1.48rem);
            font-weight: 600;
            color: var(--emerald);
            margin-top: 0.22rem;
        }

        /* Audit flow horizontal ledger */
        .audit-flow {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 0.9rem;
            margin: 0.9rem 0 1.4rem 0;
        }

        .audit-step {
            background-color: var(--bg-surface);
            border: 1px solid var(--border-subtle);
            border-radius: 12px;
            padding: 1.1rem 1.2rem;
        }

        .audit-step-highlight {
            background-color: var(--emerald-tint);
            border: 1.5px solid var(--emerald);
            border-radius: 12px;
            padding: 1.1rem 1.2rem;
        }

        .audit-step-k {
            font-size: 0.86rem;
            color: var(--ink-secondary);
            font-weight: 600;
        }

        .audit-step-v {
            font-family: var(--font-mono);
            font-variant-numeric: tabular-nums;
            font-size: clamp(1.35rem, 2vw, 1.7rem);
            font-weight: 600;
            color: var(--ink-primary);
            margin: 0.3rem 0;
        }

        .audit-step-note {
            font-size: 0.88rem;
            color: var(--ink-secondary);
            line-height: 1.55;
        }

        /* Empty state callout */
        .empty-bench {
            background-color: var(--bg-surface);
            border: 1.5px dashed var(--border-strong);
            border-radius: 12px;
            padding: 1.85rem 1.65rem;
            margin: 0.5rem 0 1rem 0;
        }

        .empty-bench-title {
            font-family: var(--font-serif);
            font-size: 1.28rem;
            font-weight: 700;
            color: var(--ink-primary);
            margin: 0 0 0.5rem 0;
        }

        .empty-bench-copy {
            font-size: 0.97rem;
            color: var(--ink-secondary);
            line-height: 1.65;
            margin: 0;
        }

        /* Clean Streamlit native controls */
        div[data-baseweb="select"] > div {
            background-color: var(--bg-surface) !important;
            border-color: var(--border-subtle) !important;
            border-radius: 9px !important;
            min-height: 44px;
            font-size: 0.94rem !important;
        }

        div[data-baseweb="select"] > div:hover {
            border-color: var(--border-strong) !important;
        }

        section[data-testid="stFileUploaderDropzone"] {
            background-color: var(--bg-surface) !important;
            border: 1.5px dashed var(--border-strong) !important;
            border-radius: 12px !important;
            padding: 1.2rem !important;
        }

        div[data-testid="stExpander"] {
            background-color: var(--bg-surface);
            border: 1px solid var(--border-subtle);
            border-radius: 10px;
        }

        /* Primary Navigation Tabs: clean, modern, high clarity */
        .stTabs [data-baseweb="tab-list"],
        .stTabs [role="tablist"] {
            gap: 0.45rem;
            background-color: var(--bg-secondary);
            padding: 0.4rem;
            border-radius: 12px;
            border: 1px solid var(--border-subtle);
            margin-bottom: 0.75rem;
            overflow-x: auto;
        }

        .stTabs [data-baseweb="tab"],
        .stTabs [role="tab"] {
            min-height: 46px;
            border-radius: 8px;
            padding: 0.55rem 1.2rem;
            font-weight: 600;
            font-size: 0.95rem;
            color: var(--ink-secondary);
            white-space: nowrap;
            transition: background-color 140ms ease, color 140ms ease;
        }

        .stTabs [data-baseweb="tab"]:hover,
        .stTabs [role="tab"]:hover {
            color: var(--ink-primary);
            background-color: rgba(255, 255, 255, 0.65);
        }

        .stTabs [aria-selected="true"] {
            background-color: var(--bg-surface) !important;
            color: var(--emerald) !important;
            border: 1.5px solid var(--emerald) !important;
            box-shadow: 0 2px 6px rgba(17, 24, 39, 0.06);
        }

        .stButton > button, .stDownloadButton > button {
            min-height: 44px;
            border-radius: 9px;
            font-weight: 600;
            font-size: 0.92rem;
            padding-left: 0.65rem;
            padding-right: 0.65rem;
            background-color: var(--bg-surface);
            color: var(--ink-primary);
            border: 1px solid var(--border-strong);
            transition: background-color 140ms ease, border-color 140ms ease, color 140ms ease;
        }

        .stButton > button:hover, .stDownloadButton > button:hover {
            background-color: var(--bg-tint);
            border-color: var(--emerald);
            color: var(--emerald);
        }

        .stButton > button[kind="primary"],
        .stButton > button[data-testid="stBaseButton-primary"] {
            background-color: var(--emerald);
            color: var(--bg-surface);
            border-color: var(--emerald);
        }

        .stButton > button[kind="primary"]:hover,
        .stButton > button[data-testid="stBaseButton-primary"]:hover {
            background-color: var(--emerald-dark);
            border-color: var(--emerald-dark);
            color: var(--bg-surface);
        }

        button:focus-visible,
        [tabindex]:focus-visible,
        input:focus-visible,
        select:focus-visible {
            outline: 2.5px solid var(--emerald) !important;
            outline-offset: 2px !important;
        }

        /* Laptop & Tablet breakpoint */
        @media (max-width: 960px) {
            .masthead-grid,
            .spotlight-grid {
                grid-template-columns: 1fr;
            }
            .kpi-row {
                grid-template-columns: repeat(2, minmax(0, 1fr));
            }
            .block-container {
                padding-left: 1.25rem;
                padding-right: 1.25rem;
            }
            .stButton > button {
                padding-left: 0.35rem;
                padding-right: 0.35rem;
                font-size: 0.84rem;
            }
        }

        /* Mobile breakpoint */
        @media (max-width: 640px) {
            .block-container {
                padding-top: 3.5rem;
                padding-left: 0.9rem;
                padding-right: 0.9rem;
            }
            .masthead {
                padding: 1.2rem 1.1rem;
            }
            .verdict-card {
                padding: 1.25rem 1.15rem;
            }
            .verdict-score-block {
                text-align: left;
                width: 100%;
            }
            .meta-grid {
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
    ax.tick_params(colors=PALETTE["ink"], labelsize=9)
    ax.grid(axis="y", color=PALETTE["border"], linestyle="--", linewidth=0.7, alpha=0.75)
    ax.set_axisbelow(True)


def make_luminance_histogram_fig(pil_img: Image.Image, clip_limit: float = 2.0, tile_size: int = 8):
    rgb = np.array(pil_img.convert("RGB"))
    rgb_clahe = apply_clahe_rgb(rgb, clip_limit=clip_limit, tile_grid_size=(tile_size, tile_size))

    l_orig = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)[:, :, 0].ravel()
    l_enh = cv2.cvtColor(rgb_clahe, cv2.COLOR_RGB2LAB)[:, :, 0].ravel()

    fig, ax = plt.subplots(figsize=(6.8, 3.3), dpi=130)
    fig.patch.set_facecolor(PALETTE["canvas"])
    style_matplotlib_ax(ax)

    bins = np.linspace(0, 255, 48)
    ax.hist(
        l_orig,
        bins=bins,
        density=True,
        alpha=0.45,
        color=PALETTE["muted"],
        edgecolor=PALETTE["ink"],
        linewidth=0.6,
        label=f"Asli (SD={np.std(l_orig):.1f})",
    )
    ax.hist(
        l_enh,
        bins=bins,
        density=True,
        alpha=0.52,
        color=PALETTE["emerald"],
        edgecolor=PALETTE["emerald"],
        linewidth=0.8,
        label=f"CLAHE clip={clip_limit:.1f}, tile={tile_size}x{tile_size} (SD={np.std(l_enh):.1f})",
    )
    ax.set_title(
        "Distribusi Luminance (Kanal L pada Ruang LAB) Sebelum vs Sesudah CLAHE",
        fontsize=10.5,
        fontweight="bold",
        color=PALETTE["ink"],
        pad=10,
    )
    ax.set_xlabel("Intensitas Luminance (0 = gelap, 255 = terang)", fontsize=9, color=PALETTE["ink"])
    ax.set_ylabel("Kepadatan Piksel", fontsize=9, color=PALETTE["ink"])
    ax.legend(frameon=True, facecolor=PALETTE["surface"], edgecolor=PALETTE["border"], fontsize=8.5)
    fig.tight_layout()
    return fig, rgb_clahe


def make_metric_comparison_fig(summary_df: pd.DataFrame, split_mode: str):
    fig, ax = plt.subplots(figsize=(7.6, 3.6), dpi=130)
    fig.patch.set_facecolor(PALETTE["canvas"])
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
    ax.set_xticklabels(models, fontsize=9, color=PALETTE["ink"])
    ax.set_ylim(0, 114)
    ax.set_ylabel("Skor (%)", fontsize=9.5, color=PALETTE["ink"])
    ax.set_title(title, fontsize=10.5, fontweight="bold", color=PALETTE["ink"], pad=12)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.14),
        ncol=3,
        frameon=True,
        facecolor=PALETTE["surface"],
        edgecolor=PALETTE["border"],
        fontsize=8.8,
    )
    fig.tight_layout()
    return fig


def make_learning_curve_fig(model_keys: list[str]):
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.5), dpi=130)
    fig.patch.set_facecolor(PALETTE["canvas"])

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

        axes[0].plot(epochs, hist["train_loss"], linestyle="--", marker="o", markersize=3.5, color=color, alpha=0.65, label=f"{short_name} (Train)")
        axes[0].plot(epochs, hist["val_loss"], linestyle="-", marker="s", markersize=4, linewidth=1.8, color=color, label=f"{short_name} (Val)")

        axes[1].plot(epochs, [v * 100 for v in hist["train_acc"]], linestyle="--", marker="o", markersize=3.5, color=color, alpha=0.65, label=f"{short_name} (Train Acc)")
        axes[1].plot(epochs, [v * 100 for v in hist["val_f1_macro"]], linestyle="-", marker="s", markersize=4, linewidth=1.8, color=color, label=f"{short_name} (Val F1)")

    if not plotted_any:
        plt.close(fig)
        return None

    axes[0].set_title("Penurunan Loss Training vs Validasi per Epoch", fontsize=9.8, fontweight="bold", color=PALETTE["ink"])
    axes[0].set_xlabel("Epoch", fontsize=8.8)
    axes[0].set_ylabel("Cross-Entropy Loss", fontsize=8.8)
    axes[0].legend(frameon=True, facecolor=PALETTE["surface"], edgecolor=PALETTE["border"], fontsize=7.5)

    axes[1].set_title("Akurasi Training vs Macro F1 Validasi per Epoch", fontsize=9.8, fontweight="bold", color=PALETTE["ink"])
    axes[1].set_xlabel("Epoch", fontsize=8.8)
    axes[1].set_ylabel("Skor (%)", fontsize=8.8)
    axes[1].set_ylim(0, 108)
    axes[1].legend(frameon=True, facecolor=PALETTE["surface"], edgecolor=PALETTE["border"], fontsize=7.5)

    fig.tight_layout()
    return fig


def make_all_models_prob_fig(results_df: pd.DataFrame, palsu_threshold: float):
    fig, ax = plt.subplots(figsize=(7.2, 2.9), dpi=130)
    fig.patch.set_facecolor(PALETTE["canvas"])
    style_matplotlib_ax(ax)

    y = np.arange(len(results_df))
    probs_palsu = results_df["Prob. Palsu (%)"].values
    bar_colors = [PALETTE["crimson"] if p >= palsu_threshold * 100 else PALETTE["emerald"] for p in probs_palsu]

    bars = ax.barh(y, probs_palsu, color=bar_colors, height=0.52)
    ax.axvline(palsu_threshold * 100, color=PALETTE["brass"], linestyle="--", linewidth=1.8, label=f"Ambang Palsu ({palsu_threshold * 100:.0f}%)")

    for bar, val in zip(bars, probs_palsu):
        ax.text(min(val + 1.8, 95), bar.get_y() + bar.get_height() / 2, f"{val:.2f}%", va="center", fontsize=8.5, color=PALETTE["ink"], fontweight="bold")

    ax.set_yticks(y)
    ax.set_yticklabels(results_df["Model"].tolist(), fontsize=8.6)
    ax.set_xlim(0, 105)
    ax.set_xlabel("Probabilitas Kelas Palsu (%)", fontsize=8.8)
    ax.set_title("Perbandingan Probabilitas Palsu dari Keempat Model pada Citra Aktif", fontsize=9.8, fontweight="bold", color=PALETTE["ink"], pad=8)
    ax.legend(loc="lower right", frameon=True, facecolor=PALETTE["surface"], edgecolor=PALETTE["border"], fontsize=8.2)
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


def render_masthead(
    selected_key: str,
    default_key: str,
    palsu_threshold: float,
    audit: dict | None,
    summary_df: pd.DataFrame | None,
) -> None:
    meta = MODEL_META[selected_key]
    row = get_model_summary_row(summary_df, selected_key)
    cv4_f1 = f"{row['cv4_f1_macro'] * 100:.2f}%" if row else "N/A"
    clean_total = audit["clean_total"] if audit else 200
    asli_total = audit["class_counts_clean"].get("Asli", 0) if audit else 180
    palsu_total = audit["class_counts_clean"].get("Palsu", 0) if audit else 20
    best_tag = (
        '<span class="tag-functional tag-brass">Model Terbaik CV4</span>'
        if selected_key == default_key
        else '<span class="tag-functional tag-emerald">Aktif</span>'
    )

    st.html(
        f"""
        <div class="masthead">
            <div class="masthead-grid">
                <div>
                    <h1 class="masthead-title">Laboratorium Verifikasi Keaslian Uang Rupiah</h1>
                    <p class="masthead-desc">
                        Inspeksi citra tanda air (watermark) pecahan Rp 50.000 dan Rp 100.000 berbasis Custom CNN
                        dan MobileNetV2 dengan analisis kontras CLAHE serta peta aktivasi Grad-CAM.
                    </p>
                    <div class="masthead-meta-line">
                        <span>Dataset bersih: <span class="masthead-fact-num">{clean_total}</span> citra ({asli_total} Asli, {palsu_total} Palsu)</span>
                        <span>Model terlatih: <span class="masthead-fact-num">4</span></span>
                        <span>Validasi: <span class="masthead-fact-num">Group-Aware 4-Fold CV</span></span>
                    </div>
                </div>
                <div class="engine-status-pill">
                    <div class="engine-status-top">
                        <span class="engine-status-label">Model Aktif</span>
                        {best_tag}
                    </div>
                    <div class="engine-status-name">{meta['label']}</div>
                    <div class="engine-status-sub">
                        {meta['preproc_short']} &middot; Ambang Palsu <span class="mono-val">{palsu_threshold:.2f}</span> &middot; CV4 F1 <span class="mono-val">{cv4_f1}</span>
                    </div>
                </div>
            </div>
        </div>
        """
    )


def _reset_holdout_filters() -> None:
    st.session_state["holdout_class_filter"] = "Semua"
    st.session_state["holdout_denom_filter"] = "Semua"


def _pick_holdout_sample(filename: str) -> None:
    st.session_state["holdout_sample_select"] = filename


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

    st.html(
        '<div class="section-head compact-top"><span class="section-num">01</span>'
        '<h2 class="section-title">Pemilihan Spesimen Citra</h2></div>'
    )

    col_input, col_dossier = st.columns([1.3, 1.0], gap="large")

    pil_img = None
    source_caption = ""
    specimen_name = ""
    ground_truth = None
    ground_truth_class = None

    with col_input:
        st.html('<div class="sub-step-label first">A. Sumber Gambar</div>')
        input_mode = st.radio(
            "Pilih sumber citra uji",
            options=["Gunakan sampel data uji (Holdout Test)", "Unggah foto uang sendiri"],
            horizontal=True,
            label_visibility="collapsed",
            key="input_mode_radio",
        )

        if input_mode == "Unggah foto uang sendiri":
            st.html('<div class="sub-step-label">B. Unggah Citra Watermark</div>')
            uploaded = st.file_uploader(
                "Unggah foto close-up area watermark uang Rupiah (JPG atau PNG)",
                type=["jpg", "jpeg", "png"],
                help="Gunakan foto area tanda air (watermark) pecahan Rp 50.000 atau Rp 100.000 saat diterawang.",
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
            if test_df is None or test_df.empty:
                st.error(
                    "Data uji holdout tidak ditemukan di data/splits/dataset_splits.csv. "
                    "Jalankan python -m src.data_audit terlebih dahulu."
                )
                return

            st.html('<div class="sub-step-label">B. Filter Kelas & Pecahan</div>')
            f_col1, f_col2 = st.columns(2, gap="medium")
            with f_col1:
                class_filter = st.selectbox(
                    "Filter kelas aktual",
                    options=["Semua", "Asli", "Palsu"],
                    key="holdout_class_filter",
                )
            with f_col2:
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
                    "Tidak ada sampel holdout yang cocok dengan kombinasi filter kelas dan pecahan tersebut. "
                    "Pada split holdout, seluruh 5 sampel kelas Palsu berasal dari pecahan Rp 50.000 (grup 50P_1)."
                )
                st.button(
                    "Reset Filter Sampel Holdout",
                    key="reset_holdout_filter",
                    on_click=_reset_holdout_filters,
                )
                return

            st.html('<div class="sub-step-label">C. Pilih Spesimen Uji</div>')
            filenames = filtered_df["clean_filename"].tolist()
            label_map = {
                row["clean_filename"]: f"{row['clean_filename']} ({row['class_name']}, {row['denomination']}, grup {row['group_id']})"
                for _, row in filtered_df.iterrows()
            }
            if st.session_state.get("holdout_sample_select") not in filenames:
                st.session_state["holdout_sample_select"] = filenames[0]

            selected_filename = st.selectbox(
                f"Daftar spesimen ({len(filenames)} tersedia)",
                options=filenames,
                format_func=lambda fn: label_map.get(fn, fn),
                key="holdout_sample_select",
            )

            # Quick-pick representative specimens (up to 4) for single-click inspection during demo
            quick_df = filtered_df.head(4)
            st.caption("Pilihan cepat dari filter aktif:")
            q_cols = st.columns(len(quick_df), gap="small")
            for idx_q, (_, q_row) in enumerate(quick_df.iterrows()):
                q_path = resolve_clean_image_path(q_row)
                q_fname = q_row["clean_filename"]
                with q_cols[idx_q]:
                    if q_path.exists():
                        st.image(str(q_path), width="stretch")
                    is_active = q_fname == selected_filename
                    btn_label = f"{q_row['class_name']} #{idx_q + 1}"
                    st.button(
                        btn_label,
                        key=f"quick_pick_{q_fname}",
                        type="primary" if is_active else "secondary",
                        width="stretch",
                        on_click=_pick_holdout_sample,
                        args=(q_fname,),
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

    with col_dossier:
        if pil_img is None:
            st.html(
                """
                <div class="empty-bench">
                    <div class="empty-bench-title">Menunggu Spesimen Citra</div>
                    <p class="empty-bench-copy">
                        Belum ada gambar yang dipilih. Unggah foto close-up area tanda air (watermark)
                        pecahan Rp 50.000 atau Rp 100.000 di panel kiri, atau gunakan sampel data uji
                        <em>Holdout Test</em> untuk mulai memeriksa.
                    </p>
                </div>
                """
            )
            return

        stats = compute_image_stats(pil_img)
        gt_badge = ""
        if ground_truth:
            gt_tag_class = "tag-emerald" if ground_truth_class == "Asli" else "tag-crimson"
            gt_badge = f'<span class="tag-functional {gt_tag_class}">Aktual: {ground_truth}</span>'

        st.html(
            f"""
            <div class="surface-panel-accent" style="margin-bottom:0.7rem;">
                <div class="dossier-header-row">
                    <span class="panel-title" style="margin:0;">Ringkasan Citra Aktif</span>
                    {gt_badge}
                </div>
                <p class="dossier-source">{source_caption}</p>
                <div class="meta-grid">
                    <div class="meta-item">
                        <div class="meta-item-k">Resolusi</div>
                        <div class="meta-item-v">{stats['width']} x {stats['height']} px</div>
                    </div>
                    <div class="meta-item">
                        <div class="meta-item-k">Rasio Aspek</div>
                        <div class="meta-item-v">{stats['aspect']} : 1</div>
                    </div>
                    <div class="meta-item">
                        <div class="meta-item-k">Luminance (L)</div>
                        <div class="meta-item-v">{stats['mean_l']} / 255</div>
                    </div>
                    <div class="meta-item">
                        <div class="meta-item-k">Kontras (SD-L)</div>
                        <div class="meta-item-v">{stats['std_l']}</div>
                    </div>
                </div>
            </div>
            """
        )
        st.image(pil_img.convert("RGB"), caption=f"Pratinjau spesimen: {specimen_name}", width="stretch")

    # Run inference on selected model
    with st.spinner(f"Menjalankan inferensi {MODEL_META[selected_key]['label']} dan menghitung aktivasi spasial..."):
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
                "Periksa kembali kelengkapan checkpoint model di folder models/."
            )
            return

    asli_idx, palsu_idx = get_class_indices(ckpt)
    prob_asli = float(probs[asli_idx])
    prob_palsu = float(probs[palsu_idx])
    pred_is_palsu = prob_palsu >= palsu_threshold
    pred_class = "Palsu" if pred_is_palsu else "Asli"
    pred_headline = "PALSU (Terindikasi Tidak Asli)" if pred_is_palsu else "ASLI (Terverifikasi Asli)"
    confidence = (prob_palsu if pred_is_palsu else prob_asli) * 100.0
    margin_pct = abs(prob_palsu - palsu_threshold) * 100.0
    card_class = "verdict-palsu" if pred_is_palsu else "verdict-asli"
    verdict_icon = SVG_ICONS["palsu"] if pred_is_palsu else SVG_ICONS["asli"]
    preproc_text = "CLAHE (LAB Luminance)" if ckpt.get("use_clahe") else "RGB Standar (Tanpa CLAHE)"

    match_html = ""
    if ground_truth_class is not None:
        is_correct = pred_class == ground_truth_class
        match_tag = "tag-emerald" if is_correct else "tag-crimson"
        match_text = "Sesuai Label Aktual" if is_correct else "Berbeda dari Label Aktual"
        match_html = f'<span class="tag-functional {match_tag}" style="margin-top:0.5rem;">{match_text}</span>'

    # HERO FOCAL POINT: Classification Result
    st.html(
        '<div class="section-head"><span class="section-num">02</span>'
        '<h2 class="section-title">Hasil Klasifikasi Keaslian</h2></div>'
    )

    st.html(
        f"""
        <div class="verdict-card {card_class}">
            <div class="verdict-top">
                <div class="verdict-status-row">
                    <div class="verdict-icon-wrap">{verdict_icon}</div>
                    <div>
                        <div class="verdict-kicker">Status Prediksi Model</div>
                        <div class="verdict-headline">{pred_headline}</div>
                        {match_html}
                    </div>
                </div>
                <div class="verdict-score-block">
                    <div class="verdict-score-label">Keyakinan Prediksi</div>
                    <div class="verdict-score-num">{confidence:.2f}%</div>
                </div>
            </div>
            <div class="prob-bar-wrap">
                <div class="prob-bar-labels">
                    <span style="color:var(--emerald);">Probabilitas Asli: <span class="mono-val" style="color:var(--emerald);">{prob_asli * 100:.2f}%</span></span>
                    <span style="color:var(--crimson);">Probabilitas Palsu: <span class="mono-val" style="color:var(--crimson);">{prob_palsu * 100:.2f}%</span></span>
                </div>
                <div class="prob-bar-track" role="img" aria-label="Proporsi probabilitas Asli {prob_asli * 100:.1f} persen dan Palsu {prob_palsu * 100:.1f} persen">
                    <div class="prob-seg-asli" style="width:{prob_asli * 100:.2f}%;"></div>
                    <div class="prob-seg-palsu" style="width:{prob_palsu * 100:.2f}%;"></div>
                    <div class="prob-threshold-marker" style="left:{(1.0 - palsu_threshold) * 100:.1f}%;" title="Batas keputusan ambang Palsu"></div>
                </div>
            </div>
            <div class="verdict-support-meta">
                <span>Model: <strong style="color:var(--ink-primary);">{MODEL_META[selected_key]['label']}</strong></span>
                <span>Pra-pemrosesan: <strong style="color:var(--ink-primary);">{preproc_text}</strong></span>
                <span>Ambang Palsu: <span class="mono-val">{palsu_threshold * 100:.0f}%</span> (garis kuningan)</span>
                <span>Jarak dari ambang: <span class="mono-val">{margin_pct:.2f} poin %</span></span>
            </div>
        </div>
        """
    )

    # Visual Inspection Workbench: clear side-by-side comparison of Original vs Grad-CAM
    st.html(
        '<div class="section-head"><span class="section-num">03</span>'
        '<h2 class="section-title">Meja Inspeksi Visual & Grad-CAM</h2></div>'
    )

    view_mode = st.radio(
        "Mode tampilan inspeksi",
        options=["Perbandingan Citra Asli & Grad-CAM", "Analisis Histogram Luminance & CLAHE"],
        horizontal=True,
        key="inspection_view_mode",
    )

    if view_mode == "Perbandingan Citra Asli & Grad-CAM":
        cmp_col1, cmp_col2 = st.columns(2, gap="large")
        with cmp_col1:
            st.html(
                '<div class="compare-card-head">'
                '<span class="compare-card-title">Citra Asli (Input)</span>'
                '<span class="compare-card-badge">CITRA ASLI</span>'
                '</div>'
            )
            st.image(pil_img.convert("RGB"), width="stretch")
            st.caption(f"Resolusi asli {pil_img.size[0]} x {pil_img.size[1]} piksel sebelum diubah ukurannya ke {IMG_SIZE}x{IMG_SIZE}.")

        with cmp_col2:
            if show_gradcam and gradcam_overlay is not None:
                st.html(
                    f'<div class="compare-card-head">'
                    f'<span class="compare-card-title">Hasil Overlay Grad-CAM</span>'
                    f'<span class="compare-card-badge">GRAD-CAM (alpha {cam_alpha:.2f})</span>'
                    f'</div>'
                )
                st.image(gradcam_overlay, width="stretch")
                st.caption(
                    "Area merah hingga kuning menunjukkan bagian citra dengan kontribusi aktivasi tertinggi terhadap putusan model."
                )
            else:
                st.html(
                    f'<div class="compare-card-head">'
                    f'<span class="compare-card-title">Input ke Jaringan CNN ({IMG_SIZE}x{IMG_SIZE})</span>'
                    f'<span class="compare-card-badge">PRA-PEMROSESAN</span>'
                    f'</div>'
                )
                st.image(processed_rgb, width="stretch")
                st.caption(
                    f"Hasil pra-pemrosesan {preproc_text}. Aktifkan Grad-CAM di sidebar untuk menampilkan peta aktivasi."
                )

        if show_gradcam and gradcam_overlay is not None:
            with st.expander(f"Lihat Tahap Pra-pemrosesan Input CNN ({IMG_SIZE}x{IMG_SIZE}, {preproc_text})", expanded=False):
                prep_c1, prep_c2 = st.columns([1.0, 1.35], gap="large")
                with prep_c1:
                    st.image(processed_rgb, caption=f"Tensor input {IMG_SIZE}x{IMG_SIZE} ({preproc_text})", width="stretch")
                with prep_c2:
                    st.markdown(
                        f"**Tahap Pra-pemrosesan Aktif:** {preproc_text}\n\n"
                        f"Citra asli diubah ukurannya menjadi **{IMG_SIZE} x {IMG_SIZE} piksel** dan dinormalisasi "
                        "menggunakan statistik ImageNet sebelum masuk ke lapisan konvolusi model."
                    )
    else:
        c_left, c_right = st.columns(2, gap="large")
        fig_hist, rgb_clahe_vis = make_luminance_histogram_fig(pil_img, clip_limit=2.0, tile_size=8)
        with c_left:
            st.html(
                '<div class="compare-card-head">'
                '<span class="compare-card-title">Citra RGB Asli</span>'
                '<span class="compare-card-badge">SEBELUM</span>'
                '</div>'
            )
            st.image(pil_img.convert("RGB"), width="stretch")
        with c_right:
            st.html(
                '<div class="compare-card-head">'
                '<span class="compare-card-title">Pratinjau CLAHE (clip=2.0, tile=8x8)</span>'
                '<span class="compare-card-badge">SESUDAH</span>'
                '</div>'
            )
            st.image(rgb_clahe_vis, width="stretch")
        st.pyplot(fig_hist, width="stretch")
        plt.close(fig_hist)
        st.caption(
            "CLAHE meratakan distribusi kanal Luminance (L) secara lokal tanpa menggeser rona warna pada kanal a dan b."
        )

    # Action bar: Export inspection report, download Grad-CAM, and run 4-model cross-check
    st.html(
        '<div class="section-head"><span class="section-num">04</span>'
        '<h2 class="section-title">Ekspor Bukti & Uji Konsensus 4 Model</h2></div>'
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

    act_col1, act_col2, act_col3 = st.columns([1.15, 1.0, 1.0], gap="medium")
    with act_col1:
        run_all_clicked = st.button(
            "Bandingkan Keempat Model pada Citra Ini",
            type="primary",
            width="stretch",
            key="btn_compare_all_models",
        )
    with act_col2:
        st.download_button(
            label="Unduh Laporan Inspeksi (JSON)",
            data=json.dumps(report_payload, indent=2, ensure_ascii=False),
            file_name=f"laporan_inspeksi_{Path(specimen_name).stem}.json",
            mime="application/json",
            width="stretch",
        )
    with act_col3:
        if show_gradcam and gradcam_overlay is not None:
            st.download_button(
                label="Unduh Overlay Grad-CAM (PNG)",
                data=pil_to_png_bytes(gradcam_overlay),
                file_name=f"gradcam_{selected_key}_{Path(specimen_name).stem}.png",
                mime="image/png",
                width="stretch",
            )
        else:
            st.button(
                "Aktifkan Grad-CAM di Sidebar untuk Unduh",
                disabled=True,
                width="stretch",
                key="disabled_cam_dl",
            )

    if run_all_clicked:
        st.session_state["consensus_specimen_id"] = f"{specimen_name}|{palsu_threshold:.2f}"
        rows = []
        with st.spinner("Menjalankan inferensi serentak pada keempat checkpoint model..."):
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
            consensus_text = f"Konsensus penuh ({palsu_votes}/{len(comp_df)} model mengindikasikan Palsu)"
            consensus_tag = "tag-crimson"
        elif asli_votes == len(comp_df):
            consensus_text = f"Konsensus penuh ({asli_votes}/{len(comp_df)} model menyatakan Asli)"
            consensus_tag = "tag-emerald"
        else:
            consensus_text = f"Putusan terbelah ({asli_votes} Asli, {palsu_votes} Palsu pada ambang {palsu_threshold:.2f})"
            consensus_tag = "tag-brass"

        st.html(
            f"""
            <div class="surface-panel" style="margin-top:0.85rem;">
                <div style="display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:0.5rem; margin-bottom:0.5rem;">
                    <span class="panel-title" style="margin:0;">Hasil Uji Silang Keempat Model</span>
                    <span class="tag-functional {consensus_tag}">{consensus_text}</span>
                </div>
            </div>
            """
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
        '<div class="section-head"><span class="section-num">01</span>'
        '<h2 class="section-title">Ringkasan Model Terbaik & Temuan Eksperimen</h2></div>'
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
            <div class="spotlight-grid">
                <div class="surface-panel-accent" style="margin-bottom:0;">
                    <div style="display:flex; justify-content:space-between; align-items:center; gap:0.5rem; margin-bottom:0.45rem;">
                        <span class="panel-title" style="margin:0;">{best_label}</span>
                        <span class="tag-functional tag-brass">Peringkat 1 (4-Fold CV)</span>
                    </div>
                    <p class="panel-copy">
                        Konfigurasi dengan performa paling stabil pada evaluasi Group-Aware 4-Fold Cross-Validation
                        (seluruh 200 citra unik) dan Holdout Test (35 citra).
                    </p>
                    <div class="kpi-row">
                        <div class="kpi-tile">
                            <div class="kpi-label">Accuracy (CV4)</div>
                            <div class="kpi-num">{best_row['cv4_acc'] * 100:.2f}%</div>
                        </div>
                        <div class="kpi-tile">
                            <div class="kpi-label">Macro F1 (CV4)</div>
                            <div class="kpi-num">{best_row['cv4_f1_macro'] * 100:.2f}%</div>
                        </div>
                        <div class="kpi-tile">
                            <div class="kpi-label">Recall Palsu (CV4)</div>
                            <div class="kpi-num">{best_row['cv4_recall_palsu'] * 100:.2f}%</div>
                        </div>
                        <div class="kpi-tile">
                            <div class="kpi-label">ROC-AUC (CV4)</div>
                            <div class="kpi-num">{best_row['cv4_roc_auc']:.4f}</div>
                        </div>
                    </div>
                </div>
                <div class="surface-panel" style="margin-bottom:0;">
                    <div class="panel-title">Catatan Analitis RGB vs CLAHE</div>
                    <p class="panel-copy" style="margin-bottom:0.6rem;">
                        Transfer learning MobileNetV2 jauh lebih stabil dibanding Custom CNN pada dataset berukuran kecil
                        (CV4 Macro F1: <strong>{mn_rgb_f1}</strong> pada RGB dan <strong>{mn_clahe_f1}</strong> pada CLAHE,
                        dibanding Custom CNN sebesar <strong>{cnn_rgb_f1}</strong> RGB dan <strong>{cnn_clahe_f1}</strong> CLAHE).
                    </p>
                    <p class="panel-copy">
                        Penguatan augmentasi orientasi, keseimbangan warna, dan pencahayaan pada pipeline pelatihan membantu
                        menjaga sensitivitas deteksi uang palsu tanpa bergantung pada bias warna kamera.
                    </p>
                </div>
            </div>
            """
        )

    st.html(
        '<div class="section-head"><span class="section-num">02</span>'
        '<h2 class="section-title">Perbandingan Metrik Interaktif</h2></div>'
    )

    metric_scope = st.radio(
        "Cakupan evaluasi yang ditampilkan",
        options=["4-Fold Group CV (200 citra unik)", "Holdout Test (35 citra)"],
        horizontal=True,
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
    st.caption("Nilai desimal pada kolom metrik berada pada skala 0 hingga 1 (sumber: results/experiment_summary.csv).")

    st.html(
        '<div class="section-head"><span class="section-num">03</span>'
        '<h2 class="section-title">Eksplorator Kurva Pelatihan (Per Epoch)</h2></div>'
    )

    selected_curve_keys = st.multiselect(
        "Pilih satu atau beberapa model untuk membandingkan dinamika training dan validasi",
        options=list(MODEL_META.keys()),
        default=["mobilenet_v2_rgb", "custom_cnn_rgb"],
        format_func=lambda k: MODEL_META[k]["label"],
    )
    if not selected_curve_keys:
        st.info("Pilih minimal satu konfigurasi model di atas untuk menampilkan kurva loss dan akurasi per epoch.")
    else:
        fig_curve = make_learning_curve_fig(selected_curve_keys)
        if fig_curve is not None:
            st.pyplot(fig_curve, width="stretch")
            plt.close(fig_curve)
        else:
            st.warning("Berkas riwayat pelatihan (history_*.json) tidak ditemukan di folder results/.")

    st.html(
        '<div class="section-head"><span class="section-num">04</span>'
        '<h2 class="section-title">Galeri Artefak Evaluasi Resmi</h2></div>'
    )

    gallery_items = [
        ("eval_cm_cv4.png", "Confusion Matrix 4-Fold Group CV (Seluruh 200 Citra Unik)"),
        ("eval_cm_holdout.png", "Confusion Matrix Holdout Test (30 Asli, 5 Palsu)"),
        ("eval_model_comparison.png", "Grafik Ringkas Perbandingan Model (4-Fold Group CV)"),
        ("eval_gradcam_samples.png", "Sampel Visualisasi Grad-CAM pada Data Holdout Test"),
    ]
    g_col1, g_col2 = st.columns(2, gap="large")
    for idx, (filename, caption) in enumerate(gallery_items):
        img_path = RESULTS_DIR / filename
        target_col = g_col1 if idx % 2 == 0 else g_col2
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
        '<div class="section-head"><span class="section-num">01</span>'
        '<h2 class="section-title">Audit Integritas & Deduplikasi MD5</h2></div>'
    )

    asli_clean = audit["class_counts_clean"].get("Asli", 0)
    palsu_clean = audit["class_counts_clean"].get("Palsu", 0)
    med_w, med_h = audit.get("resolution_median", [0, 0])

    st.html(
        f"""
        <div class="audit-flow">
            <div class="audit-step">
                <div class="audit-step-k">Berkas Mentah Awal</div>
                <div class="audit-step-v">{audit['raw_total']}</div>
                <div class="audit-step-note">Terdiri dari 180 Asli dan 180 Palsu sebelum pemeriksaan hash.</div>
            </div>
            <div class="audit-step">
                <div class="audit-step-k">Duplikat Identik (MD5)</div>
                <div class="audit-step-v" style="color:var(--crimson);">-{audit['duplicate_total']}</div>
                <div class="audit-step-note">Seluruh duplikat ditemukan pada folder 100 P (80) dan 50 P (80).</div>
            </div>
            <div class="audit-step-highlight">
                <div class="audit-step-k" style="color:var(--emerald);">Dataset Bersih Unik</div>
                <div class="audit-step-v" style="color:var(--emerald);">{audit['clean_total']}</div>
                <div class="audit-step-note">{asli_clean} citra Asli dan {palsu_clean} citra Palsu (0 berkas korup).</div>
            </div>
            <div class="audit-step">
                <div class="audit-step-k">Resolusi Median Citra</div>
                <div class="audit-step-v">{med_w} x {med_h}</div>
                <div class="audit-step-note">Seluruh 200 citra berformat RGB sebelum resize ke {IMG_SIZE}x{IMG_SIZE} px.</div>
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
            '<div class="section-head"><span class="section-num">02</span>'
            '<h2 class="section-title">Pembagian Data Group-Aware (Bebas Kebocoran Lembar)</h2></div>'
        )
        split_view = st.radio(
            "Pilih skema pembagian data",
            options=["Holdout Split (Train / Val / Test)", "4-Fold Group Cross-Validation"],
            horizontal=True,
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
        st.caption(
            "Setiap lembar uang (5 foto per lembar) ditempatkan sepenuhnya dalam satu partisi agar citra dari lembar yang sama tidak bocor antara train dan test."
        )

    # Interactive CLAHE Sandbox
    st.html(
        '<div class="section-head"><span class="section-num">03</span>'
        '<h2 class="section-title">Eksplorator Parameter CLAHE Secara Langsung</h2></div>'
    )

    if df_splits is not None and not df_splits.empty:
        test_only = df_splits[df_splits["split"] == "test"].reset_index(drop=True)
        c_ctrl1, c_ctrl2, c_ctrl3 = st.columns([1.4, 1.0, 1.0])
        with c_ctrl1:
            lab_idx = st.selectbox(
                "Pilih citra sampel untuk simulasi CLAHE",
                options=list(range(len(test_only))),
                format_func=lambda i: f"{test_only.iloc[i]['clean_filename']} ({test_only.iloc[i]['class_name']}, {test_only.iloc[i]['denomination']})",
                key="clahe_lab_sample",
            )
        with c_ctrl2:
            clip_val = st.slider("Clip Limit CLAHE", min_value=1.0, max_value=6.0, value=2.0, step=0.5, key="clahe_clip_slider")
        with c_ctrl3:
            tile_val = st.selectbox("Ukuran Grid Tile", options=[4, 8, 16], index=1, format_func=lambda t: f"{t} x {t}", key="clahe_tile_select")

        sample_p = resolve_clean_image_path(test_only.iloc[lab_idx])
        if sample_p.exists():
            with Image.open(sample_p) as sim_img:
                sim_rgb = sim_img.convert("RGB")
                fig_sim, sim_clahe = make_luminance_histogram_fig(sim_rgb, clip_limit=clip_val, tile_size=tile_val)
                s_col1, s_col2 = st.columns(2, gap="large")
                with s_col1:
                    st.html(
                        '<div class="compare-card-head">'
                        '<span class="compare-card-title">Citra Asli (RGB)</span>'
                        '<span class="compare-card-badge">ASLI</span>'
                        '</div>'
                    )
                    st.image(sim_rgb, width="stretch")
                with s_col2:
                    st.html(
                        f'<div class="compare-card-head">'
                        f'<span class="compare-card-title">Hasil CLAHE (clip={clip_val:.1f}, tile={tile_val}x{tile_val})</span>'
                        f'<span class="compare-card-badge">CLAHE</span>'
                        f'</div>'
                    )
                    st.image(sim_clahe, width="stretch")
                st.pyplot(fig_sim, width="stretch")
                plt.close(fig_sim)
            st.caption(
                "Catatan: model CLAHE terlatih menggunakan parameter baku clipLimit=2.0 dan tileGridSize=8x8. "
                "Panel ini disediakan agar pengguna dapat mengamati sensitivitas tekstur tanda air terhadap parameter CLAHE."
            )

    st.html(
        '<div class="section-head"><span class="section-num">04</span>'
        '<h2 class="section-title">Galeri Visualisasi Eksplorasi Data (EDA)</h2></div>'
    )
    eda_images = [
        ("eda_duplicate_audit.png", "Distribusi File Unik vs Duplikat MD5 per Folder"),
        ("eda_sample_grid.png", "Sampel Citra Area Watermark per Kategori"),
        ("eda_clahe_comparison.png", "Perbandingan Citra RGB Standar vs CLAHE pada Kanal Luminance (LAB)"),
        ("eda_split_distribution.png", "Distribusi Group-Aware Split (Train, Validation, Test)"),
    ]
    d_col1, d_col2 = st.columns(2, gap="large")
    for idx, (filename, caption) in enumerate(eda_images):
        img_path = RESULTS_DIR / filename
        target_col = d_col1 if idx % 2 == 0 else d_col2
        with target_col:
            if img_path.exists():
                st.image(str(img_path), caption=caption, width="stretch")


def render_methodology_tab() -> None:
    st.html(
        '<div class="section-head"><span class="section-num">01</span>'
        '<h2 class="section-title">Arsitektur Model & Alur Pengolahan Citra</h2></div>'
    )

    m_col1, m_col2 = st.columns([1.15, 1.0], gap="large")
    with m_col1:
        st.html(
            f"""
            <div class="surface-panel-accent">
                <div class="panel-title">Dua Arsitektur Pembanding</div>
                <p class="panel-copy" style="margin-bottom:0.75rem;">
                    <strong>1. CustomWatermarkCNN (405.474 parameter):</strong> Empat blok konvolusi (32, 64, 128, 256 kanal)
                    dengan BatchNorm, ReLU, MaxPooling 2x2, Global Average Pooling, dan classifier berlapis Dropout (0,4 dan 0,3)
                    untuk menekan overfitting pada dataset berukuran kecil.
                </p>
                <p class="panel-copy" style="margin-bottom:0.75rem;">
                    <strong>2. MobileNetV2 Transfer Learning (2.226.434 parameter):</strong> Bobot pretrained ImageNet dengan
                    fine-tuning pada 4 blok konvolusi terakhir dan kepala klasifikasi biner (Dropout 0,3 + Linear 2 kelas).
                </p>
                <p class="panel-copy">
                    <strong>Alur Pra-pemrosesan:</strong> Konversi RGB, opsional CLAHE pada kanal L ruang warna LAB
                    (clipLimit=2,0, tile=8x8), resize ke {IMG_SIZE}x{IMG_SIZE} piksel, serta normalisasi rata-rata dan standar deviasi ImageNet.
                </p>
            </div>
            """
        )
        st.html(
            """
            <div class="surface-panel">
                <div class="panel-title">Interpretabilitas dengan Grad-CAM</div>
                <p class="panel-copy">
                    Gradient-weighted Class Activation Mapping (Grad-CAM) membaca gradien kelas prediksi terhadap feature map
                    lapisan konvolusi terakhir (<code>block4[2]</code> pada Custom CNN dan <code>features[-1]</code> pada MobileNetV2)
                    untuk memverifikasi apakah model benar-benar berfokus pada area tanda air pahlawan dan bukan latar belakang.
                </p>
            </div>
            """
        )
    with m_col2:
        st.html(
            """
            <div class="surface-panel" style="border-top:3px solid var(--crimson);">
                <div class="panel-title">Ruang Lingkup & Keterbatasan Sistem</div>
                <p class="panel-copy" style="margin-bottom:0.7rem;">
                    Model dilatih secara spesifik pada citra close-up area tanda air (watermark) uang kertas Rupiah pecahan
                    Rp 50.000 dan Rp 100.000 dalam kondisi diterawang dari dataset Money2.
                </p>
                <p class="panel-copy" style="margin-bottom:0.7rem;">
                    Setelah deduplikasi MD5, jumlah citra palsu unik berjumlah 20 foto yang berasal dari 4 lembar uang palsu.
                    Karena variasi pencahayaan dan jenis cetakan palsu terbatas pada dataset tersebut, generalisasi ke pecahan lain
                    atau kondisi foto penuh tanpa penerawangan belum teruji.
                </p>
                <p class="panel-copy">
                    <strong>Catatan Verifikasi Resmi:</strong> Aplikasi ini merupakan perangkat eksperimen mata kuliah
                    Pengolahan Citra Digital dan tidak menggantikan standar pemeriksaan keaslian Bank Indonesia melalui metode
                    3D (Dilihat, Diraba, Diterawang) serta pengujian lampu UV dan detektor tinta magnetik.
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
            <div class="sidebar-brand">
                <div class="sidebar-brand-accent"></div>
                <div class="sidebar-brand-title">Konsol Inspeksi CNN</div>
                <div class="sidebar-brand-sub">
                    Kontrol model, ambang prediksi, dan visualisasi Grad-CAM.
                </div>
            </div>
            """
        )

        st.html(
            f'<div class="sidebar-section-head first">{SVG_ICONS["model"]}<span>Pengaturan Model</span></div>'
        )
        selected_key = st.selectbox(
            "Pilih model terlatih",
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
                <div class="sidebar-kpi-strip">
                    <div class="sidebar-kpi-box">
                        <div class="sidebar-kpi-label">Macro F1 (CV4)</div>
                        <div class="sidebar-kpi-val">{sel_row['cv4_f1_macro']*100:.1f}%</div>
                    </div>
                    <div class="sidebar-kpi-box">
                        <div class="sidebar-kpi-label">Recall Palsu</div>
                        <div class="sidebar-kpi-val">{sel_row['cv4_recall_palsu']*100:.1f}%</div>
                    </div>
                </div>
                """
            )
            with st.expander("Spesifikasi Lengkap Model", expanded=False):
                st.html(
                    f"""
                    <div class="sidebar-detail-list">
                        <div class="sidebar-detail-row">
                            <span class="sidebar-detail-k">Arsitektur</span>
                            <span class="sidebar-detail-v">{MODEL_META[selected_key]['arch_label']}</span>
                        </div>
                        <div class="sidebar-detail-row">
                            <span class="sidebar-detail-k">Akurasi CV4</span>
                            <span class="sidebar-detail-v">{sel_row['cv4_acc']*100:.1f}%</span>
                        </div>
                        <div class="sidebar-detail-row">
                            <span class="sidebar-detail-k">Parameter</span>
                            <span class="sidebar-detail-v">{params_fmt}</span>
                        </div>
                    </div>
                    """
                )

        st.html(
            f'<div class="sidebar-section-head">{SVG_ICONS["calibration"]}<span>Kalibrasi & Grad-CAM</span></div>'
        )
        palsu_threshold = st.slider(
            "Ambang batas klasifikasi Palsu",
            min_value=0.10,
            max_value=0.90,
            value=0.50,
            step=0.05,
            help="Citra dinyatakan Palsu apabila probabilitas kelas Palsu mencapai atau melebihi nilai ambang ini.",
        )
        show_gradcam = st.checkbox("Tampilkan overlay Grad-CAM", value=True)
        cam_alpha = st.slider(
            "Transparansi peta Grad-CAM (alpha)",
            min_value=0.15,
            max_value=0.75,
            value=0.42,
            step=0.03,
            disabled=not show_gradcam,
            help="Mengatur intensitas warna heatmap di atas citra watermark.",
        )

        st.html(
            f'<div class="sidebar-section-head">{SVG_ICONS["guide"]}<span>Panduan Pengambilan Citra</span></div>'
        )
        with st.expander("Tips Foto Area Watermark", expanded=False):
            st.html(
                """
                <p class="sidebar-guide-copy">
                    Gunakan foto close-up area tanda air (watermark) pecahan Rp 50.000 atau Rp 100.000
                    yang diterawang terhadap sumber cahaya merata. Hindari pantulan lampu langsung di atas kertas.
                </p>
                """
            )

    render_masthead(selected_key, default_key, palsu_threshold, audit, summary_df)

    selected_path = dict(available)[selected_key]

    tab_inspect, tab_eval, tab_data, tab_method = st.tabs(
        [
            "Meja Inspeksi Citra",
            "Evaluasi & Komparasi Model",
            "Audit Dataset & Lab CLAHE",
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
