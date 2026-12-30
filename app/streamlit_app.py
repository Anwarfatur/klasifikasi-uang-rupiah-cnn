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
from sklearn.metrics import confusion_matrix

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import CLASS_NAMES, IMG_SIZE, MODELS_DIR, RESULTS_DIR, SPLITS_DIR
from src.gradcam import GradCAM, overlay_gradcam
from src.models import build_model, get_target_conv_layer
from src.preprocessing import apply_clahe_rgb, preprocess_pil_image

MODEL_META = {
    "mobilenet_v2_rgb": {
        "label": "MobileNetV2 (RGB)",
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
        "label": "Custom CNN (RGB)",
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

NAV_PAGES = [
    ("uji", "Uji Keaslian"),
    ("evaluasi", "Evaluasi Model"),
    ("dataset", "Dataset & CLAHE"),
    ("metodologi", "Metodologi"),
]
NAV_SLUG_TO_LABEL = dict(NAV_PAGES)
NAV_LABEL_TO_SLUG = {label: slug for slug, label in NAV_PAGES}

PALETTE = {
    "primary": "#064E3B",
    "primary_dark": "#04382A",
    "accent": "#059669",
    "bg": "#F8FAFC",
    "sidebar_bg": "#F1F5F9",
    "surface": "#FFFFFF",
    "ink": "#0F172A",
    "muted": "#64748B",
    "muted_strong": "#475569",
    "border": "#E2E8F0",
    "border_strong": "#94A3B8",
    "success": "#16A34A",
    "success_text": "#15803D",
    "success_tint": "#F0FDF4",
    "danger": "#DC2626",
    "danger_text": "#B91C1C",
    "danger_tint": "#FEF2F2",
    "warning": "#D97706",
    "warning_text": "#B45309",
    "warning_tint": "#FFFBEB",
}

SVG_ICONS = {
    "asli": '<span class="rc-verdict-icon rc-icon-asli" aria-hidden="true"></span>',
    "palsu": '<span class="rc-verdict-icon rc-icon-palsu" aria-hidden="true"></span>',
    "upload": '<span class="rc-empty-icon" aria-hidden="true"></span>',
}

st.set_page_config(
    page_title="RupiahCheck | Klasifikasi Keaslian Uang Rupiah CNN",
    layout="wide",
    initial_sidebar_state="auto",
)


def inject_styles() -> None:
    st.html(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@500;600&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

        :root {
            --primary: #064E3B;
            --primary-dark: #04382A;
            --accent: #059669;
            --bg: #F8FAFC;
            --sidebar-bg: #F1F5F9;
            --surface: #FFFFFF;
            --ink: #0F172A;
            --muted: #64748B;
            --muted-strong: #475569;
            --border: #E2E8F0;
            --border-strong: #94A3B8;
            --success: #16A34A;
            --success-text: #15803D;
            --success-tint: #F0FDF4;
            --danger: #DC2626;
            --danger-text: #B91C1C;
            --danger-tint: #FEF2F2;
            --warning: #D97706;
            --warning-text: #B45309;
            --warning-tint: #FFFBEB;
            --radius-card: 12px;
            --radius-ctrl: 10px;
            --font-sans: "Plus Jakarta Sans", "Inter", "Segoe UI", system-ui, -apple-system, sans-serif;
            --font-mono: "IBM Plex Mono", Consolas, monospace;
        }

        html, body, .stApp {
            font-family: var(--font-sans);
            font-size: 15px;
            color: var(--ink);
            background-color: var(--bg);
            -webkit-font-smoothing: antialiased;
            text-rendering: optimizeLegibility;
            overflow-x: hidden;
        }

        header[data-testid="stHeader"] {
            background-color: var(--bg);
        }

        .block-container {
            padding-top: 4.4rem !important;
            padding-bottom: 3rem !important;
            padding-left: 2rem !important;
            padding-right: 2rem !important;
            max-width: 1280px;
            width: 100%;
            box-sizing: border-box;
        }

        [data-testid="stMain"],
        [data-testid="stMainBlockContainer"],
        [data-testid="stVerticalBlock"],
        [data-testid="stHorizontalBlock"],
        .stElementContainer {
            min-width: 0;
            max-width: 100%;
        }

        /* Consistent readable native widget labels */
        .stApp label,
        .stApp [data-testid="stWidgetLabel"] p {
            font-family: var(--font-sans) !important;
            font-size: 0.9rem !important;
            font-weight: 600 !important;
            color: var(--ink) !important;
        }

        .stApp [data-testid="stCaptionContainer"] p {
            font-size: 0.8125rem !important;
            line-height: 1.55 !important;
            color: var(--muted-strong) !important;
        }

        /* Sidebar */
        section[data-testid="stSidebar"] {
            background-color: var(--sidebar-bg);
            border-right: 1px solid var(--border);
        }

        section[data-testid="stSidebar"] .block-container {
            padding-top: 1.5rem;
            padding-left: 1.25rem;
            padding-right: 1.25rem;
            padding-bottom: 2rem;
        }

        .rc-sb-brand {
            display: flex;
            align-items: center;
            gap: 0.75rem;
            padding-bottom: 1rem;
            margin-bottom: 1rem;
            border-bottom: 1px solid var(--border);
        }

        .rc-logo-mark {
            width: 36px;
            height: 36px;
            border-radius: 10px;
            background-color: var(--primary);
            color: #FFFFFF;
            font-family: var(--font-sans);
            font-weight: 700;
            font-size: 0.9rem;
            letter-spacing: -0.02em;
            display: inline-flex;
            align-items: center;
            justify-content: center;
            flex-shrink: 0;
        }

        .rc-sb-name {
            font-size: 1.05rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            color: var(--ink);
            line-height: 1.2;
        }

        .rc-sb-tag {
            font-size: 0.78rem;
            color: var(--muted-strong);
            margin-top: 0.1rem;
        }

        .rc-sb-section {
            font-size: 0.78rem;
            font-weight: 700;
            color: var(--primary);
            margin: 1.25rem 0 0.5rem 0;
        }

        .rc-sb-guide {
            background-color: var(--surface);
            border: 1px solid var(--border);
            border-radius: var(--radius-ctrl);
            padding: 0.85rem 1rem;
            margin: 0.5rem 0 1rem 0;
        }

        .rc-sb-guide-title {
            font-size: 0.84rem;
            font-weight: 700;
            color: var(--ink);
            margin: 0 0 0.45rem 0;
        }

        .rc-sb-guide ul {
            margin: 0;
            padding-left: 1.1rem;
            color: var(--muted-strong);
            font-size: 0.82rem;
            line-height: 1.55;
        }

        .rc-sb-guide li {
            margin-bottom: 0.25rem;
        }

        .rc-sb-guide li:last-child {
            margin-bottom: 0;
        }

        .rc-spec-list {
            display: flex;
            flex-direction: column;
            gap: 0.35rem;
            margin-top: 0.65rem;
            padding-top: 0.65rem;
            border-top: 1px solid var(--border);
            font-size: 0.82rem;
        }

        .rc-spec-row {
            display: flex;
            justify-content: space-between;
            gap: 0.5rem;
        }

        .rc-spec-k {
            color: var(--muted-strong);
        }

        .rc-spec-v {
            font-family: var(--font-mono);
            font-variant-numeric: tabular-nums;
            font-weight: 600;
            color: var(--ink);
            text-align: right;
        }

        /* Compact Brand Header */
        .rc-topbar {
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            align-items: center;
            gap: 0.75rem 1.5rem;
            padding-bottom: 1rem;
            margin-bottom: 1rem;
            border-bottom: 1px solid var(--border);
        }

        .rc-topbar-left {
            display: flex;
            align-items: center;
            gap: 0.85rem;
            min-width: 0;
            flex: 1 1 260px;
        }

        .rc-topbar-left > div {
            min-width: 0;
            flex: 1;
        }

        .rc-brand-title {
            font-size: clamp(1.45rem, 2vw, 1.85rem);
            font-weight: 700;
            letter-spacing: -0.025em;
            color: var(--ink);
            line-height: 1.15;
            margin: 0;
        }

        .rc-brand-sub {
            font-size: 0.9rem;
            color: var(--muted-strong);
            margin: 0.15rem 0 0 0;
            overflow-wrap: break-word;
        }

        .rc-project-tag {
            font-size: 0.78rem;
            font-weight: 600;
            color: var(--primary);
            background-color: var(--surface);
            border: 1px solid var(--border);
            border-radius: 8px;
            padding: 0.35rem 0.75rem;
            white-space: nowrap;
        }

        /* Page Title & Section Headers */
        .rc-page-head {
            margin: 0.5rem 0 1.25rem 0;
        }

        .rc-page-title {
            font-size: clamp(1.45rem, 1.9vw, 1.65rem);
            font-weight: 700;
            letter-spacing: -0.02em;
            color: var(--ink);
            line-height: 1.25;
            margin: 0 0 0.3rem 0;
        }

        .rc-page-desc {
            font-size: 0.95rem;
            color: var(--muted-strong);
            line-height: 1.55;
            margin: 0;
            max-width: 70ch;
        }

        .rc-sec-head {
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            align-items: baseline;
            gap: 0.5rem;
            margin: 1.5rem 0 0.85rem 0;
        }

        .rc-sec-title {
            font-size: 1.15rem;
            font-weight: 700;
            letter-spacing: -0.015em;
            color: var(--ink);
            margin: 0;
        }

        .rc-sec-sub {
            font-size: 0.84rem;
            color: var(--muted-strong);
        }

        /* Surface Cards */
        .rc-card {
            background-color: var(--surface);
            border: 1px solid var(--border);
            border-radius: var(--radius-card);
            padding: 1.25rem 1.5rem;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
        }

        .rc-card-title {
            font-size: 1rem;
            font-weight: 700;
            color: var(--ink);
            margin: 0 0 0.45rem 0;
        }

        .rc-card-body {
            font-size: 0.92rem;
            color: var(--muted-strong);
            line-height: 1.6;
            margin: 0;
        }

        /* Empty State */
        .rc-empty-card {
            background-color: var(--surface);
            border: 1px dashed var(--border-strong);
            border-radius: var(--radius-card);
            padding: 2rem 1.75rem;
            min-height: 290px;
            display: flex;
            flex-direction: column;
            justify-content: center;
            align-items: flex-start;
        }

        .rc-empty-icon {
            width: 42px;
            height: 42px;
            border-radius: 10px;
            background-color: var(--bg);
            border: 1px solid var(--border);
            margin-bottom: 1rem;
            background-repeat: no-repeat;
            background-position: center;
            background-size: 20px 20px;
            background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%23064E3B' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Crect x='3' y='3' width='18' height='18' rx='2'/%3E%3Ccircle cx='8.5' cy='8.5' r='1.5'/%3E%3Cpolyline points='21 15 16 10 5 21'/%3E%3C/svg%3E");
        }

        .rc-empty-title {
            font-size: 1.08rem;
            font-weight: 700;
            color: var(--ink);
            margin: 0 0 0.45rem 0;
        }

        .rc-empty-text {
            font-size: 0.92rem;
            color: var(--muted-strong);
            line-height: 1.6;
            margin: 0 0 1rem 0;
            max-width: 48ch;
        }

        .rc-step-list {
            display: flex;
            flex-direction: column;
            gap: 0.4rem;
            font-size: 0.86rem;
            color: var(--muted-strong);
            margin: 0;
            padding: 0;
            list-style: none;
        }

        .rc-step-num {
            display: inline-flex;
            align-items: center;
            justify-content: center;
            width: 20px;
            height: 20px;
            border-radius: 6px;
            background-color: var(--sidebar-bg);
            color: var(--primary);
            font-family: var(--font-mono);
            font-size: 0.75rem;
            font-weight: 600;
            margin-right: 0.5rem;
        }

        /* Primary Verdict Result Card */
        .rc-result-card {
            background-color: var(--surface);
            border: 1px solid var(--border);
            border-left-width: 4px;
            border-radius: var(--radius-card);
            padding: 1.4rem 1.5rem;
            box-shadow: 0 2px 8px rgba(15, 23, 42, 0.05);
        }

        .rc-result-card.is-asli {
            border-left-color: var(--success);
        }

        .rc-result-card.is-palsu {
            border-left-color: var(--danger);
        }

        .rc-result-top {
            display: flex;
            justify-content: space-between;
            align-items: flex-start;
            gap: 1rem;
            margin-bottom: 1.15rem;
        }

        .rc-result-id {
            display: flex;
            align-items: flex-start;
            gap: 0.85rem;
            min-width: 0;
        }

        .rc-verdict-badge-box {
            width: 44px;
            height: 44px;
            border-radius: 10px;
            display: flex;
            align-items: center;
            justify-content: center;
            flex-shrink: 0;
        }

        .is-asli .rc-verdict-badge-box {
            background-color: var(--success-tint);
        }

        .is-palsu .rc-verdict-badge-box {
            background-color: var(--danger-tint);
        }

        .rc-verdict-icon {
            display: inline-block;
            width: 24px;
            height: 24px;
            background-repeat: no-repeat;
            background-position: center;
            background-size: contain;
        }

        .rc-icon-asli {
            background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%2315803D' stroke-width='2.2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M22 11.08V12a10 10 0 1 1-5.93-9.14'/%3E%3Cpolyline points='22 4 12 14.01 9 11.01'/%3E%3C/svg%3E");
        }

        .rc-icon-palsu {
            background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%23B91C1C' stroke-width='2.2' stroke-linecap='round' stroke-linejoin='round'%3E%3Ccircle cx='12' cy='12' r='10'/%3E%3Cline x1='12' y1='8' x2='12' y2='12'/%3E%3Cline x1='12' y1='16' x2='12.01' y2='16'/%3E%3C/svg%3E");
        }

        .rc-result-kicker {
            font-size: 0.78rem;
            font-weight: 600;
            color: var(--muted-strong);
            margin-bottom: 0.15rem;
        }

        .rc-result-title {
            font-size: clamp(1.25rem, 1.9vw, 1.55rem);
            font-weight: 700;
            letter-spacing: -0.02em;
            line-height: 1.2;
            margin: 0;
        }

        .is-asli .rc-result-title {
            color: var(--success-text);
        }

        .is-palsu .rc-result-title {
            color: var(--danger-text);
        }

        .rc-score-col {
            text-align: right;
            flex-shrink: 0;
        }

        .rc-score-label {
            font-size: 0.78rem;
            font-weight: 600;
            color: var(--muted-strong);
            margin-bottom: 0.1rem;
        }

        .rc-score-val {
            font-family: var(--font-mono);
            font-variant-numeric: tabular-nums;
            font-size: clamp(1.6rem, 2.4vw, 2rem);
            font-weight: 600;
            line-height: 1.05;
        }

        .is-asli .rc-score-val {
            color: var(--success-text);
        }

        .is-palsu .rc-score-val {
            color: var(--danger-text);
        }

        .rc-prob-head {
            display: flex;
            justify-content: space-between;
            font-size: 0.88rem;
            font-weight: 600;
            margin-bottom: 0.45rem;
        }

        .rc-prob-bar {
            position: relative;
            height: 10px;
            border-radius: 6px;
            background-color: var(--sidebar-bg);
            display: flex;
            overflow: hidden;
        }

        .rc-prob-asli {
            background-color: var(--success);
            height: 100%;
        }

        .rc-prob-palsu {
            background-color: var(--danger);
            height: 100%;
        }

        .rc-prob-tick {
            position: absolute;
            top: 0;
            bottom: 0;
            width: 3px;
            background-color: var(--warning);
            box-shadow: 0 0 0 1.5px var(--surface);
        }

        .rc-result-meta {
            display: grid;
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: 0.55rem 1rem;
            margin-top: 1.05rem;
            padding-top: 0.9rem;
            border-top: 1px solid var(--border);
            font-size: 0.84rem;
        }

        .rc-meta-k {
            color: var(--muted-strong);
            font-size: 0.78rem;
        }

        .rc-meta-v {
            color: var(--ink);
            font-weight: 600;
            margin-top: 0.08rem;
        }

        .rc-disclaimer-inline {
            margin-top: 0.95rem;
            padding: 0.65rem 0.85rem;
            background-color: var(--bg);
            border: 1px solid var(--border);
            border-radius: 8px;
            font-size: 0.8rem;
            color: var(--muted-strong);
            line-height: 1.5;
        }

        /* Status Chip */
        .rc-chip {
            display: inline-flex;
            align-items: center;
            font-size: 0.76rem;
            font-weight: 600;
            padding: 0.18rem 0.55rem;
            border-radius: 6px;
            border: 1px solid;
            line-height: 1.35;
        }

        .rc-chip-success {
            background-color: var(--success-tint);
            color: var(--success-text);
            border-color: var(--success);
        }

        .rc-chip-danger {
            background-color: var(--danger-tint);
            color: var(--danger-text);
            border-color: var(--danger);
        }

        .rc-chip-warning {
            background-color: var(--warning-tint);
            color: var(--warning-text);
            border-color: var(--warning);
        }

        /* KPI Grid */
        .rc-kpi-grid {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 1rem;
            margin: 0.75rem 0 1.25rem 0;
        }

        .rc-kpi-card {
            background-color: var(--surface);
            border: 1px solid var(--border);
            border-radius: var(--radius-card);
            padding: 1rem 1.2rem;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
        }

        .rc-kpi-card.emphasis {
            border-color: var(--primary);
            background-color: #F0FDF9;
        }

        .rc-kpi-label {
            font-size: 0.8rem;
            font-weight: 600;
            color: var(--muted-strong);
            margin-bottom: 0.25rem;
        }

        .rc-kpi-value {
            font-family: var(--font-mono);
            font-variant-numeric: tabular-nums;
            font-size: clamp(1.35rem, 1.9vw, 1.65rem);
            font-weight: 600;
            color: var(--primary);
            line-height: 1.15;
        }

        .rc-kpi-note {
            font-size: 0.78rem;
            color: var(--muted-strong);
            margin-top: 0.3rem;
            line-height: 1.45;
        }

        /* Equal-height Image Frame Label */
        .rc-img-head {
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding-bottom: 0.45rem;
            margin-bottom: 0.5rem;
            border-bottom: 1px solid var(--border);
            font-size: 0.88rem;
            font-weight: 600;
            color: var(--ink);
        }

        .rc-img-sub {
            font-family: var(--font-mono);
            font-size: 0.76rem;
            color: var(--muted-strong);
            font-weight: 500;
        }

        /* Research Pipeline Flowchart (Methodology) */
        .rc-flow {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 0.75rem;
            margin: 0.75rem 0 1.4rem 0;
        }

        .rc-flow-step {
            background-color: var(--surface);
            border: 1px solid var(--border);
            border-radius: var(--radius-ctrl);
            padding: 0.9rem 1rem;
        }

        .rc-flow-num {
            font-family: var(--font-mono);
            font-size: 0.74rem;
            font-weight: 600;
            color: var(--primary);
            margin-bottom: 0.25rem;
        }

        .rc-flow-name {
            font-size: 0.92rem;
            font-weight: 700;
            color: var(--ink);
            margin-bottom: 0.2rem;
        }

        .rc-flow-desc {
            font-size: 0.8rem;
            color: var(--muted-strong);
            line-height: 1.45;
        }

        /* Disclaimer Box */
        .rc-notice {
            background-color: var(--warning-tint);
            border: 1px solid var(--warning);
            border-left-width: 4px;
            border-radius: var(--radius-ctrl);
            padding: 1rem 1.25rem;
            margin-top: 1.25rem;
        }

        .rc-notice-title {
            font-size: 0.9rem;
            font-weight: 700;
            color: var(--warning-text);
            margin: 0 0 0.3rem 0;
        }

        .rc-notice-body {
            font-size: 0.86rem;
            color: var(--ink);
            line-height: 1.55;
            margin: 0;
        }

        /* Sub-tabs styling */
        .stTabs {
            max-width: 100%;
            overflow-x: hidden;
        }

        .stTabs [data-baseweb="tab-list"],
        .stTabs [role="tablist"] {
            gap: 0.25rem;
            background-color: transparent;
            border-bottom: 1px solid var(--border);
            padding: 0;
            margin-bottom: 1rem;
            max-width: 100%;
            overflow-x: auto;
            scrollbar-width: thin;
        }

        .stTabs [data-baseweb="tab"],
        .stTabs [role="tab"] {
            min-height: 44px;
            padding: 0.55rem 1rem;
            font-family: var(--font-sans);
            font-size: 0.9rem;
            font-weight: 600;
            color: var(--muted-strong);
            border-bottom: 2px solid transparent;
            white-space: nowrap;
        }

        .stTabs [data-baseweb="tab"]:hover,
        .stTabs [role="tab"]:hover {
            color: var(--ink);
        }

        .stTabs [aria-selected="true"] {
            color: var(--primary) !important;
            border-bottom: 2.5px solid var(--primary) !important;
            background-color: transparent !important;
        }

        .stTabs [data-baseweb="tab-highlight"] {
            display: none !important;
        }

        /* Native buttons & controls */
        .stButton > button,
        .stDownloadButton > button {
            min-height: 44px;
            border-radius: var(--radius-ctrl);
            font-family: var(--font-sans);
            font-weight: 600;
            font-size: 0.88rem;
            padding: 0.5rem 1rem;
            background-color: var(--surface);
            color: var(--ink);
            border: 1px solid var(--border-strong);
            transition: background-color 140ms ease, border-color 140ms ease, color 140ms ease;
        }

        .stButton > button:hover,
        .stDownloadButton > button:hover {
            background-color: var(--sidebar-bg);
            border-color: var(--primary);
            color: var(--primary);
        }

        .stButton > button[kind="primary"],
        .stButton > button[data-testid="stBaseButton-primary"] {
            background-color: var(--primary);
            color: #FFFFFF;
            border-color: var(--primary);
        }

        .stButton > button[kind="primary"]:hover,
        .stButton > button[data-testid="stBaseButton-primary"]:hover {
            background-color: var(--primary-dark);
            border-color: var(--primary-dark);
            color: #FFFFFF;
        }

        div[data-baseweb="select"] > div {
            background-color: var(--surface) !important;
            border-color: var(--border-strong) !important;
            border-radius: var(--radius-ctrl) !important;
            min-height: 44px;
            font-size: 0.9rem !important;
        }

        div[data-baseweb="select"] > div:hover {
            border-color: var(--primary) !important;
        }

        section[data-testid="stFileUploaderDropzone"] {
            background-color: var(--surface) !important;
            border: 1.5px dashed var(--border-strong) !important;
            border-radius: var(--radius-card) !important;
            padding: 1.25rem !important;
        }

        div[data-testid="stExpander"] {
            background-color: var(--surface);
            border: 1px solid var(--border);
            border-radius: var(--radius-ctrl);
        }

        button:focus-visible,
        [tabindex]:focus-visible,
        input:focus-visible,
        select:focus-visible {
            outline: 2.5px solid var(--primary) !important;
            outline-offset: 2px !important;
        }

        .mono {
            font-family: var(--font-mono);
            font-variant-numeric: tabular-nums;
        }

        /* Responsive tablet & small laptop */
        @media (max-width: 1024px) {
            .block-container {
                padding-left: 1.25rem;
                padding-right: 1.25rem;
            }
            .rc-kpi-grid {
                grid-template-columns: repeat(2, minmax(0, 1fr));
            }
            .rc-flow {
                grid-template-columns: repeat(2, minmax(0, 1fr));
            }
        }

        /* Responsive mobile */
        @media (max-width: 640px) {
            .block-container {
                padding-top: 4rem !important;
                padding-left: 0.9rem !important;
                padding-right: 0.9rem !important;
            }
            .rc-result-top {
                flex-direction: column;
            }
            .rc-score-col {
                text-align: left;
            }
            .rc-result-meta {
                grid-template-columns: 1fr;
            }
            .rc-kpi-grid {
                grid-template-columns: 1fr 1fr;
                gap: 0.75rem;
            }
            .rc-flow {
                grid-template-columns: 1fr;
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


def make_uniform_display_canvas(img_or_arr, target_size: int = 384) -> Image.Image:
    """Letterbox image into a square canvas while preserving original aspect ratio with zero distortion."""
    if isinstance(img_or_arr, np.ndarray):
        src = Image.fromarray(img_or_arr.astype(np.uint8)).convert("RGB")
    else:
        src = img_or_arr.convert("RGB")
    fitted = ImageOps.contain(src, (target_size, target_size), method=Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (target_size, target_size), (248, 250, 252))
    offset_x = (target_size - fitted.width) // 2
    offset_y = (target_size - fitted.height) // 2
    canvas.paste(fitted, (offset_x, offset_y))
    return canvas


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
    ax.grid(axis="y", color=PALETTE["border"], linestyle="--", linewidth=0.8, alpha=0.9)
    ax.set_axisbelow(True)


def make_luminance_histogram_fig(pil_img: Image.Image, clip_limit: float = 2.0, tile_size: int = 8):
    rgb = np.array(pil_img.convert("RGB"))
    rgb_clahe = apply_clahe_rgb(rgb, clip_limit=clip_limit, tile_grid_size=(tile_size, tile_size))

    l_orig = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)[:, :, 0].ravel()
    l_enh = cv2.cvtColor(rgb_clahe, cv2.COLOR_RGB2LAB)[:, :, 0].ravel()

    fig, ax = plt.subplots(figsize=(7.6, 3.2), dpi=130)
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
        color=PALETTE["accent"],
        edgecolor=PALETTE["primary"],
        linewidth=0.7,
        label=f"CLAHE clip={clip_limit:.1f}, tile={tile_size}x{tile_size} (SD={np.std(l_enh):.1f})",
    )
    ax.set_title("Distribusi Kanal Luminance (L) Sebelum vs Sesudah CLAHE", fontsize=10.2, fontweight="bold", color=PALETTE["ink"], pad=10)
    ax.set_xlabel("Intensitas Luminance (0 = gelap, 255 = terang)", fontsize=9, color=PALETTE["ink"])
    ax.set_ylabel("Kepadatan Piksel", fontsize=9, color=PALETTE["ink"])
    ax.legend(frameon=True, facecolor=PALETTE["surface"], edgecolor=PALETTE["border"], fontsize=8.4)
    fig.tight_layout()
    return fig, rgb_clahe


def make_metric_comparison_fig(summary_df: pd.DataFrame, split_mode: str):
    fig, ax = plt.subplots(figsize=(8.4, 3.7), dpi=130)
    fig.patch.set_facecolor(PALETTE["surface"])
    style_matplotlib_ax(ax)

    models = summary_df["model"].tolist()
    x = np.arange(len(models))
    width = 0.24

    if split_mode == "cv4":
        m1 = summary_df["cv4_acc"].values * 100
        m2 = summary_df["cv4_f1_macro"].values * 100
        m3 = summary_df["cv4_recall_palsu"].values * 100
        title = "Perbandingan Performa 4 Model pada 4-Fold Group CV (200 Citra Unik)"
    else:
        m1 = summary_df["test_acc"].values * 100
        m2 = summary_df["test_f1_macro"].values * 100
        m3 = summary_df["test_recall_palsu"].values * 100
        title = "Perbandingan Performa 4 Model pada Holdout Test (35 Citra Uji)"

    b1 = ax.bar(x - width, m1, width, label="Accuracy (%)", color=PALETTE["primary"])
    b2 = ax.bar(x, m2, width, label="Macro F1 (%)", color=PALETTE["accent"])
    b3 = ax.bar(x + width, m3, width, label="Recall Palsu (%)", color=PALETTE["warning"])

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
                fontsize=8.2,
                color=PALETTE["ink"],
                fontweight="normal",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=9, color=PALETTE["ink"])
    ax.set_ylim(0, 114)
    ax.set_ylabel("Skor (%)", fontsize=9.2, color=PALETTE["ink"])
    ax.set_title(title, fontsize=10.4, fontweight="bold", color=PALETTE["ink"], pad=12)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.15),
        ncol=3,
        frameon=True,
        facecolor=PALETTE["surface"],
        edgecolor=PALETTE["border"],
        fontsize=8.6,
    )
    fig.tight_layout()
    return fig


def make_confusion_matrix_fig(exp_json: dict, model_keys: list[str], split_mode: str):
    n = len(model_keys)
    if n == 1:
        fig, axes = plt.subplots(1, 1, figsize=(4.6, 4.1), dpi=130)
        axes_list = [axes]
    else:
        fig, axes = plt.subplots(2, 2, figsize=(8.6, 7.2), dpi=130)
        axes_list = list(axes.ravel())
    fig.patch.set_facecolor(PALETTE["surface"])

    for ax, key in zip(axes_list, model_keys):
        if split_mode == "cv4":
            m = exp_json["group_cv_4fold"][key]["pooled_oof"]
            sub = f"CV4 (n=200) | F1={m['f1_macro']:.2f}, Recall Palsu={m['recall_palsu'] * 100:.0f}%"
        else:
            m = exp_json["holdout"][key]["test_metrics"]
            sub = f"Holdout (n=35) | F1={m['f1_macro']:.2f}, Recall Palsu={m['recall_palsu'] * 100:.0f}%"

        cm = confusion_matrix(m["y_true"], m["y_pred"], labels=[0, 1])
        ax.imshow(cm, cmap="Greens", vmin=0)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(CLASS_NAMES, fontsize=9.5, color=PALETTE["ink"])
        ax.set_yticklabels(CLASS_NAMES, fontsize=9.5, color=PALETTE["ink"])
        ax.set_xlabel("Prediksi Model", fontsize=9, color=PALETTE["ink"])
        ax.set_ylabel("Label Aktual", fontsize=9, color=PALETTE["ink"])
        ax.set_title(f"{MODEL_META[key]['label']}\n{sub}", fontsize=9.4, fontweight="bold", color=PALETTE["ink"], pad=8)

        thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
        for i in range(2):
            for j in range(2):
                txt_color = "#FFFFFF" if cm[i, j] > thresh else PALETTE["ink"]
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", color=txt_color, fontsize=14, fontweight="bold")

    fig.tight_layout()
    return fig


def make_learning_curve_fig(model_keys: list[str]):
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.6), dpi=130)
    fig.patch.set_facecolor(PALETTE["surface"])

    line_colors = [PALETTE["primary"], PALETTE["accent"], PALETTE["warning"], PALETTE["danger"]]
    for ax in axes:
        style_matplotlib_ax(ax)

    plotted = False
    for idx, key in enumerate(model_keys):
        hist = load_json_if_exists(str(RESULTS_DIR / MODEL_META[key]["history_file"]))
        if not hist:
            continue
        plotted = True
        epochs = list(range(1, len(hist["train_loss"]) + 1))
        color = line_colors[idx % len(line_colors)]
        name = MODEL_META[key]["csv_name"]

        axes[0].plot(epochs, hist["train_loss"], linestyle="--", marker="o", markersize=3.2, color=color, alpha=0.65, label=f"{name} (Train)")
        axes[0].plot(epochs, hist["val_loss"], linestyle="-", marker="s", markersize=3.8, linewidth=1.8, color=color, label=f"{name} (Val)")

        axes[1].plot(epochs, [v * 100 for v in hist["train_acc"]], linestyle="--", marker="o", markersize=3.2, color=color, alpha=0.65, label=f"{name} (Train Acc)")
        axes[1].plot(epochs, [v * 100 for v in hist["val_f1_macro"]], linestyle="-", marker="s", markersize=3.8, linewidth=1.8, color=color, label=f"{name} (Val F1)")

    if not plotted:
        plt.close(fig)
        return None

    axes[0].set_title("Loss Training vs Validasi per Epoch", fontsize=9.8, fontweight="bold", color=PALETTE["ink"])
    axes[0].set_xlabel("Epoch", fontsize=8.8)
    axes[0].set_ylabel("Cross-Entropy Loss", fontsize=8.8)
    axes[0].legend(frameon=True, facecolor=PALETTE["surface"], edgecolor=PALETTE["border"], fontsize=7.6)

    axes[1].set_title("Akurasi Training vs Macro F1 Validasi per Epoch", fontsize=9.8, fontweight="bold", color=PALETTE["ink"])
    axes[1].set_xlabel("Epoch", fontsize=8.8)
    axes[1].set_ylabel("Skor (%)", fontsize=8.8)
    axes[1].set_ylim(0, 108)
    axes[1].legend(frameon=True, facecolor=PALETTE["surface"], edgecolor=PALETTE["border"], fontsize=7.6)

    fig.tight_layout()
    return fig


def make_all_models_prob_fig(results_df: pd.DataFrame, palsu_threshold: float):
    fig, ax = plt.subplots(figsize=(7.2, 2.9), dpi=130)
    fig.patch.set_facecolor(PALETTE["surface"])
    style_matplotlib_ax(ax)

    y = np.arange(len(results_df))
    probs_palsu = results_df["Prob. Palsu (%)"].values
    bar_colors = [PALETTE["danger"] if p >= palsu_threshold * 100 else PALETTE["success"] for p in probs_palsu]

    bars = ax.barh(y, probs_palsu, color=bar_colors, height=0.52)
    ax.axvline(
        palsu_threshold * 100,
        color=PALETTE["warning"],
        linestyle="--",
        linewidth=1.8,
        label=f"Ambang Palsu ({palsu_threshold * 100:.0f}%)",
    )

    for bar, val in zip(bars, probs_palsu):
        ax.text(
            min(val + 1.8, 93),
            bar.get_y() + bar.get_height() / 2,
            f"{val:.2f}%",
            va="center",
            fontsize=8.5,
            color=PALETTE["ink"],
            fontweight="bold",
        )

    ax.set_yticks(y)
    ax.set_yticklabels(results_df["Model"].tolist(), fontsize=8.8)
    ax.set_xlim(0, 106)
    ax.set_xlabel("Probabilitas Uang Palsu (%)", fontsize=8.8)
    ax.set_title("Probabilitas Uang Palsu pada Keempat Model", fontsize=9.8, fontweight="bold", color=PALETTE["ink"], pad=8)
    ax.legend(loc="lower right", frameon=True, facecolor=PALETTE["surface"], edgecolor=PALETTE["border"], fontsize=8.2)
    ax.invert_yaxis()
    fig.tight_layout()
    return fig


def make_dataset_distribution_fig(audit: dict):
    folders = ["100", "50", "100 P", "50 P"]
    labels = ["Rp100.000\nAsli", "Rp50.000\nAsli", "Rp100.000\nPalsu", "Rp50.000\nPalsu"]
    counts = [audit["folders"][f]["unique_count"] for f in folders]
    groups = [audit["folders"][f]["num_groups"] for f in folders]
    colors = [PALETTE["primary"], PALETTE["accent"], PALETTE["danger"], "#EF4444"]

    fig, ax = plt.subplots(figsize=(6.8, 3.3), dpi=130)
    fig.patch.set_facecolor(PALETTE["surface"])
    style_matplotlib_ax(ax)

    x = np.arange(len(folders))
    bars = ax.bar(x, counts, width=0.52, color=colors)
    for bar, cnt, grp in zip(bars, counts, groups):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            cnt + 2.5,
            f"{cnt} citra\n({grp} lembar)",
            ha="center",
            va="bottom",
            fontsize=8.3,
            color=PALETTE["ink"],
            fontweight="bold",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9, color=PALETTE["ink"])
    ax.set_ylim(0, 114)
    ax.set_ylabel("Jumlah Citra Unik", fontsize=9, color=PALETTE["ink"])
    ax.set_title("Distribusi 200 Citra Unik per Pecahan & Kelas (Rasio 9:1)", fontsize=10, fontweight="bold", color=PALETTE["ink"], pad=10)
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


def render_topbar_and_nav() -> str:
    st.html(
        """
        <div class="rc-topbar">
            <div class="rc-topbar-left">
                <span class="rc-logo-mark" aria-hidden="true">RC</span>
                <div>
                    <h1 class="rc-brand-title">RupiahCheck</h1>
                    <p class="rc-brand-sub">Klasifikasi keaslian tanda air uang Rupiah berbasis CNN</p>
                </div>
            </div>
            <span class="rc-project-tag">Tugas Akhir PCD · Money2 Dataset</span>
        </div>
        """
    )

    qp_page = st.query_params.get("page", "")
    if "active_page" not in st.session_state:
        st.session_state["active_page"] = NAV_SLUG_TO_LABEL.get(qp_page, "Uji Keaslian")
    elif qp_page in NAV_SLUG_TO_LABEL and st.session_state.get("_last_qp") != qp_page:
        st.session_state["active_page"] = NAV_SLUG_TO_LABEL[qp_page]
    st.session_state["_last_qp"] = qp_page

    nav_cols = st.columns(len(NAV_PAGES), gap="small")
    for idx, (slug, label) in enumerate(NAV_PAGES):
        is_active = st.session_state["active_page"] == label
        with nav_cols[idx]:
            if st.button(
                label,
                key=f"nav_{slug}",
                type="primary" if is_active else "secondary",
                width="stretch",
            ):
                st.session_state["active_page"] = label
                st.query_params["page"] = slug
                st.rerun()

    st.html('<div style="border-bottom:1px solid var(--border); margin:0.65rem 0 0.75rem 0;"></div>')
    return st.session_state["active_page"]


def _reset_holdout_filters() -> None:
    st.session_state["holdout_class_filter"] = "Semua"
    st.session_state["holdout_denom_filter"] = "Semua"


def _quick_select_class(target_class: str, test_df: pd.DataFrame) -> None:
    st.session_state["input_mode_radio"] = "Sampel Dataset"
    st.session_state["holdout_class_filter"] = target_class
    st.session_state["holdout_denom_filter"] = "Semua"
    subset = test_df[test_df["class_name"] == target_class]
    if not subset.empty:
        st.session_state["holdout_sample_select"] = subset.iloc[0]["clean_filename"]


def _run_four_model_comparison(
    pil_img: Image.Image,
    available_models: list[tuple[str, Path]],
    palsu_threshold: float,
    specimen_name: str,
) -> None:
    rows = []
    with st.spinner("Menjalankan perbandingan pada keempat model..."):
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
            m_pred = "Uang Palsu" if m_palsu >= palsu_threshold else "Uang Asli"
            rows.append(
                {
                    "Model": MODEL_META[m_key]["label"],
                    "Pra-pemrosesan": MODEL_META[m_key]["preproc_short"],
                    "Prediksi": m_pred,
                    "Prob. Asli (%)": round(m_asli * 100, 2),
                    "Prob. Palsu (%)": round(m_palsu * 100, 2),
                }
            )
    st.session_state["consensus_specimen_id"] = f"{specimen_name}|{palsu_threshold:.2f}"
    st.session_state["consensus_results"] = rows


def render_uji_keaslian_page(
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
        """
        <div class="rc-page-head">
            <h2 class="rc-page-title">Periksa Keaslian Uang Rupiah</h2>
            <p class="rc-page-desc">
                Unggah foto area tanda air uang Rupiah Rp50.000 atau Rp100.000 untuk dianalisis menggunakan model CNN.
            </p>
        </div>
        """
    )

    qp_sample = st.query_params.get("sample", "")
    if qp_sample in ("asli", "palsu") and test_df is not None and not test_df.empty:
        if st.session_state.get("_applied_qp_sample") != qp_sample:
            target = "Asli" if qp_sample == "asli" else "Palsu"
            _quick_select_class(target, test_df)
            st.session_state["_applied_qp_sample"] = qp_sample

    col_left, col_right = st.columns([1.0, 1.05], gap="large")

    pil_img = None
    source_caption = ""
    specimen_name = ""
    ground_truth = None
    ground_truth_class = None

    with col_left:
        input_mode = st.radio(
            "Sumber gambar",
            options=["Unggah Foto", "Sampel Dataset"],
            horizontal=True,
            key="input_mode_radio",
        )

        if input_mode == "Unggah Foto":
            uploaded = st.file_uploader(
                "Unggah foto close-up tanda air (JPG atau PNG)",
                type=["jpg", "jpeg", "png"],
                help="Ambil foto close-up area tanda air pecahan Rp50.000 atau Rp100.000 saat diterawang.",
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
                    pil_img = None
            elif test_df is not None and not test_df.empty:
                st.caption("Ingin langsung mencoba tanpa menyiapkan foto? Pilih pintasan sampel uji:")
                q1, q2 = st.columns(2, gap="small")
                with q1:
                    st.button(
                        "Coba Sampel Asli",
                        key="btn_try_asli_from_upload",
                        width="stretch",
                        on_click=_quick_select_class,
                        args=("Asli", test_df),
                    )
                with q2:
                    st.button(
                        "Coba Sampel Palsu",
                        key="btn_try_palsu_from_upload",
                        width="stretch",
                        on_click=_quick_select_class,
                        args=("Palsu", test_df),
                    )
        else:
            if test_df is None or test_df.empty:
                st.error(
                    "Data uji holdout tidak ditemukan di data/splits/dataset_splits.csv. "
                    "Jalankan python -m src.data_audit terlebih dahulu."
                )
            else:
                q1, q2 = st.columns(2, gap="small")
                with q1:
                    st.button(
                        "Contoh Asli",
                        key="btn_quick_asli",
                        width="stretch",
                        on_click=_quick_select_class,
                        args=("Asli", test_df),
                    )
                with q2:
                    st.button(
                        "Contoh Palsu",
                        key="btn_quick_palsu",
                        width="stretch",
                        on_click=_quick_select_class,
                        args=("Palsu", test_df),
                    )

                fc1, fc2 = st.columns(2, gap="small")
                with fc1:
                    class_filter = st.selectbox(
                        "Kelas aktual",
                        options=["Semua", "Asli", "Palsu"],
                        key="holdout_class_filter",
                    )
                with fc2:
                    denom_options = ["Semua"] + sorted(test_df["denomination"].unique().tolist())
                    denom_filter = st.selectbox(
                        "Pecahan",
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
                        "Kombinasi filter tidak menemukan sampel. Pada Holdout Test, seluruh 5 sampel Palsu "
                        "berasal dari pecahan Rp 50.000 (grup 50P_1)."
                    )
                    st.button("Reset Filter", key="reset_holdout_filter", on_click=_reset_holdout_filters)
                else:
                    filenames = filtered_df["clean_filename"].tolist()
                    label_map = {
                        row["clean_filename"]: f"{row['clean_filename']} ({row['class_name']}, {row['denomination']})"
                        for _, row in filtered_df.iterrows()
                    }
                    if st.session_state.get("holdout_sample_select") not in filenames:
                        st.session_state["holdout_sample_select"] = filenames[0]

                    selected_filename = st.selectbox(
                        f"Pilih sampel ({len(filenames)} tersedia)",
                        options=filenames,
                        format_func=lambda fn: label_map.get(fn, fn),
                        key="holdout_sample_select",
                    )
                    row = filtered_df[filtered_df["clean_filename"] == selected_filename].iloc[0]
                    sample_path = resolve_clean_image_path(row)
                    if not sample_path.exists():
                        st.error(f"File sampel tidak ditemukan di {sample_path}.")
                    else:
                        try:
                            pil_img = ImageOps.exif_transpose(Image.open(sample_path))
                            pil_img.load()
                            specimen_name = row["clean_filename"]
                            source_caption = f"Holdout Test: {row['clean_filename']} (grup {row['group_id']})"
                            ground_truth = f"{row['class_name']} ({row['denomination']})"
                            ground_truth_class = row["class_name"]
                        except (UnidentifiedImageError, OSError) as exc:
                            st.error(f"Gagal membuka sampel uji: {exc}")

        if pil_img is not None:
            st.image(
                make_uniform_display_canvas(pil_img, target_size=340),
                caption=f"Pratinjau citra: {specimen_name}",
                width="stretch",
            )

    # Right column: Empty State or Primary Prediction Card
    with col_right:
        if pil_img is None:
            st.html(
                f"""
                <div class="rc-empty-card">
                    {SVG_ICONS["upload"]}
                    <div class="rc-empty-title">Belum Ada Gambar untuk Dianalisis</div>
                    <p class="rc-empty-text">
                        Hasil klasifikasi akan ditampilkan di panel ini setelah citra tanda air yang valid tersedia.
                    </p>
                    <ul class="rc-step-list">
                        <li><span class="rc-step-num">1</span>Unggah foto close-up watermark di panel kiri atau pilih <strong>Sampel Dataset</strong>.</li>
                        <li><span class="rc-step-num">2</span>Model CNN memproses citra sesuai konfigurasi aktif di sidebar.</li>
                        <li><span class="rc-step-num">3</span>Tinjau hasil prediksi, skor probabilitas, dan peta fokus Grad-CAM.</li>
                    </ul>
                </div>
                """
            )
            return

        with st.spinner(f"Menganalisis citra dengan {MODEL_META[selected_key]['label']}..."):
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
                st.error(f"Inferensi gagal dijalankan ({exc}). Periksa file checkpoint pada folder models/.")
                return

        asli_idx, palsu_idx = get_class_indices(ckpt)
        prob_asli = float(probs[asli_idx])
        prob_palsu = float(probs[palsu_idx])
        pred_is_palsu = prob_palsu >= palsu_threshold
        pred_label = "Uang Palsu" if pred_is_palsu else "Uang Asli"
        pred_title = f"Prediksi: {pred_label}"
        confidence = (prob_palsu if pred_is_palsu else prob_asli) * 100.0
        state_cls = "is-palsu" if pred_is_palsu else "is-asli"
        verdict_icon = SVG_ICONS["palsu"] if pred_is_palsu else SVG_ICONS["asli"]
        preproc_text = "CLAHE (LAB-L)" if ckpt.get("use_clahe") else "RGB Standar"

        gt_chip_html = ""
        if ground_truth_class is not None:
            is_match = (pred_is_palsu and ground_truth_class == "Palsu") or (not pred_is_palsu and ground_truth_class == "Asli")
            chip_cls = "rc-chip-success" if is_match else "rc-chip-danger"
            chip_txt = f"Sesuai label dataset: {ground_truth}" if is_match else f"Berbeda dari label dataset: {ground_truth}"
            gt_chip_html = f'<div style="margin-top:0.4rem;"><span class="rc-chip {chip_cls}">{chip_txt}</span></div>'

        st.html(
            f"""
            <div class="rc-result-card {state_cls}">
                <div class="rc-result-top">
                    <div class="rc-result-id">
                        <div class="rc-verdict-badge-box">{verdict_icon}</div>
                        <div>
                            <div class="rc-result-kicker">Hasil Klasifikasi CNN</div>
                            <div class="rc-result-title">{pred_title}</div>
                            {gt_chip_html}
                        </div>
                    </div>
                    <div class="rc-score-col">
                        <div class="rc-score-label">Skor Prediksi</div>
                        <div class="rc-score-val">{confidence:.2f}%</div>
                    </div>
                </div>
                <div class="rc-prob-head">
                    <span style="color:var(--success-text);">Uang Asli: <span class="mono">{prob_asli * 100:.2f}%</span></span>
                    <span style="color:var(--danger-text);">Uang Palsu: <span class="mono">{prob_palsu * 100:.2f}%</span></span>
                </div>
                <div class="rc-prob-bar" role="img" aria-label="Probabilitas Uang Asli {prob_asli * 100:.1f} persen dan Uang Palsu {prob_palsu * 100:.1f} persen">
                    <div class="rc-prob-asli" style="width:{prob_asli * 100:.2f}%;"></div>
                    <div class="rc-prob-palsu" style="width:{prob_palsu * 100:.2f}%;"></div>
                    <div class="rc-prob-tick" style="left:{(1.0 - palsu_threshold) * 100:.1f}%;" title="Ambang batas klasifikasi Palsu"></div>
                </div>
                <div class="rc-result-meta">
                    <div>
                        <div class="rc-meta-k">Model Digunakan</div>
                        <div class="rc-meta-v">{MODEL_META[selected_key]['label']}</div>
                    </div>
                    <div>
                        <div class="rc-meta-k">Pra-pemrosesan</div>
                        <div class="rc-meta-v">{preproc_text}</div>
                    </div>
                    <div>
                        <div class="rc-meta-k">Ambang Palsu</div>
                        <div class="rc-meta-v mono">{palsu_threshold * 100:.0f}% (penanda kuning)</div>
                    </div>
                    <div>
                        <div class="rc-meta-k">Sumber Citra</div>
                        <div class="rc-meta-v">{specimen_name}</div>
                    </div>
                </div>
                <div class="rc-disclaimer-inline">
                    Hasil ini merupakan prediksi komputasional prototipe akademik, bukan verifikasi resmi keaslian uang oleh Bank Indonesia.
                </div>
            </div>
            """
        )

    # Progressive Disclosure: Image Analysis Tabs below main result
    st.html(
        '<div class="rc-sec-head"><h3 class="rc-sec-title">Analisis Citra & Penjelasan Model</h3>'
        '<span class="rc-sec-sub">Pilih tab untuk melihat visualisasi Grad-CAM, CLAHE, detail citra, atau perbandingan 4 model</span></div>'
    )

    t_cam, t_clahe, t_detail, t_compare = st.tabs(
        [
            "Citra Input & Grad-CAM",
            "Analisis CLAHE",
            "Detail Citra",
            "Perbandingan Model",
        ]
    )

    with t_cam:
        c_in, c_out = st.columns(2, gap="large")
        with c_in:
            st.html(
                f'<div class="rc-img-head"><span>Citra Input</span>'
                f'<span class="rc-img-sub">{pil_img.size[0]} x {pil_img.size[1]} px</span></div>'
            )
            st.image(make_uniform_display_canvas(pil_img, target_size=400), width="stretch")
            st.caption(f"Aspek rasio asli dipertahankan ({source_caption}).")
        with c_out:
            if show_gradcam and gradcam_overlay is not None:
                st.html(
                    f'<div class="rc-img-head"><span>Peta Fokus Grad-CAM</span>'
                    f'<span class="rc-img-sub">alpha {cam_alpha:.2f}</span></div>'
                )
                st.image(make_uniform_display_canvas(gradcam_overlay, target_size=400), width="stretch")
                st.caption("Area merah hingga kuning menandai wilayah citra dengan kontribusi tertinggi terhadap prediksi model.")
            else:
                st.html(
                    f'<div class="rc-img-head"><span>Input CNN ({IMG_SIZE}x{IMG_SIZE})</span>'
                    f'<span class="rc-img-sub">{preproc_text}</span></div>'
                )
                st.image(make_uniform_display_canvas(processed_rgb, target_size=400), width="stretch")
                st.caption("Grad-CAM sedang nonaktif. Aktifkan melalui Pengaturan Lanjutan di sidebar untuk melihat peta fokus.")

    with t_clahe:
        fig_hist, rgb_clahe_vis = make_luminance_histogram_fig(pil_img, clip_limit=2.0, tile_size=8)
        cl_l, cl_r = st.columns(2, gap="large")
        with cl_l:
            st.html('<div class="rc-img-head"><span>RGB Asli</span><span class="rc-img-sub">Sebelum CLAHE</span></div>')
            st.image(make_uniform_display_canvas(pil_img, target_size=380), width="stretch")
        with cl_r:
            st.html('<div class="rc-img-head"><span>Hasil CLAHE (LAB-L)</span><span class="rc-img-sub">clip=2.0, tile=8x8</span></div>')
            st.image(make_uniform_display_canvas(rgb_clahe_vis, target_size=380), width="stretch")
        with st.expander("Lihat Histogram Distribusi Luminance", expanded=False):
            st.pyplot(fig_hist, width="stretch")
            st.caption("CLAHE meningkatkan kontras lokal kanal Luminance (L) tanpa menggeser kanal warna a dan b.")
        plt.close(fig_hist)

    with t_detail:
        stats = compute_image_stats(pil_img)
        d_left, d_right = st.columns([0.9, 1.3], gap="large")
        with d_left:
            st.html(f'<div class="rc-img-head"><span>Tensor Masukan CNN</span><span class="rc-img-sub">{IMG_SIZE} x {IMG_SIZE} px</span></div>')
            st.image(make_uniform_display_canvas(processed_rgb, target_size=320), width="stretch")
        with d_right:
            detail_df = pd.DataFrame(
                [
                    {"Parameter": "Nama berkas", "Nilai": specimen_name},
                    {"Parameter": "Resolusi asli", "Nilai": f"{stats['width']} x {stats['height']} piksel"},
                    {"Parameter": "Rasio aspek", "Nilai": f"{stats['aspect']} : 1"},
                    {"Parameter": "Luminance rata-rata (L)", "Nilai": f"{stats['mean_l']} / 255"},
                    {"Parameter": "Kontras luminance (SD-L)", "Nilai": f"{stats['std_l']}"},
                    {"Parameter": "Pra-pemrosesan aktif", "Nilai": preproc_text},
                    {"Parameter": "Label dataset", "Nilai": ground_truth if ground_truth else "Unggahan pengguna (tanpa label)"},
                ]
            )
            st.dataframe(detail_df, hide_index=True, width="stretch")

    with t_compare:
        active_sig = f"{specimen_name}|{palsu_threshold:.2f}"
        st.button(
            "Jalankan Perbandingan Keempat Model",
            type="primary",
            key="btn_compare_in_tab",
            on_click=_run_four_model_comparison,
            args=(pil_img, available_models, palsu_threshold, specimen_name),
        )

        if st.session_state.get("consensus_specimen_id") == active_sig and st.session_state.get("consensus_results"):
            comp_df = pd.DataFrame(st.session_state["consensus_results"])
            palsu_votes = int((comp_df["Prediksi"] == "Uang Palsu").sum())
            asli_votes = int((comp_df["Prediksi"] == "Uang Asli").sum())
            if palsu_votes == len(comp_df):
                c_txt = f"Konsensus penuh: {palsu_votes}/{len(comp_df)} model memprediksi Uang Palsu"
                c_cls = "rc-chip-danger"
            elif asli_votes == len(comp_df):
                c_txt = f"Konsensus penuh: {asli_votes}/{len(comp_df)} model memprediksi Uang Asli"
                c_cls = "rc-chip-success"
            else:
                c_txt = f"Prediksi terbelah: {asli_votes} Uang Asli, {palsu_votes} Uang Palsu"
                c_cls = "rc-chip-warning"

            st.html(f'<div style="margin:0.6rem 0;"><span class="rc-chip {c_cls}">{c_txt}</span></div>')
            cc1, cc2 = st.columns([1.05, 1.0], gap="large")
            with cc1:
                st.dataframe(comp_df, hide_index=True, width="stretch")
            with cc2:
                fig_comp = make_all_models_prob_fig(comp_df, palsu_threshold)
                st.pyplot(fig_comp, width="stretch")
                plt.close(fig_comp)
        else:
            st.info("Klik tombol di atas (atau tombol Bandingkan 4 Model di bagian Ekspor) untuk melihat prediksi keempat model secara bersamaan.")

    # Compact Export & Actions Section
    st.html(
        '<div class="rc-sec-head"><h3 class="rc-sec-title">Ekspor & Aksi Lanjutan</h3>'
        '<span class="rc-sec-sub">Simpan laporan prediksi JSON, unduh peta Grad-CAM PNG, atau uji silang 4 model</span></div>'
    )

    report_payload = {
        "aplikasi": "RupiahCheck",
        "spesimen": specimen_name,
        "sumber": source_caption,
        "label_dataset": ground_truth,
        "model_aktif": MODEL_META[selected_key]["label"],
        "pra_pemrosesan": preproc_text,
        "ambang_batas_palsu": palsu_threshold,
        "prediksi": pred_label,
        "probabilitas_asli": round(prob_asli, 6),
        "probabilitas_palsu": round(prob_palsu, 6),
    }

    ex1, ex2, ex3 = st.columns(3, gap="medium")
    with ex1:
        st.button(
            "Bandingkan 4 Model",
            type="primary",
            width="stretch",
            key="btn_compare_all_models",
            on_click=_run_four_model_comparison,
            args=(pil_img, available_models, palsu_threshold, specimen_name),
        )
    with ex2:
        st.download_button(
            label="Unduh Laporan (JSON)",
            data=json.dumps(report_payload, indent=2, ensure_ascii=False),
            file_name=f"laporan_rupiahcheck_{Path(specimen_name).stem}.json",
            mime="application/json",
            width="stretch",
        )
    with ex3:
        if show_gradcam and gradcam_overlay is not None:
            st.download_button(
                label="Unduh Grad-CAM (PNG)",
                data=pil_to_png_bytes(gradcam_overlay),
                file_name=f"gradcam_{selected_key}_{Path(specimen_name).stem}.png",
                mime="image/png",
                width="stretch",
            )
        else:
            st.button("Aktifkan Grad-CAM untuk Unduh", disabled=True, width="stretch", key="disabled_cam_dl")


def render_evaluasi_page() -> None:
    summary_df = load_csv_if_exists(str(RESULTS_DIR / "experiment_summary.csv"))
    exp_json = load_json_if_exists(str(RESULTS_DIR / "experiment_results.json"))

    st.html(
        """
        <div class="rc-page-head">
            <h2 class="rc-page-title">Evaluasi Performa Model</h2>
            <p class="rc-page-desc">
                Perbandingan kuantitatif empat konfigurasi CNN pada skema pengujian Group-Aware yang bebas kebocoran lembar uang.
            </p>
        </div>
        """
    )

    if summary_df is None or exp_json is None:
        st.warning("Hasil evaluasi belum ditemukan di folder results/. Jalankan python -m src.train lalu python -m src.evaluate.")
        return

    best_key = exp_json.get("best_model_name", "mobilenet_v2_rgb")
    best_row = get_model_summary_row(summary_df, best_key)
    best_label = MODEL_META.get(best_key, {}).get("label", best_key)

    scope = st.radio(
        "Skema evaluasi yang ditampilkan",
        options=["4-Fold Group Cross-Validation (200 citra unik)", "Holdout Test (35 citra uji)"],
        horizontal=True,
        key="eval_scope_radio",
    )
    split_code = "cv4" if scope.startswith("4-Fold") else "holdout"

    if best_row is not None:
        if split_code == "cv4":
            acc = best_row["cv4_acc"] * 100
            f1 = best_row["cv4_f1_macro"] * 100
            rec = best_row["cv4_recall_palsu"] * 100
            auc = best_row["cv4_roc_auc"]
            ctx = "Model terbaik: " + best_label + " · 200 citra unik (180 Asli, 20 Palsu dari 4 lembar)"
        else:
            acc = best_row["test_acc"] * 100
            f1 = best_row["test_f1_macro"] * 100
            rec = best_row["test_recall_palsu"] * 100
            auc = best_row["test_roc_auc"]
            ctx = "Model terbaik: " + best_label + " · 35 citra uji (30 Asli, 5 Palsu dari 1 lembar)"

        st.html(
            f"""
            <div class="rc-kpi-grid">
                <div class="rc-kpi-card emphasis">
                    <div class="rc-kpi-label">Accuracy</div>
                    <div class="rc-kpi-value">{acc:.2f}%</div>
                    <div class="rc-kpi-note">{best_label}</div>
                </div>
                <div class="rc-kpi-card">
                    <div class="rc-kpi-label">Macro F1</div>
                    <div class="rc-kpi-value">{f1:.2f}%</div>
                    <div class="rc-kpi-note">Rata-rata seimbang 2 kelas</div>
                </div>
                <div class="rc-kpi-card">
                    <div class="rc-kpi-label">Recall Kelas Palsu</div>
                    <div class="rc-kpi-value">{rec:.2f}%</div>
                    <div class="rc-kpi-note">Sensitivitas deteksi uang palsu</div>
                </div>
                <div class="rc-kpi-card">
                    <div class="rc-kpi-label">ROC-AUC</div>
                    <div class="rc-kpi-value">{auc:.4f}</div>
                    <div class="rc-kpi-note">Daya pisah probabilitas kelas</div>
                </div>
            </div>
            """
        )
        st.caption(
            f"{ctx}. Catatan: skor hingga 100% diperoleh pada cakupan dataset uji Money2 yang terbatas "
            "(20 citra palsu unik dari 4 lembar fisik) sehingga bukan jaminan akurasi sempurna di luar kondisi dataset."
        )

    tab_perf, tab_cm, tab_curve, tab_detail = st.tabs(
        [
            "Perbandingan Performa",
            "Confusion Matrix",
            "Kurva Training",
            "Detail Metrik",
        ]
    )

    with tab_perf:
        fig_bar = make_metric_comparison_fig(summary_df, split_code)
        st.pyplot(fig_bar, width="stretch")
        plt.close(fig_bar)

        def _fmt(key: str, col: str) -> str:
            r = get_model_summary_row(summary_df, key)
            return f"{r[col] * 100:.2f}%" if r and col in r else "N/A"

        st.html(
            f"""
            <div class="rc-card" style="margin-top:0.5rem;">
                <div class="rc-card-title">Ringkasan Komparasi 4 Konfigurasi</div>
                <p class="rc-card-body">
                    Pada 4-Fold Group CV (200 citra unik), <strong>MobileNetV2 (RGB)</strong> mencatat Macro F1
                    <strong>{_fmt('mobilenet_v2_rgb', 'cv4_f1_macro')}</strong> dan <strong>MobileNetV2 (CLAHE)</strong>
                    <strong>{_fmt('mobilenet_v2_clahe', 'cv4_f1_macro')}</strong>. Arsitektur latih dari awal
                    <strong>Custom CNN (CLAHE)</strong> mencapai <strong>{_fmt('custom_cnn_clahe', 'cv4_f1_macro')}</strong>
                    dan <strong>Custom CNN (RGB)</strong> mencapai <strong>{_fmt('custom_cnn_rgb', 'cv4_f1_macro')}</strong>.
                </p>
            </div>
            """
        )

    with tab_cm:
        cm_options = ["Bandingkan Semua Model (4 Model)"] + [MODEL_META[k]["label"] for k in MODEL_META]
        label_to_key = {MODEL_META[k]["label"]: k for k in MODEL_META}
        cm_choice = st.selectbox("Pilih tampilan Confusion Matrix", options=cm_options, key="cm_model_select")

        if cm_choice.startswith("Bandingkan"):
            chosen_keys = list(MODEL_META.keys())
            fig_cm = make_confusion_matrix_fig(exp_json, chosen_keys, split_code)
            st.pyplot(fig_cm, width="stretch")
            plt.close(fig_cm)
        else:
            k = label_to_key[cm_choice]
            cm_l, cm_r = st.columns([1.0, 1.15], gap="large")
            with cm_l:
                fig_cm = make_confusion_matrix_fig(exp_json, [k], split_code)
                st.pyplot(fig_cm, width="stretch")
                plt.close(fig_cm)
            with cm_r:
                m = exp_json["group_cv_4fold"][k]["pooled_oof"] if split_code == "cv4" else exp_json["holdout"][k]["test_metrics"]
                cm_arr = confusion_matrix(m["y_true"], m["y_pred"], labels=[0, 1])
                tn, fp, fn, tp = int(cm_arr[0, 0]), int(cm_arr[0, 1]), int(cm_arr[1, 0]), int(cm_arr[1, 1])
                st.html(
                    f"""
                    <div class="rc-card">
                        <div class="rc-card-title">Rincian Kesalahan: {cm_choice}</div>
                        <p class="rc-card-body" style="margin-bottom:0.75rem;">
                            True Negative (Asli benar): <strong class="mono">{tn}</strong><br/>
                            False Positive (Asli ditebak Palsu): <strong class="mono">{fp}</strong><br/>
                            False Negative (Palsu ditebak Asli): <strong class="mono">{fn}</strong><br/>
                            True Positive (Palsu benar): <strong class="mono">{tp}</strong>
                        </p>
                        <p class="rc-card-body">
                            Precision Palsu: <strong class="mono">{m['precision_palsu'] * 100:.2f}%</strong> ·
                            Recall Palsu: <strong class="mono">{m['recall_palsu'] * 100:.2f}%</strong> ·
                            ROC-AUC: <strong class="mono">{m['roc_auc']:.4f}</strong>
                        </p>
                    </div>
                    """
                )

    with tab_curve:
        selected_curve_keys = st.multiselect(
            "Pilih model untuk ditampilkan pada grafik training",
            options=list(MODEL_META.keys()),
            default=["mobilenet_v2_rgb", "custom_cnn_clahe"],
            format_func=lambda k: MODEL_META[k]["label"],
        )
        if not selected_curve_keys:
            st.info("Pilih minimal satu model untuk menampilkan kurva loss dan validasi per epoch.")
        else:
            fig_curve = make_learning_curve_fig(selected_curve_keys)
            if fig_curve is not None:
                st.pyplot(fig_curve, width="stretch")
                plt.close(fig_curve)
            else:
                st.warning("Berkas riwayat training (history_*.json) tidak ditemukan di folder results/.")

    with tab_detail:
        if split_code == "cv4":
            cols_show = ["model", "total_params", "cv4_acc", "cv4_precision_macro", "cv4_recall_macro", "cv4_f1_macro", "cv4_precision_palsu", "cv4_recall_palsu", "cv4_roc_auc"]
            rename_map = {
                "model": "Model",
                "total_params": "Parameter",
                "cv4_acc": "Accuracy",
                "cv4_precision_macro": "Prec. Macro",
                "cv4_recall_macro": "Rec. Macro",
                "cv4_f1_macro": "Macro F1",
                "cv4_precision_palsu": "Prec. Palsu",
                "cv4_recall_palsu": "Recall Palsu",
                "cv4_roc_auc": "ROC-AUC",
            }
        else:
            cols_show = ["model", "best_epoch", "train_time_sec", "test_acc", "test_precision_macro", "test_recall_macro", "test_f1_macro", "test_recall_palsu", "test_roc_auc"]
            rename_map = {
                "model": "Model",
                "best_epoch": "Epoch Terbaik",
                "train_time_sec": "Durasi (dtk)",
                "test_acc": "Accuracy",
                "test_precision_macro": "Prec. Macro",
                "test_recall_macro": "Rec. Macro",
                "test_f1_macro": "Macro F1",
                "test_recall_palsu": "Recall Palsu",
                "test_roc_auc": "ROC-AUC",
            }
        existing_cols = [c for c in cols_show if c in summary_df.columns]
        st.dataframe(summary_df[existing_cols].rename(columns=rename_map), hide_index=True, width="stretch")
        st.caption("Sumber data: results/experiment_summary.csv (skala metrik 0 hingga 1).")

        gradcam_img = RESULTS_DIR / "eval_gradcam_samples.png"
        if gradcam_img.exists():
            with st.expander("Lihat Sampel Resmi Grad-CAM pada Holdout Test", expanded=False):
                st.image(str(gradcam_img), caption="Visualisasi area fokus model terbaik pada sampel Asli dan Palsu.", width="stretch")


def render_dataset_page() -> None:
    audit = load_json_if_exists(str(RESULTS_DIR / "audit_summary.json"))
    splits = load_json_if_exists(str(RESULTS_DIR / "split_summary.json"))
    df_splits = load_csv_if_exists(str(SPLITS_DIR / "dataset_splits.csv"))

    st.html(
        """
        <div class="rc-page-head">
            <h2 class="rc-page-title">Dataset Money2 & Simulasi CLAHE</h2>
            <p class="rc-page-desc">
                Ringkasan audit duplikasi MD5, distribusi kelas, pembagian Group-Aware, dan simulasi peningkatan kontras CLAHE.
            </p>
        </div>
        """
    )

    if audit is None:
        st.warning("Ringkasan audit dataset belum tersedia. Jalankan python -m src.data_audit terlebih dahulu.")
        return

    total_groups = sum(info["num_groups"] for info in audit["folders"].values())
    asli_clean = audit["class_counts_clean"].get("Asli", 0)
    palsu_clean = audit["class_counts_clean"].get("Palsu", 0)
    palsu_groups = sum(info["num_groups"] for info in audit["folders"].values() if info["class_name"] == "Palsu")
    asli_groups = total_groups - palsu_groups

    st.html(
        f"""
        <div class="rc-kpi-grid">
            <div class="rc-kpi-card">
                <div class="rc-kpi-label">Dataset Awal</div>
                <div class="rc-kpi-value">{audit['raw_total']}</div>
                <div class="rc-kpi-note">Total berkas mentah JPEG</div>
            </div>
            <div class="rc-kpi-card">
                <div class="rc-kpi-label">Duplikat Dihapus</div>
                <div class="rc-kpi-value" style="color:var(--danger-text);">{audit['duplicate_total']}</div>
                <div class="rc-kpi-note">Identik bit-per-bit (hash MD5)</div>
            </div>
            <div class="rc-kpi-card emphasis">
                <div class="rc-kpi-label">Dataset Unik</div>
                <div class="rc-kpi-value">{audit['clean_total']}</div>
                <div class="rc-kpi-note">{asli_clean} Asli · {palsu_clean} Palsu</div>
            </div>
            <div class="rc-kpi-card">
                <div class="rc-kpi-label">Grup Lembar Uang</div>
                <div class="rc-kpi-value">{total_groups}</div>
                <div class="rc-kpi-note">{asli_groups} lembar Asli · {palsu_groups} lembar Palsu</div>
            </div>
        </div>
        """
    )

    # Distribution visual + clear audit note
    st.html('<div class="rc-sec-head"><h3 class="rc-sec-title">Distribusi Kelas & Lembar Uang</h3></div>')
    dist_l, dist_r = st.columns([1.25, 1.0], gap="large")
    with dist_l:
        fig_dist = make_dataset_distribution_fig(audit)
        st.pyplot(fig_dist, width="stretch")
        plt.close(fig_dist)
    with dist_r:
        palsu_group_names = []
        for f_name in ("100 P", "50 P"):
            palsu_group_names.extend(audit["folders"][f_name]["unique_groups"])
        st.html(
            f"""
            <div class="rc-card">
                <div class="rc-card-title">Temuan Audit Ketidakseimbangan Data</div>
                <p class="rc-card-body" style="margin-bottom:0.75rem;">
                    Setelah 160 file salinan identik dihapus dari folder <code>100 P</code> (80 duplikat) dan
                    <code>50 P</code> (80 duplikat), komposisi bersih menjadi <strong>{asli_clean} citra Asli</strong>
                    dan <strong>{palsu_clean} citra Palsu</strong> (rasio 9:1).
                </p>
                <p class="rc-card-body">
                    Seluruh <strong>{palsu_clean} citra palsu hanya berasal dari {palsu_groups} grup lembar uang fisik</strong>
                    ({", ".join(palsu_group_names)}), masing-masing difoto 5 kali. Hal ini membuat evaluasi berbasis
                    grup lembar menjadi krusial agar tidak terjadi kebocoran data.
                </p>
            </div>
            """
        )

    # Group-Aware Splitting
    if splits is not None:
        st.html(
            '<div class="rc-sec-head"><h3 class="rc-sec-title">Pembagian Dataset (Group-Aware Splitting)</h3>'
            '<span class="rc-sec-sub">5 foto dari lembar yang sama selalu ditempatkan pada satu partisi</span></div>'
        )
        split_view = st.radio(
            "Skema pembagian",
            options=["Holdout Split (Train / Val / Test)", "4-Fold Group Cross-Validation"],
            horizontal=True,
            label_visibility="collapsed",
            key="split_view_radio",
        )
        if split_view.startswith("Holdout"):
            rows = [
                {
                    "Partisi": k.capitalize(),
                    "Total Citra": v["total"],
                    "Asli": v["Asli"],
                    "Palsu": v["Palsu"],
                    "Jumlah Grup": v["num_groups"],
                    "Grup Palsu": ", ".join(v["palsu_groups"]),
                }
                for k, v in splits["holdout_splits"].items()
            ]
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        else:
            rows = [
                {
                    "Fold": k.replace("_", " ").upper(),
                    "Total Citra Uji": v["total"],
                    "Asli": v["Asli"],
                    "Palsu": v["Palsu"],
                    "Grup Palsu Uji": ", ".join(v["palsu_groups"]),
                }
                for k, v in splits["cv_folds"].items()
            ]
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

        with st.expander("Lihat Rincian Folder & Daftar Grup Lembar", expanded=False):
            folder_rows = [
                {
                    "Folder": fname,
                    "Kelas": info["class_name"],
                    "Pecahan": info["denomination"],
                    "Mentah": info["raw_count"],
                    "Duplikat": info["duplicate_count"],
                    "Unik": info["unique_count"],
                    "Jumlah Grup": info["num_groups"],
                }
                for fname, info in audit["folders"].items()
            ]
            st.dataframe(pd.DataFrame(folder_rows), hide_index=True, width="stretch")

    # Interactive CLAHE Simulation
    st.html(
        '<div class="rc-sec-head"><h3 class="rc-sec-title">Simulasi Interaktif CLAHE</h3>'
        '<span class="rc-sec-sub">Uji pengaruh Clip Limit dan Grid Tile pada kontras tanda air</span></div>'
    )
    if df_splits is not None and not df_splits.empty:
        test_only = df_splits[df_splits["split"] == "test"].reset_index(drop=True)
        sc1, sc2, sc3 = st.columns([1.5, 1.0, 0.9], gap="medium")
        with sc1:
            lab_idx = st.selectbox(
                "Pilih gambar sampel",
                options=list(range(len(test_only))),
                format_func=lambda i: f"{test_only.iloc[i]['clean_filename']} ({test_only.iloc[i]['class_name']}, {test_only.iloc[i]['denomination']})",
                key="clahe_lab_sample",
            )
        with sc2:
            clip_val = st.slider("Clip Limit", min_value=1.0, max_value=6.0, value=2.0, step=0.5, key="clahe_clip_slider")
        with sc3:
            tile_val = st.selectbox("Grid Tile", options=[4, 8, 16], index=1, format_func=lambda t: f"{t} x {t}", key="clahe_tile_select")

        sample_p = resolve_clean_image_path(test_only.iloc[lab_idx])
        if sample_p.exists():
            with Image.open(sample_p) as sim_img:
                sim_rgb = ImageOps.exif_transpose(sim_img).convert("RGB")
                fig_sim, sim_clahe = make_luminance_histogram_fig(sim_rgb, clip_limit=clip_val, tile_size=tile_val)
                s1, s2 = st.columns(2, gap="large")
                with s1:
                    st.html('<div class="rc-img-head"><span>Sebelum CLAHE (RGB Asli)</span><span class="rc-img-sub">Asli</span></div>')
                    st.image(make_uniform_display_canvas(sim_rgb, target_size=380), width="stretch")
                with s2:
                    st.html(
                        f'<div class="rc-img-head"><span>Sesudah CLAHE (LAB-L)</span>'
                        f'<span class="rc-img-sub">clip={clip_val:.1f}, tile={tile_val}x{tile_val}</span></div>'
                    )
                    st.image(make_uniform_display_canvas(sim_clahe, target_size=380), width="stretch")

                with st.expander("Lihat Histogram Luminance & Detail Teknis CLAHE", expanded=False):
                    st.pyplot(fig_sim, width="stretch")
                    st.caption(
                        "CLAHE diterapkan pada kanal L di ruang warna LAB untuk memperjelas kontras lokal bayangan tanda air "
                        "tanpa mengubah rona warna pada kanal a dan b. Model CLAHE terlatih memakai parameter baku clip=2.0, tile=8x8."
                    )
                plt.close(fig_sim)

    # Progressive EDA Gallery (1 visual at a time via tabs)
    st.html(
        '<div class="rc-sec-head"><h3 class="rc-sec-title">Galeri Eksplorasi Data (EDA)</h3>'
        '<span class="rc-sec-sub">Pilih kategori visualisasi untuk melihat grafik hasil audit</span></div>'
    )
    eda_tabs = st.tabs(["Audit Duplikasi", "Sampel Citra", "Perbandingan CLAHE", "Distribusi Split"])
    eda_specs = [
        ("eda_duplicate_audit.png", "Perbandingan jumlah citra unik vs 160 duplikat identik MD5 per folder."),
        ("eda_sample_grid.png", "Contoh citra area tanda air pecahan Rp50.000 dan Rp100.000 setelah deduplikasi."),
        ("eda_clahe_comparison.png", "Perbandingan visual RGB standar vs CLAHE pada empat kategori dataset."),
        ("eda_split_distribution.png", "Distribusi data Train, Validation, dan Test pada Group-Aware Split."),
    ]
    for tab_obj, (fname, cap) in zip(eda_tabs, eda_specs):
        with tab_obj:
            p = RESULTS_DIR / fname
            if p.exists():
                st.image(str(p), caption=cap, width="stretch")
            else:
                st.info(f"Visualisasi {fname} belum tersedia di folder results/.")


def render_metodologi_page() -> None:
    st.html(
        """
        <div class="rc-page-head">
            <h2 class="rc-page-title">Metodologi Penelitian</h2>
            <p class="rc-page-desc">
                <strong>Judul Penelitian:</strong> Klasifikasi Keaslian Uang Rupiah Menggunakan Convolutional Neural Network (CNN).
            </p>
        </div>
        """
    )

    st.html('<div class="rc-sec-head"><h3 class="rc-sec-title">Alur Pipeline Penelitian</h3></div>')
    pipeline_steps = [
        ("01", "Dataset", "360 foto close-up tanda air pecahan Rp50.000 & Rp100.000 (Money2)."),
        ("02", "Deduplication", "Audit hash MD5 menghapus 160 duplikat identik menjadi 200 citra unik."),
        ("03", "Group-Aware Split", "Pemisahan 40 lembar fisik tanpa tumpang tindih antara train, val, test."),
        ("04", "Preprocessing", "Koreksi EXIF, resize 224x224 LANCZOS, RGB standar atau CLAHE (LAB-L)."),
        ("05", "CNN Training", "Pelatihan Custom CNN 4-blok & MobileNetV2 dengan balanced sampling."),
        ("06", "Evaluation", "Pengujian Holdout Test & 4-Fold Group CV (F1, Precision, Recall, AUC)."),
        ("07", "Prediction", "Inferensi probabilitas kelas Asli vs Palsu dengan ambang batas terkalibrasi."),
        ("08", "Grad-CAM", "Peta aktivasi gradien konvolusi terakhir untuk meninjau area fokus CNN."),
    ]
    flow_cards = "".join(
        f"""
        <div class="rc-flow-step">
            <div class="rc-flow-num">TAHAP {num}</div>
            <div class="rc-flow-name">{title}</div>
            <div class="rc-flow-desc">{desc}</div>
        </div>
        """
        for num, title, desc in pipeline_steps
    )
    st.html(f'<div class="rc-flow">{flow_cards}</div>')

    st.html('<div class="rc-sec-head"><h3 class="rc-sec-title">Detail Teknis & Ruang Lingkup</h3></div>')

    with st.expander("Arsitektur Model: Custom CNN vs MobileNetV2 Transfer Learning", expanded=True):
        st.markdown(
            "- **CustomWatermarkCNN (405.474 parameter)**: 4 blok konvolusi (`32 -> 64 -> 128 -> 256` kanal) dengan "
            "`BatchNorm2d`, `ReLU`, `MaxPool2d`, `AdaptiveAvgPool2d`, dan classifier berlapis Dropout (`0.4` dan `0.3`). "
            "Dirancang ringan agar sesuai untuk ukuran dataset terbatas.\n"
            "- **MobileNetV2 Transfer Learning (2.226.434 parameter)**: menggunakan bobot pra-latih ImageNet dengan "
            "fine-tuning pada 5 blok konvolusi terakhir menggunakan differential learning rate serta kepala klasifikasi "
            "`Dropout(0.4) + Linear(1280 -> 2)`."
        )

    with st.expander("Pra-pemrosesan RGB Standar & CLAHE (LAB)", expanded=False):
        st.markdown(
            "- **RGB Standar**: koreksi orientasi EXIF, konversi RGB, resize LANCZOS ke `224 x 224` piksel, dan normalisasi "
            "menggunakan rata-rata `[0.485, 0.456, 0.406]` serta standar deviasi `[0.229, 0.224, 0.225]`.\n"
            "- **CLAHE**: citra diubah ke ruang warna LAB, lalu *Contrast Limited Adaptive Histogram Equalization* "
            "(`clipLimit=2.0`, `tileGridSize=8x8`) diterapkan khusus pada kanal Luminance (`L`) pada skala `224 x 224` "
            "agar kontras tanda air lebih tegas tanpa mengubah warna kertas uang."
        )

    with st.expander("Interpretabilitas Visual dengan Grad-CAM", expanded=False):
        st.markdown(
            "Gradient-weighted Class Activation Mapping (Grad-CAM) menghitung gradien skor kelas prediksi terhadap "
            "peta fitur lapisan konvolusi terakhir (`block4[2]` pada Custom CNN dan `features[-1]` pada MobileNetV2). "
            "Peta panas berwarna merah hingga kuning menunjukkan area citra yang paling berpengaruh pada keputusan model."
        )

    with st.expander("Evaluasi Model & Penanganan Ketidakseimbangan Kelas", expanded=False):
        st.markdown(
            "- **Ketidakseimbangan data**: 180 citra Asli berbanding 20 citra Palsu (rasio 9:1) ditangani saat pelatihan "
            "menggunakan `WeightedRandomSampler`, bobot kelas minoritas pada fungsi loss, serta augmentasi orientasi dan "
            "keseimbangan warna.\n"
            "- **Validasi ketat**: evaluasi dilakukan dengan **Group-Aware Holdout** (35 citra uji) dan **4-Fold Group "
            "Cross-Validation** (seluruh 200 citra unik) menggunakan metrik Accuracy, Macro F1, Precision/Recall Palsu, dan ROC-AUC."
        )

    with st.expander("Ruang Lingkup Penelitian & Keterbatasan Dataset", expanded=False):
        st.markdown(
            "- Model hanya dilatih pada foto **close-up area tanda air (watermark)** pecahan **Rp50.000** dan **Rp100.000** "
            "dalam kondisi diterawang sesuai dataset Money2.\n"
            "- Karena jumlah sampel palsu unik terbatas pada **20 citra dari 4 lembar uang fisik**, generalisasi ke "
            "pecahan lain, foto selembar uang utuh tanpa penerawangan, atau teknik pemalsuan baru belum terwakili.\n"
            "- Kamera RGB biasa tidak memeriksa fitur keamanan non-visual seperti tekstur cetak intaglio (diraba), pendaran "
            "tinta UV, maupun tinta magnetik."
        )

    st.html(
        """
        <div class="rc-notice">
            <div class="rc-notice-title">Disclaimer Akademik</div>
            <p class="rc-notice-body">
                RupiahCheck merupakan prototipe penelitian akademik mata kuliah Pengolahan Citra Digital (PCD) dan
                <strong>bukan pengganti pemeriksaan keaslian uang resmi oleh Bank Indonesia</strong>. Untuk verifikasi resmi,
                tetap gunakan metode 3D (Dilihat, Diraba, Diterawang) beserta alat uji lampu UV dan detektor magnetik.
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
    summary_df = load_csv_if_exists(str(RESULTS_DIR / "experiment_summary.csv"))

    default_key = exp_json.get("best_model_name") if exp_json else available[0][0]
    keys = [k for k, _ in available]
    default_idx = keys.index(default_key) if default_key in keys else 0

    with st.sidebar:
        st.html(
            """
            <div class="rc-sb-brand">
                <span class="rc-logo-mark" aria-hidden="true">RC</span>
                <div>
                    <div class="rc-sb-name">RupiahCheck</div>
                    <div class="rc-sb-tag">Deteksi Watermark CNN</div>
                </div>
            </div>
            """
        )

        st.html('<div class="rc-sb-section">Model Klasifikasi</div>')
        selected_key = st.selectbox(
            "Pilih model CNN",
            options=keys,
            index=default_idx,
            format_func=lambda k: (
                f"{MODEL_META[k]['label']} · Utama" if k == default_key else MODEL_META[k]["label"]
            ),
            label_visibility="collapsed",
        )

        st.html(
            """
            <div class="rc-sb-guide">
                <div class="rc-sb-guide-title">Panduan Pengambilan Foto</div>
                <ul>
                    <li>Fokus close-up pada area tanda air (watermark) Rp50.000 atau Rp100.000.</li>
                    <li>Terawang uang ke sumber cahaya yang merata.</li>
                    <li>Hindari pantulan lampu langsung atau gambar buram.</li>
                </ul>
            </div>
            """
        )

        sel_row = get_model_summary_row(summary_df, selected_key)
        params_fmt = f"{int(sel_row['total_params']):,}".replace(",", ".") if sel_row is not None else "N/A"

        with st.expander("Pengaturan Lanjutan", expanded=False):
            palsu_threshold = st.slider(
                "Threshold klasifikasi Palsu",
                min_value=0.10,
                max_value=0.90,
                value=0.50,
                step=0.05,
                help="Citra diprediksi Uang Palsu jika probabilitas kelas Palsu mencapai atau melebihi nilai ini.",
            )
            show_gradcam = st.checkbox("Tampilkan visualisasi Grad-CAM", value=True)
            cam_alpha = st.slider(
                "Opasitas Grad-CAM (alpha)",
                min_value=0.15,
                max_value=0.75,
                value=0.42,
                step=0.03,
                disabled=not show_gradcam,
                help="Mengatur ketebalan overlay warna heatmap di atas citra tanda air.",
            )
            st.html(
                f"""
                <div class="rc-spec-list">
                    <div class="rc-spec-row">
                        <span class="rc-spec-k">Arsitektur</span>
                        <span class="rc-spec-v">{MODEL_META[selected_key]['arch_label']}</span>
                    </div>
                    <div class="rc-spec-row">
                        <span class="rc-spec-k">Pra-pemrosesan</span>
                        <span class="rc-spec-v">{MODEL_META[selected_key]['preproc_short']}</span>
                    </div>
                    <div class="rc-spec-row">
                        <span class="rc-spec-k">Parameter</span>
                        <span class="rc-spec-v">{params_fmt}</span>
                    </div>
                    <div class="rc-spec-row">
                        <span class="rc-spec-k">Ukuran input</span>
                        <span class="rc-spec-v">{IMG_SIZE} x {IMG_SIZE} px</span>
                    </div>
                </div>
                """
            )

    active_page = render_topbar_and_nav()
    selected_path = dict(available)[selected_key]

    if active_page == "Uji Keaslian":
        render_uji_keaslian_page(
            selected_key=selected_key,
            selected_path=selected_path,
            available_models=available,
            show_gradcam=show_gradcam,
            cam_alpha=cam_alpha,
            palsu_threshold=palsu_threshold,
        )
    elif active_page == "Evaluasi Model":
        render_evaluasi_page()
    elif active_page == "Dataset & CLAHE":
        render_dataset_page()
    else:
        render_metodologi_page()


if __name__ == "__main__":
    main()
