from __future__ import annotations

import streamlit as st


def inject_global_styles() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

        :root {
            --deep-purple: #241844;
            --text-purple: #3A2761;
            --primary: #7262F9;
            --pink: #FD3488;
            --page: #F5F5FE;
            --surface: #FFFFFF;
            --soft-surface: #F3F2FF;
            --soft-pink: #FDDDF1;
            --border: rgba(114,98,249,.13);
            --muted-purple: #AC95DA;
            --secondary-purple: #9071CE;
        }

        html, body, [class*="css"], [data-testid="stAppViewContainer"] {
            font-family: 'Plus Jakarta Sans', 'Segoe UI', system-ui, sans-serif !important;
        }

        [data-testid="stAppViewContainer"] {
            background: var(--page);
        }

        [data-testid="stHeader"] {
            background: transparent;
            height: 0;
        }

        [data-testid="stSidebar"],
        [data-testid="collapsedControl"],
        [data-testid="stToolbar"],
        .stDeployButton,
        #MainMenu,
        footer {
            display: none !important;
        }

        .block-container {
            max-width: 1320px;
            padding-top: 1rem;
            padding-bottom: 120px;
            padding-left: 2rem;
            padding-right: 2rem;
        }

        .app-topbar-shell {
            display: grid;
            grid-template-columns: 1fr 1.45fr 1fr;
            align-items: center;
            gap: 1rem;
            background: var(--surface);
            border: 1px solid var(--border);
            border-radius: 20px;
            padding: 0.75rem 1rem;
            margin-bottom: 24px;
        }

        .brand-wrap {
            display: flex;
            align-items: center;
            gap: 0.7rem;
        }

        .brand-orb {
            width: 34px;
            height: 34px;
            border-radius: 50%;
            background: linear-gradient(140deg, var(--primary), var(--pink));
            box-shadow: 0 8px 20px rgba(114,98,249,.28);
        }

        .brand-title {
            color: var(--text-purple);
            font-weight: 700;
            font-size: 1rem;
        }

        [data-testid="stTextInput"]:has(input[aria-label="Uygulama araması"]) {
            margin-bottom: 0;
        }

        [data-testid="stTextInput"] input[aria-label="Uygulama araması"] {
            border: 1px solid var(--border);
            background: var(--soft-surface);
            color: var(--text-purple);
            border-radius: 999px;
            padding: 0.55rem 0.95rem;
            font-size: 0.9rem;
            min-height: 40px;
        }

        [data-testid="stTextInput"] input[aria-label="Uygulama araması"]::placeholder {
            color: var(--muted-purple);
            opacity: 1;
        }

        .topbar-search-results {
            margin-top: 0.42rem;
            background: var(--surface);
            border: 1px solid var(--border);
            border-radius: 14px;
            padding: 0.5rem;
            box-shadow: 0 12px 28px rgba(57, 40, 109, .08);
        }

        .search-hit-meta {
            border: 1px solid var(--border);
            border-radius: 12px;
            background: #fcfbff;
            padding: 0.55rem 0.62rem;
            margin-bottom: 0.36rem;
        }

        .search-hit-title {
            color: var(--deep-purple);
            font-size: .88rem;
            font-weight: 700;
        }

        .search-hit-page {
            color: var(--secondary-purple);
            font-size: .75rem;
            font-weight: 600;
            margin-top: .08rem;
        }

        .search-hit-desc {
            color: var(--muted-purple);
            font-size: .74rem;
            margin-top: .16rem;
        }

        .search-no-result {
            color: var(--secondary-purple);
            font-size: .82rem;
            padding: 0.45rem 0.25rem 0.3rem;
        }

        .topbar-search-results .stButton button {
            border-radius: 10px;
            min-height: 2rem;
            border: 1px solid var(--border);
            background: var(--soft-surface);
            color: var(--text-purple);
            font-size: .78rem;
            font-weight: 600;
            margin-bottom: 0.4rem;
        }

        .topbar-actions {
            display: flex;
            justify-content: flex-end;
            gap: 0.5rem;
        }

        .icon-btn {
            width: 34px;
            height: 34px;
            border: 1px solid var(--border);
            border-radius: 50%;
            display: grid;
            place-items: center;
            color: var(--secondary-purple);
            background: var(--surface);
            transition: all .2s ease;
            font-size: 0.85rem;
        }

        .icon-btn:hover {
            color: var(--primary);
            border-color: rgba(114,98,249,.38);
            transform: translateY(-1px);
        }

        .panel-grid {
            display: grid;
            grid-template-columns: 1.3fr 1fr;
            gap: 1rem;
            margin-bottom: 1rem;
        }

        .panel-col {
            min-width: 0;
        }

        .panel-title {
            font-size: clamp(2.1rem, 4.8vw, 3.3rem);
            color: var(--deep-purple);
            line-height: 1.02;
            font-weight: 800;
            margin: 0 0 0.85rem 0;
        }

        .surface-card {
            background: var(--surface);
            border: 1px solid var(--border);
            border-radius: 24px;
            padding: 1rem 1.05rem;
        }

        .hero-card {
            background: linear-gradient(145deg, #241844 0%, #33235e 58%, #44307b 100%);
            border: 1px solid rgba(255,255,255,.14);
            border-radius: 24px;
            padding: 1rem;
            color: #fff;
        }

        .hero-head {
            display: flex;
            justify-content: space-between;
            gap: 0.75rem;
            margin-bottom: 0.8rem;
        }

        .hero-label {
            color: #E9E0FF;
            font-size: 0.78rem;
            text-transform: uppercase;
            letter-spacing: .08em;
        }

        .hero-sub {
            color: #d9cfff;
            font-size: 0.88rem;
            font-weight: 600;
            margin-top: 0.25rem;
        }

        .hero-decos {
            display: flex;
            gap: .4rem;
        }

        .hero-decos span {
            width: 28px;
            height: 28px;
            border-radius: 50%;
            border: 1px solid rgba(255,255,255,.24);
            background: rgba(255,255,255,.08);
        }

        .radial-wrap {
            display: grid;
            place-items: center;
            margin: 0.9rem 0 0.8rem;
        }

        .radial {
            --p: 18.4;
            width: 205px;
            aspect-ratio: 1;
            border-radius: 50%;
            background:
                conic-gradient(#FD3488 calc(var(--p) * 1%), #7262F9 calc(var(--p) * 1%), rgba(255,255,255,.18) 0);
            display: grid;
            place-items: center;
            position: relative;
        }

        .radial::before {
            content: "";
            position: absolute;
            width: 73%;
            height: 73%;
            border-radius: 50%;
            background: #2c1d53;
            border: 1px solid rgba(255,255,255,.14);
        }

        .radial-core {
            position: relative;
            z-index: 1;
            text-align: center;
        }

        .radial-value {
            font-size: 2rem;
            font-weight: 800;
            line-height: 1;
        }

        .radial-label {
            color: #ddd1ff;
            font-size: 0.8rem;
            margin-top: .22rem;
            text-transform: uppercase;
            letter-spacing: .09em;
        }

        .hero-caption {
            color: #cec2f9;
            text-align: center;
            font-size: 0.78rem;
            margin-bottom: 0.6rem;
        }

        .hero-metrics {
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: .45rem;
            margin-bottom: 0.65rem;
        }

        .hero-metric {
            border: 1px solid rgba(255,255,255,.14);
            border-radius: 14px;
            background: rgba(255,255,255,.07);
            padding: .52rem;
        }

        .hero-metric b {
            font-size: 1.03rem;
        }

        .hero-metric span {
            display: block;
            font-size: .72rem;
            color: #d7c8ff;
            margin-bottom: .15rem;
        }

        .hero-note {
            font-size: .82rem;
            color: #e4daff;
        }

        .split-two {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: .7rem;
            margin-top: .7rem;
        }

        .card-title {
            color: var(--text-purple);
            font-size: .95rem;
            font-weight: 700;
            margin: 0;
        }

        .card-sub {
            color: var(--muted-purple);
            font-size: .8rem;
            margin-top: .2rem;
        }

        .model-name {
            margin: .65rem 0 .55rem;
            color: var(--deep-purple);
            font-size: 1.75rem;
            font-weight: 800;
            line-height: 1;
        }

        .chip-row {
            display: flex;
            flex-wrap: wrap;
            gap: .45rem;
        }

        .chip {
            border-radius: 999px;
            border: 1px solid var(--border);
            background: var(--soft-surface);
            color: var(--secondary-purple);
            padding: .2rem .62rem;
            font-size: .74rem;
            font-weight: 600;
        }

        .small-note {
            margin-top: .55rem;
            color: var(--muted-purple);
            font-size: .78rem;
        }

        .bar-list {
            margin-top: .6rem;
            display: grid;
            gap: .45rem;
        }

        .bar-row {
            display: grid;
            grid-template-columns: 52px 1fr 52px;
            gap: .45rem;
            align-items: center;
            color: var(--text-purple);
            font-size: .76rem;
        }

        .bar-track {
            width: 100%;
            height: 8px;
            border-radius: 999px;
            background: var(--soft-surface);
            overflow: hidden;
        }

        .bar-fill {
            height: 100%;
            border-radius: 999px;
            background: linear-gradient(120deg, #7262F9, #FD3488);
        }

        .identity-title {
            margin: 0 0 .28rem 0;
            font-size: clamp(1.65rem, 2.4vw, 2.2rem);
            color: var(--deep-purple);
            font-weight: 800;
            line-height: 1.1;
        }

        .identity-sub {
            margin: 0 0 .75rem 0;
            color: var(--secondary-purple);
            font-size: .88rem;
        }

        .kpi-grid {
            margin-top: .65rem;
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: .55rem;
        }

        .kpi-box {
            border: 1px solid var(--border);
            border-radius: 16px;
            padding: .6rem .66rem;
            background: var(--soft-surface);
        }

        .kpi-box .k {
            color: var(--muted-purple);
            font-size: .72rem;
        }

        .kpi-box .v {
            color: var(--text-purple);
            font-size: 1rem;
            font-weight: 700;
            margin-top: .2rem;
        }

        .segment-tabs {
            margin: .7rem 0 .75rem;
            display: inline-flex;
            gap: .36rem;
            padding: .28rem;
            border-radius: 999px;
            border: 1px solid var(--border);
            background: var(--surface);
        }

        .segment-tab {
            border-radius: 999px;
            font-size: .78rem;
            padding: .28rem .74rem;
            color: var(--secondary-purple);
            font-weight: 600;
        }

        .segment-tab.active {
            background: var(--deep-purple);
            color: #fff;
        }

        .metric-list {
            display: grid;
            gap: .5rem;
        }

        .metric-row {
            border: 1px solid var(--border);
            border-radius: 15px;
            background: var(--surface);
            padding: .66rem .75rem;
            display: flex;
            justify-content: space-between;
            align-items: baseline;
            gap: .65rem;
        }

        .metric-name {
            font-size: .81rem;
            color: var(--muted-purple);
        }

        .metric-value {
            color: var(--deep-purple);
            font-size: 1.26rem;
            font-weight: 800;
            line-height: 1;
            text-align: right;
        }

        .metric-desc {
            color: var(--secondary-purple);
            font-size: .72rem;
            text-align: right;
        }

        .dots-grid {
            margin-top: .55rem;
            display: grid;
            grid-template-columns: repeat(15, minmax(0, 1fr));
            gap: .26rem;
        }

        .dot {
            width: 100%;
            aspect-ratio: 1;
            border-radius: 50%;
            background: #ddd3fb;
        }

        .dot.pos {
            background: var(--pink);
        }

        .imbalance-note {
            margin-top: .6rem;
            color: var(--secondary-purple);
            font-size: .79rem;
        }

        .selection-card {
            margin-top: .9rem;
            background: var(--surface);
            border: 1px solid var(--border);
            border-radius: 20px;
            padding: .86rem .94rem;
        }

        .status-row {
            margin-top: .7rem;
            display: flex;
            flex-wrap: wrap;
            gap: .4rem;
        }

        .status-chip {
            border-radius: 999px;
            border: 1px solid var(--border);
            padding: .22rem .58rem;
            background: var(--soft-surface);
            color: var(--text-purple);
            font-size: .75rem;
            font-weight: 600;
        }

        .panel-footer {
            margin-top: .95rem;
            border-top: 1px solid var(--border);
            padding-top: .7rem;
            text-align: center;
            color: var(--secondary-purple);
            font-size: .8rem;
            line-height: 1.45;
        }

        .bottom-nav-streamlit {
            position: fixed;
            left: 50%;
            transform: translateX(-50%);
            bottom: 20px;
            z-index: 1000;
            background: rgba(255,255,255,.94);
            border: 1px solid var(--border);
            box-shadow: 0 14px 34px rgba(57,40,109,.14);
            border-radius: 999px;
            padding: .38rem;
            width: min(1120px, calc(100vw - 18px));
            overflow-x: auto;
        }

        .bottom-nav-streamlit [data-testid="stHorizontalBlock"] {
            flex-wrap: nowrap !important;
            gap: .34rem !important;
        }

        .bottom-nav-streamlit .stButton {
            min-width: max-content;
        }

        .bottom-nav-streamlit .stButton > button {
            border-radius: 999px !important;
            font-size: .76rem !important;
            line-height: 1 !important;
            font-weight: 600 !important;
            min-height: 2.15rem !important;
            padding: .52rem .72rem !important;
            white-space: nowrap !important;
        }

        .soft-note {
            background: var(--soft-pink);
            border: 1px solid rgba(253,52,136,.16);
            color: #5b3566;
            border-radius: 14px;
            padding: 0.75rem 0.85rem;
            font-size: 0.88rem;
        }

        .warn-note {
            background: linear-gradient(145deg, #F9EEFF 0%, #FDE6F3 100%);
            border: 1px solid rgba(253,52,136,.25);
            color: #5b3566;
            border-radius: 14px;
            padding: 0.75rem 0.85rem;
            font-size: 0.88rem;
            font-weight: 600;
        }

        .validation-error-card,
        .validation-warning-card {
            border-radius: 14px;
            padding: 0.85rem 0.95rem;
            margin-top: 0.55rem;
            margin-bottom: 0.7rem;
        }

        .validation-error-card {
            background: linear-gradient(145deg, #FFEFF4 0%, #FCE8EE 100%);
            border: 1px solid rgba(210, 49, 112, .33);
            color: #652447;
        }

        .validation-warning-card {
            background: linear-gradient(145deg, #F6F0FF 0%, #F7EDFF 100%);
            border: 1px solid rgba(114, 98, 249, .34);
            color: #4d3b72;
        }

        .validation-title {
            margin: 0;
            font-size: 0.95rem;
            font-weight: 700;
        }

        .validation-list {
            margin: 0.5rem 0 0 1rem;
            padding: 0;
            display: grid;
            gap: 0.2rem;
            font-size: 0.84rem;
            line-height: 1.38;
        }

        .validation-footnote {
            margin: 0.56rem 0 0 0;
            font-size: 0.78rem;
            font-weight: 600;
        }

        .field-error-text {
            margin-top: -0.12rem;
            margin-bottom: 0.25rem;
            color: #A41C50;
            font-size: 0.75rem;
            font-weight: 600;
            line-height: 1.28;
        }

        .global-footer {
            margin-top: 1rem;
            margin-bottom: 1rem;
            text-align: center;
            color: var(--secondary-purple);
            font-size: 0.8rem;
            border-top: 1px solid var(--border);
            padding-top: 0.75rem;
        }

        [data-testid="stElementToolbar"] {
            display: none !important;
        }

        [data-testid="stExpander"] {
            background: #fcfbff;
            border: 1px solid var(--border);
            border-radius: 15px;
            padding: 0.15rem 0.2rem;
            margin-bottom: 0.72rem;
            color: var(--text-purple);
            font-size: 1.02rem;
            font-weight: 600;
        }

        [data-testid="stExpanderDetails"] {
            padding: 0.35rem 1rem 1rem !important;
        }

        [data-testid="stExpanderDetails"] [data-testid="stHorizontalBlock"] {
            gap: 0.82rem;
        }

        [data-testid="stNumberInput"] label {
            margin-bottom: 0.35rem !important;
            font-size: 0.86rem !important;
            color: var(--secondary-purple) !important;
            font-weight: 600 !important;
        }

        [data-testid="stNumberInput"] > div {
            margin-bottom: 0.42rem;
        }

        [data-testid="stNumberInput"] button {
            margin-top: 0 !important;
        }

        [data-testid="stImage"] img {
            border-radius: 14px;
            border: 1px solid var(--border);
            background: var(--surface);
        }

        a {
            color: var(--primary);
        }

        .js-plotly-plot .plotly .main-svg,
        .js-plotly-plot .plotly .bg {
            background: transparent !important;
        }

        @media (max-width: 1099px) {
            .panel-grid {
                grid-template-columns: 1fr;
            }
            .model-name {
                font-size: 1.55rem;
            }
            .app-topbar-shell {
                grid-template-columns: 1fr;
            }
            .topbar-actions {
                justify-content: flex-start;
            }
            [data-testid="stExpanderDetails"] [data-testid="column"] {
                min-width: calc(50% - 0.45rem) !important;
                flex: 1 1 calc(50% - 0.45rem) !important;
            }
        }

        @media (max-width: 719px) {
            .block-container {
                padding-left: 1rem;
                padding-right: 1rem;
                padding-bottom: 130px;
            }
            .panel-title {
                font-size: 2rem;
            }
            .split-two {
                grid-template-columns: 1fr;
            }
            .hero-metrics {
                grid-template-columns: 1fr;
            }
            .bottom-nav-streamlit {
                gap: .2rem;
                padding: .3rem;
                bottom: 14px;
            }
            .bottom-nav-streamlit .stButton > button {
                font-size: .68rem;
                padding: .45rem .54rem;
                gap: .24rem;
            }
            [data-testid="stExpanderDetails"] [data-testid="column"] {
                min-width: 100% !important;
                flex: 1 1 100% !important;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
