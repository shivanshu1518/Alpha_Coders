from __future__ import annotations

import streamlit as st

PALETTE = {
    "bg": "#09090D",
    "surface": "#11121A",
    "surface_alt": "#171926",
    "border": "#26283B",
    "lime": "#B6FF3B",
    "violet": "#8B5CF6",
    "violet_bright": "#A78BFA",
    "cyan": "#22D3EE",
    "amber": "#FBBF24",
    "crimson": "#FB7185",
    "text": "#F4F4F8",
    "muted": "#9CA3AF",
}

_PHONE_SPECS = [
    ("128GB", "₹27.8K", 8, 18, 22, 0, "lime"),
    ("256GB", "₹41.2K", 78, 12, 26, -4, "violet"),
    ("64GB", "₹17.4K", 22, 68, 24, -8, "cyan"),
    ("512GB", "₹54.9K", 86, 62, 28, -12, "lime"),
    ("128GB", "₹24.5K", 48, 28, 30, -16, "violet"),
    ("256GB", "₹38.0K", 62, 76, 25, -6, "lime"),
    ("64GB", "₹15.2K", 14, 44, 29, -20, "violet"),
    ("512GB", "₹49.1K", 36, 84, 23, -11, "cyan"),
]


def _build_3d_phones_stage_html() -> str:
    """Build CSS 3D animated background with gliding smartphones and perspective grid."""
    phone_nodes: list[str] = []
    for idx, (cap, price, x_pct, y_pct, dur_s, delay_s, accent) in enumerate(_PHONE_SPECS):
        anim_name = "gpPhoneFloatA" if idx % 2 == 0 else "gpPhoneFloatB"
        phone_nodes.append(
            f"<div class='gp-bg-phone gp-accent-{accent}' "
            f"style='left:{x_pct}%;top:{y_pct}%;"
            f"animation:{anim_name} {dur_s}s linear {delay_s}s infinite;'>"
            "<div class='gp-phone-body'>"
            "<div class='gp-phone-notch'></div>"
            "<div class='gp-phone-screen'></div>"
            "<div class='gp-phone-cam'></div>"
            "</div>"
            f"<div class='gp-phone-tag'>{cap} · {price}</div>"
            "</div>"
        )

    return (
        "<div class='gp-bg-3d-stage' aria-hidden='true'>"
        "<div class='gp-bg-grid'></div>"
        + "".join(phone_nodes)
        + "</div>"
    )


def inject_greyparrot_theme() -> None:
    """Inject Greyparrot.ai-inspired Obsidian + Violet + Lime CSS & 3D moving phones."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');

        html, body, [class*="css"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        }
        h1, h2, h3, .gp-title {
            font-family: 'Space Grotesk', 'Inter', sans-serif !important;
            letter-spacing: -0.025em;
        }
        code, pre, .gp-mono {
            font-family: 'JetBrains Mono', monospace !important;
        }
        .stApp {
            background:
                radial-gradient(900px 420px at 12% -5%, rgba(139, 92, 246, 0.16), transparent 60%),
                radial-gradient(750px 380px at 90% 4%, rgba(182, 255, 59, 0.10), transparent 60%),
                #09090D;
            color: #F4F4F8;
        }
        [data-testid="stAppViewContainer"],
        [data-testid="stMain"] {
            background: transparent !important;
        }
        header[data-testid="stHeader"] {
            background: rgba(9, 9, 13, 0.55) !important;
            backdrop-filter: blur(8px);
            z-index: 5 !important;
        }
        section[data-testid="stSidebar"] {
            background: linear-gradient(
                180deg, rgba(16, 17, 25, 0.94) 0%, rgba(11, 12, 18, 0.96) 100%
            );
            border-right: 1px solid #26283B;
            backdrop-filter: blur(12px);
            z-index: 4 !important;
        }

        /* Keep interactive foreground elements cleanly above the 3D background stage */
        .gp-hero,
        div[data-testid="stTabs"],
        div[data-testid="stForm"],
        .gp-card,
        .gp-card-lime,
        .gp-card-violet,
        div[data-testid="stPlotlyChart"],
        div[data-testid="stMetric"],
        div[data-testid="stAlert"],
        div[data-testid="stDataFrame"],
        div[data-testid="stExpander"] {
            position: relative;
            z-index: 2;
        }

        /* Full-viewport 3D background stage with moving phones & perspective conveyor grid */
        .gp-bg-3d-stage {
            position: fixed;
            inset: 0;
            pointer-events: none;
            z-index: 0;
            overflow: hidden;
            perspective: 1100px;
            perspective-origin: 55% 42%;
        }
        .gp-bg-grid {
            position: absolute;
            left: -25%;
            right: -25%;
            bottom: -35%;
            height: 95vh;
            background-image:
                linear-gradient(to right, rgba(139, 92, 246, 0.14) 1px, transparent 1px),
                linear-gradient(to bottom, rgba(182, 255, 59, 0.10) 1px, transparent 1px);
            background-size: 64px 64px;
            transform: rotateX(70deg) translateZ(-120px);
            transform-origin: center bottom;
            mask-image: linear-gradient(to top, rgba(0, 0, 0, 0.85), transparent 85%);
            animation: gpGridScroll 14s linear infinite;
        }
        @keyframes gpGridScroll {
            0% { background-position: 0 0; }
            100% { background-position: 0 256px; }
        }

        .gp-bg-phone {
            position: absolute;
            width: 84px;
            height: 162px;
            transform-style: preserve-3d;
            opacity: 0.34;
        }
        .gp-phone-body {
            position: relative;
            width: 100%;
            height: 100%;
            border-radius: 16px;
            border: 1.5px solid rgba(167, 139, 250, 0.55);
            background: linear-gradient(
                145deg,
                rgba(28, 30, 48, 0.72),
                rgba(11, 12, 20, 0.88)
            );
            box-shadow:
                0 14px 34px rgba(0, 0, 0, 0.55),
                inset 0 0 18px rgba(139, 92, 246, 0.22);
            transform-style: preserve-3d;
        }
        .gp-phone-body::after {
            content: "";
            position: absolute;
            inset: 0;
            border-radius: 16px;
            border: 1px solid rgba(182, 255, 59, 0.28);
            transform: translateZ(-10px);
        }
        .gp-accent-lime .gp-phone-body {
            border-color: rgba(182, 255, 59, 0.65);
            box-shadow: 0 14px 36px rgba(182, 255, 59, 0.14);
        }
        .gp-accent-cyan .gp-phone-body {
            border-color: rgba(34, 211, 238, 0.62);
            box-shadow: 0 14px 36px rgba(34, 211, 238, 0.14);
        }
        .gp-phone-notch {
            position: absolute;
            top: 8px;
            left: 50%;
            transform: translateX(-50%);
            width: 26px;
            height: 5px;
            border-radius: 999px;
            background: rgba(244, 244, 248, 0.35);
        }
        .gp-phone-screen {
            position: absolute;
            inset: 10px 6px;
            border-radius: 10px;
            background: linear-gradient(
                160deg,
                rgba(139, 92, 246, 0.26) 0%,
                rgba(182, 255, 59, 0.16) 55%,
                rgba(34, 211, 238, 0.20) 100%
            );
            border: 1px solid rgba(255, 255, 255, 0.08);
        }
        .gp-phone-cam {
            position: absolute;
            top: 16px;
            right: 12px;
            width: 14px;
            height: 20px;
            border-radius: 5px;
            border: 1px solid rgba(255, 255, 255, 0.22);
            background: rgba(9, 9, 13, 0.65);
        }
        .gp-phone-tag {
            margin-top: 6px;
            padding: 2px 7px;
            border-radius: 6px;
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.62rem;
            font-weight: 600;
            text-align: center;
            color: #B6FF3B;
            background: rgba(9, 9, 13, 0.78);
            border: 1px solid rgba(182, 255, 59, 0.42);
            white-space: nowrap;
        }
        .gp-accent-violet .gp-phone-tag {
            color: #C4B5FD;
            border-color: rgba(167, 139, 250, 0.45);
        }
        .gp-accent-cyan .gp-phone-tag {
            color: #67E8F9;
            border-color: rgba(34, 211, 238, 0.45);
        }

        @keyframes gpPhoneFloatA {
            0% {
                transform: translate3d(-8vw, 18vh, -140px)
                    rotateX(22deg) rotateY(-38deg) rotateZ(-10deg) scale(0.82);
                opacity: 0;
            }
            12% { opacity: 0.34; }
            50% {
                transform: translate3d(12vw, -8vh, 40px)
                    rotateX(-16deg) rotateY(145deg) rotateZ(8deg) scale(1.0);
                opacity: 0.38;
            }
            88% { opacity: 0.30; }
            100% {
                transform: translate3d(30vw, -28vh, -120px)
                    rotateX(18deg) rotateY(320deg) rotateZ(-6deg) scale(0.80);
                opacity: 0;
            }
        }
        @keyframes gpPhoneFloatB {
            0% {
                transform: translate3d(14vw, 22vh, -120px)
                    rotateX(-20deg) rotateY(35deg) rotateZ(12deg) scale(0.80);
                opacity: 0;
            }
            12% { opacity: 0.32; }
            50% {
                transform: translate3d(-10vw, -6vh, 55px)
                    rotateX(18deg) rotateY(-140deg) rotateZ(-10deg) scale(1.02);
                opacity: 0.36;
            }
            88% { opacity: 0.28; }
            100% {
                transform: translate3d(-26vw, -26vh, -130px)
                    rotateX(-14deg) rotateY(-325deg) rotateZ(8deg) scale(0.82);
                opacity: 0;
            }
        }

        /* 3D Hero Showcase Device */
        .gp-hero-3d-wrap {
            display: flex;
            align-items: center;
            justify-content: center;
            perspective: 900px;
            height: 100%;
            min-height: 158px;
        }
        .gp-hero-phone {
            position: relative;
            width: 112px;
            height: 168px;
            border-radius: 20px;
            background: linear-gradient(155deg, rgba(35, 38, 60, 0.92), rgba(14, 15, 24, 0.98));
            border: 2px solid rgba(182, 255, 59, 0.65);
            box-shadow:
                0 20px 44px rgba(0, 0, 0, 0.55),
                0 0 28px rgba(139, 92, 246, 0.28),
                inset 0 0 20px rgba(182, 255, 59, 0.14);
            transform-style: preserve-3d;
            animation: gpHeroSpin 9s ease-in-out infinite;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
            padding: 12px 10px;
        }
        @keyframes gpHeroSpin {
            0%, 100% { transform: rotateY(-22deg) rotateX(10deg) translateY(0px); }
            50% { transform: rotateY(22deg) rotateX(-8deg) translateY(-7px); }
        }
        .gp-hero-phone-scan {
            position: absolute;
            left: 8px;
            right: 8px;
            height: 2px;
            background: linear-gradient(90deg, transparent, #B6FF3B, #22D3EE, transparent);
            box-shadow: 0 0 10px #B6FF3B;
            animation: gpScanLine 2.8s ease-in-out infinite;
        }
        @keyframes gpScanLine {
            0%, 100% { top: 18px; opacity: 0.7; }
            50% { top: 142px; opacity: 1; }
        }

        @media (prefers-reduced-motion: reduce) {
            .gp-bg-phone, .gp-bg-grid, .gp-hero-phone, .gp-hero-phone-scan, .gp-pulse {
                animation: none !important;
            }
        }

        .gp-hero {
            background:
                radial-gradient(600px 220px at 88% 20%, rgba(182, 255, 59, 0.13), transparent 65%),
                radial-gradient(500px 220px at 10% 80%, rgba(139, 92, 246, 0.22), transparent 65%),
                linear-gradient(135deg, rgba(20, 22, 34, 0.86), rgba(12, 13, 21, 0.90));
            border: 1px solid rgba(139, 92, 246, 0.38);
            box-shadow: 0 18px 45px rgba(0, 0, 0, 0.45), inset 0 1px 0 rgba(255, 255, 255, 0.05);
            border-radius: 18px;
            padding: 1.3rem 1.55rem;
            margin-bottom: 1.1rem;
            backdrop-filter: blur(14px);
        }
        .gp-eyebrow {
            display: inline-flex;
            align-items: center;
            gap: 0.45rem;
            color: #B6FF3B;
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.74rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.12em;
            margin-bottom: 0.4rem;
        }
        .gp-pulse {
            width: 8px;
            height: 8px;
            border-radius: 50%;
            background: #B6FF3B;
            box-shadow: 0 0 10px #B6FF3B;
            display: inline-block;
            animation: gpPulse 2s infinite;
        }
        @keyframes gpPulse {
            0%, 100% { opacity: 1; transform: scale(1); }
            50% { opacity: 0.45; transform: scale(0.85); }
        }
        .gp-pill-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.6rem;
            margin-top: 0.9rem;
        }
        .gp-tele-pill {
            background: rgba(17, 18, 26, 0.82);
            border: 1px solid #2A2D42;
            border-radius: 10px;
            padding: 0.35rem 0.75rem;
            font-size: 0.78rem;
            color: #CBD5E1;
            font-family: 'JetBrains Mono', monospace;
        }
        .gp-tele-pill strong {
            color: #B6FF3B;
        }
        .gp-card {
            background: linear-gradient(160deg, rgba(23, 25, 38, 0.80), rgba(14, 15, 22, 0.88));
            border: 1px solid #26283B;
            border-radius: 16px;
            padding: 1.15rem 1.3rem;
            margin-bottom: 0.85rem;
            backdrop-filter: blur(12px);
            box-shadow: 0 10px 30px rgba(0, 0, 0, 0.32);
            transition: transform 0.2s ease, border-color 0.2s ease;
        }
        .gp-card:hover {
            transform: translateY(-2px);
            border-color: rgba(139, 92, 246, 0.55);
        }
        .gp-card-lime {
            background: linear-gradient(160deg, rgba(24, 32, 20, 0.72), rgba(14, 15, 22, 0.88));
            border: 1px solid rgba(182, 255, 59, 0.45);
            border-radius: 16px;
            padding: 1.15rem 1.3rem;
            margin-bottom: 0.85rem;
            backdrop-filter: blur(12px);
            box-shadow: 0 10px 32px rgba(182, 255, 59, 0.08);
            transition: transform 0.2s ease, border-color 0.2s ease;
        }
        .gp-card-lime:hover {
            transform: translateY(-2px);
            border-color: #B6FF3B;
        }
        .gp-card-violet {
            background: linear-gradient(160deg, rgba(31, 23, 52, 0.76), rgba(14, 15, 22, 0.88));
            border: 1px solid rgba(167, 139, 250, 0.45);
            border-radius: 16px;
            padding: 1.15rem 1.3rem;
            margin-bottom: 0.85rem;
            backdrop-filter: blur(12px);
            box-shadow: 0 10px 32px rgba(139, 92, 246, 0.12);
            transition: transform 0.2s ease, border-color 0.2s ease;
        }
        .gp-card-violet:hover {
            transform: translateY(-2px);
            border-color: #A78BFA;
        }
        .gp-label {
            color: #9CA3AF;
            font-size: 0.74rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.09em;
            margin-bottom: 0.28rem;
        }
        .gp-value {
            font-family: 'JetBrains Mono', monospace;
            font-size: 1.78rem;
            font-weight: 700;
            color: #F8FAFC;
            line-height: 1.15;
        }
        .gp-value-lime { color: #B6FF3B; }
        .gp-value-violet { color: #C4B5FD; }
        .gp-badge {
            display: inline-block;
            padding: 0.24rem 0.75rem;
            border-radius: 999px;
            font-size: 0.77rem;
            font-weight: 600;
            letter-spacing: 0.05em;
            font-family: 'JetBrains Mono', monospace;
        }
        .gp-badge-agree {
            background: rgba(182, 255, 59, 0.14);
            color: #B6FF3B;
            border: 1px solid rgba(182, 255, 59, 0.48);
        }
        .gp-badge-warn {
            background: rgba(251, 191, 36, 0.14);
            color: #FBBF24;
            border: 1px solid rgba(251, 191, 36, 0.45);
        }
        .gp-badge-danger {
            background: rgba(251, 113, 133, 0.16);
            color: #FB7185;
            border: 1px solid rgba(251, 113, 133, 0.5);
        }
        .gp-badge-info {
            background: rgba(139, 92, 246, 0.18);
            color: #C4B5FD;
            border: 1px solid rgba(139, 92, 246, 0.5);
        }
        .gp-formula {
            background: linear-gradient(90deg, rgba(17, 18, 28, 0.94), rgba(24, 22, 42, 0.88));
            border: 1px solid #2A2D42;
            border-left: 4px solid #B6FF3B;
            border-radius: 10px;
            padding: 0.85rem 1.05rem;
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.9rem;
            color: #E2E8F0;
            overflow-x: auto;
        }
        .gp-formula-violet { border-left-color: #A78BFA; }
        div[data-testid="stTabs"] button[role="tab"] {
            font-family: 'Space Grotesk', sans-serif;
            font-weight: 600;
            font-size: 0.95rem;
            padding: 0.6rem 1.1rem;
            border-radius: 10px 10px 0 0;
        }
        div[data-testid="stTabs"] button[aria-selected="true"] {
            color: #B6FF3B !important;
            border-bottom-color: #B6FF3B !important;
        }
        div.stButton > button[kind="primary"],
        div[data-testid="stFormSubmitButton"] > button[kind="primary"],
        div[data-testid="stFormSubmitButton"] > button[kind="primaryFormSubmit"],
        button[data-testid="stBaseButton-primaryFormSubmit"] {
            background: linear-gradient(135deg, #B6FF3B 0%, #8CE619 100%) !important;
            color: #000000 !important;
            border: none !important;
            font-weight: 700 !important;
            border-radius: 10px !important;
            box-shadow: 0 6px 22px rgba(182, 255, 59, 0.28) !important;
            transition: transform 0.15s ease, box-shadow 0.15s ease !important;
        }
        div[data-testid="stFormSubmitButton"] > button[kind="primary"] *,
        div[data-testid="stFormSubmitButton"] > button[kind="primaryFormSubmit"] *,
        button[data-testid="stBaseButton-primaryFormSubmit"] * {
            color: #000000 !important;
        }
        div.stButton > button[kind="primary"]:hover,
        div[data-testid="stFormSubmitButton"] > button[kind="primary"]:hover,
        div[data-testid="stFormSubmitButton"] > button[kind="primaryFormSubmit"]:hover,
        button[data-testid="stBaseButton-primaryFormSubmit"]:hover {
            transform: translateY(-1px);
            box-shadow: 0 10px 28px rgba(182, 255, 59, 0.42) !important;
        }
        div.stButton > button[kind="secondary"] {
            background: rgba(23, 25, 38, 0.85) !important;
            color: #E2E8F0 !important;
            border: 1px solid #2D3048 !important;
            border-radius: 10px !important;
            backdrop-filter: blur(8px);
            transition: border-color 0.15s ease, background 0.15s ease !important;
        }
        div.stButton > button[kind="secondary"]:hover {
            border-color: #A78BFA !important;
            background: rgba(139, 92, 246, 0.18) !important;
        }
        div[data-testid="stForm"] {
            background: rgba(17, 18, 26, 0.72);
            backdrop-filter: blur(12px);
            border: 1px solid #26283B;
            border-radius: 16px;
            padding: 1.15rem 1.25rem;
        }
        /* Selected multiselect chips (green #B6FF3B background -> crisp black text & icon) */
        span[data-baseweb="tag"] {
            background-color: #B6FF3B !important;
            color: #000000 !important;
            border: 1px solid #8CE619 !important;
            font-weight: 600 !important;
        }
        span[data-baseweb="tag"] *,
        span[data-baseweb="tag"] span {
            color: #000000 !important;
        }
        span[data-baseweb="tag"] svg,
        span[data-baseweb="tag"] svg path {
            fill: #000000 !important;
            color: #000000 !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(_build_3d_phones_stage_html(), unsafe_allow_html=True)
