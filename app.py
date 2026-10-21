import streamlit as st
import pandas as pd
import os
import torch
import gc
import re
import altair as alt

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_google_genai import GoogleGenerativeAI
from langchain_classic.chains import RetrievalQA
from langchain_core.prompts import PromptTemplate
import google.generativeai as genai
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import RobustScaler
from storyline import reconstruct_storyline, report_context


def is_git_lfs_pointer(path):
    try:
        with open(path, "rb") as f:
            first_line = f.readline().strip()
        return first_line == b"version https://git-lfs.github.com/spec/v1"
    except OSError:
        return False


DATA_FILE = "UNSW_NB15_attack_binary_bits.csv"
PERSIST_DIRECTORY = "./chroma_db"
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DIRECT_ANALYSIS_PROTOCOLS = ["tcp", "udp", "icmp", "arp", "ospf", "sctp"]
STREAM_NUMERIC_FEATURES = [
    "dur", "spkts", "dpkts", "sbytes", "dbytes", "rate", "sttl", "dttl",
    "sload", "dload", "sloss", "dloss", "sinpkt", "dinpkt", "sjit", "djit",
    "swin", "dwin", "tcprtt", "synack", "ackdat", "smean", "dmean",
    "ct_srv_src", "ct_state_ttl", "ct_dst_ltm", "ct_src_dport_ltm",
    "ct_dst_sport_ltm", "ct_dst_src_ltm", "ct_src_ltm", "ct_srv_dst"
]
ATTACK_CATEGORY_ALIASES = {
    "normal": "Normal",
    "dos": "DoS",
    "dos": "DoS",
    "exploits": "Exploits",
    "exploit": "Exploits",
    "generic": "Generic",
    "fuzzers": "Fuzzers",
    "fuzzer": "Fuzzers",
    "reconnaissance": "Reconnaissance",
    "analysis": "Analysis",
    "backdoor": "Backdoor",
    "backdoors": "Backdoor",
    "shellcode": "Shellcode",
    "worms": "Worms",
    "worm": "Worms",
}
DIMENSION_KEYWORDS = {
    "protocol": "proto",
    "protocols": "proto",
    "service": "service",
    "services": "service",
    "state": "state",
    "states": "state",
    "attack category": "attack_cat",
    "attack categories": "attack_cat",
    "attack": "attack_cat",
    "attacks": "attack_cat",
}
DIMENSION_LABELS = {
    "proto": "Protocol",
    "service": "Service",
    "state": "State",
    "attack_cat": "Attack Category",
}


def inject_premium_css():
    st.markdown(
        """
        <style>
        .stApp {
            background:
                radial-gradient(circle at top left, rgba(89, 161, 255, 0.22), transparent 28%),
                radial-gradient(circle at top right, rgba(0, 201, 167, 0.16), transparent 24%),
                linear-gradient(180deg, #f5f8ff 0%, #edf4ff 42%, #e8f1fb 100%);
            color: #12233f;
        }
        .block-container {
            padding-top: 1.4rem;
            padding-bottom: 2rem;
            max-width: 1400px;
        }
        .hero-card, .glass-card, .metric-card, .sidebar-card {
            border: 1px solid rgba(62, 112, 180, 0.14);
            background: linear-gradient(180deg, rgba(255,255,255,0.92), rgba(246,250,255,0.94));
            border-radius: 22px;
            box-shadow: 0 20px 55px rgba(26, 73, 138, 0.10);
            backdrop-filter: blur(10px);
        }
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #f3f7ff 0%, #edf6ff 100%);
            border-right: 1px solid rgba(61, 111, 181, 0.12);
        }
        [data-testid="stSidebar"] > div:first-child {
            background:
                radial-gradient(circle at top left, rgba(26,115,232,0.10), transparent 24%),
                linear-gradient(180deg, #f4f8ff 0%, #edf6ff 100%);
        }
        [data-testid="stSidebar"] * {
            color: #173057 !important;
        }
        .hero-card {
            padding: 1.45rem 1.55rem;
            margin-bottom: 1.1rem;
        }
        .hero-title {
            font-size: 2rem;
            font-weight: 700;
            color: #0f2240;
            margin-bottom: 0.35rem;
            letter-spacing: -0.02em;
        }
        .hero-subtitle {
            color: #536684;
            font-size: 1rem;
            line-height: 1.6;
        }
        .app-header {
            padding: 1.35rem 1.55rem;
            border-radius: 30px;
            background:
                radial-gradient(circle at top right, rgba(0, 167, 142, 0.10), transparent 24%),
                radial-gradient(circle at bottom left, rgba(26, 115, 232, 0.10), transparent 28%),
                linear-gradient(135deg, rgba(255,255,255,0.96), rgba(241,247,255,0.98));
            border: 1px solid rgba(55, 113, 191, 0.14);
            box-shadow: 0 28px 65px rgba(21, 66, 132, 0.12);
            margin-bottom: 1rem;
            position: relative;
            overflow: hidden;
        }
        .app-header::after {
            content: "";
            position: absolute;
            top: -40px;
            right: -20px;
            width: 220px;
            height: 220px;
            background: radial-gradient(circle, rgba(81, 163, 255, 0.18), transparent 62%);
            pointer-events: none;
        }
        .app-header-title {
            font-size: 2.7rem;
            font-weight: 800;
            letter-spacing: -0.04em;
            margin: 0;
            line-height: 1.1;
            color: #102342;
        }
        .header-kicker {
            display: inline-flex;
            align-items: center;
            gap: 0.45rem;
            padding: 0.42rem 0.78rem;
            border-radius: 999px;
            background: linear-gradient(135deg, rgba(26,115,232,0.10), rgba(0,167,142,0.10));
            border: 1px solid rgba(26,115,232,0.14);
            color: #24548f;
            font-size: 0.82rem;
            font-weight: 700;
            letter-spacing: 0.03em;
            margin-bottom: 0.8rem;
        }
        .title-gradient {
            background: linear-gradient(135deg, #1a73e8, #00a78e);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            background-clip: text;
        }
        .app-header-subtitle {
            color: #5f708d;
            font-size: 1rem;
            margin-top: 0.55rem;
        }
        .metric-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
            gap: 0.85rem;
            margin: 0.75rem 0 1rem 0;
        }
        .metric-card {
            padding: 1rem 1rem 0.95rem 1rem;
            position: relative;
            overflow: hidden;
        }
        .metric-card::after {
            content: "";
            position: absolute;
            inset: auto -20px -30px auto;
            width: 110px;
            height: 110px;
            border-radius: 50%;
            opacity: 0.18;
        }
        .metric-blue {
            background: linear-gradient(180deg, rgba(241,247,255,1), rgba(231,241,255,0.96));
        }
        .metric-blue::after {
            background: radial-gradient(circle, rgba(26,115,232,0.55), transparent 68%);
        }
        .metric-green {
            background: linear-gradient(180deg, rgba(239,252,248,1), rgba(229,247,241,0.96));
        }
        .metric-green::after {
            background: radial-gradient(circle, rgba(0,167,142,0.50), transparent 68%);
        }
        .metric-gold {
            background: linear-gradient(180deg, rgba(255,250,239,1), rgba(255,244,220,0.96));
        }
        .metric-gold::after {
            background: radial-gradient(circle, rgba(245,158,11,0.55), transparent 68%);
        }
        .metric-purple {
            background: linear-gradient(180deg, rgba(246,241,255,1), rgba(239,231,255,0.96));
        }
        .metric-purple::after {
            background: radial-gradient(circle, rgba(124,58,237,0.50), transparent 68%);
        }
        .metric-label {
            color: #7390b2;
            font-size: 0.82rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            margin-bottom: 0.45rem;
        }
        .metric-value {
            color: #102342;
            font-size: 1.5rem;
            font-weight: 700;
        }
        .metric-icon {
            font-size: 1.15rem;
            margin-bottom: 0.35rem;
            opacity: 0.9;
        }
        .metric-caption {
            color: #60748f;
            font-size: 0.82rem;
            margin-top: 0.35rem;
        }
        .section-chip {
            display: inline-block;
            padding: 0.35rem 0.7rem;
            border-radius: 999px;
            background: rgba(42, 132, 255, 0.10);
            color: #1f73db;
            border: 1px solid rgba(42, 132, 255, 0.18);
            font-size: 0.8rem;
            margin-bottom: 0.75rem;
        }
        .section-accent {
            border-top: 4px solid transparent;
            background-clip: padding-box;
            position: relative;
            overflow: hidden;
        }
        .section-accent::before {
            content: "";
            position: absolute;
            inset: 0 0 auto 0;
            height: 5px;
            background: linear-gradient(90deg, #1a73e8, #00a78e, #f59e0b);
        }
        .insight-box {
            border-left: 4px solid #5bc0ff;
            padding: 0.85rem 1rem;
            background: rgba(67, 154, 255, 0.08);
            border-radius: 12px;
            margin: 0.75rem 0;
            color: #24446f;
        }
        div[data-baseweb="tab-list"] {
            gap: 0.9rem;
            background: linear-gradient(180deg, rgba(255,255,255,0.88), rgba(244,248,255,0.96));
            border: 1px solid rgba(60, 111, 182, 0.14);
            padding: 0.75rem;
            border-radius: 24px;
            box-shadow: 0 18px 40px rgba(33, 74, 138, 0.08);
        }
        button[data-baseweb="tab"] {
            min-height: 84px;
            padding: 1rem 1.35rem !important;
            border-radius: 20px !important;
            color: #5a6d89 !important;
            background: linear-gradient(180deg, rgba(255,255,255,0.32), rgba(243,247,255,0.55)) !important;
            font-weight: 700;
            font-size: 1.08rem !important;
            border: 1px solid rgba(57, 113, 191, 0.10) !important;
            box-shadow: inset 0 1px 0 rgba(255,255,255,0.55);
            transition: all 0.2s ease;
            position: relative;
            display: flex !important;
            flex-direction: column;
            align-items: flex-start;
            justify-content: center;
            gap: 0.18rem;
        }
        button[data-baseweb="tab"][aria-selected="true"] {
            background:
                linear-gradient(135deg, rgba(73,156,255,0.18), rgba(0,214,143,0.10)),
                linear-gradient(180deg, rgba(255,255,255,0.92), rgba(240,248,255,0.98)) !important;
            color: #0f2240 !important;
            border: 1px solid rgba(51, 126, 224, 0.24) !important;
            box-shadow: 0 14px 30px rgba(53, 119, 205, 0.12);
        }
        button[data-baseweb="tab"]:hover {
            transform: translateY(-1px);
            box-shadow: 0 12px 22px rgba(37, 79, 143, 0.10);
        }
        button[data-baseweb="tab"]::before {
            font-size: 1.15rem;
            font-weight: 700;
            color: #16355c;
            line-height: 1.1;
        }
        button[data-baseweb="tab"]::after {
            font-size: 0.78rem;
            color: #7186a4;
            line-height: 1.2;
            white-space: nowrap;
        }
        button[data-baseweb="tab"]:nth-of-type(1)::before {
            content: "🧠 Analyst Q&A";
        }
        button[data-baseweb="tab"]:nth-of-type(1)::after {
            content: "Ask, compare, explain";
        }
        button[data-baseweb="tab"]:nth-of-type(2)::before {
            content: "📡 Real-Time Monitor";
        }
        button[data-baseweb="tab"]:nth-of-type(2)::after {
            content: "Replay, detect, triage";
        }
        button[data-baseweb="tab"]:nth-of-type(3)::before {
            content: "🔗 Attack Storyline";
        }
        button[data-baseweb="tab"]:nth-of-type(3)::after {
            content: "Link evidence, investigate";
        }
        button[data-baseweb="tab"] > div {
            font-size: 0 !important;
            line-height: 0 !important;
        }
        div.stButton > button {
            border-radius: 12px;
            border: 1px solid rgba(55, 113, 191, 0.12);
            background: linear-gradient(135deg, #1170ff, #14b8a6);
            color: white;
            font-weight: 600;
        }
        div.stDownloadButton > button {
            border-radius: 12px;
        }
        div[data-testid="stMetric"] {
            border: 1px solid rgba(56, 113, 191, 0.12);
            background: linear-gradient(180deg, rgba(255,255,255,0.92), rgba(245,249,255,0.95));
            border-radius: 18px;
            padding: 0.75rem 0.95rem;
        }
        div[data-testid="stMetricLabel"] p,
        div[data-testid="stMetricValue"] div,
        div[data-testid="stMetricDelta"] div {
            color: #16355c !important;
        }
        div[data-testid="stMetricValue"] {
            color: #102342 !important;
        }
        .sidebar-card {
            padding: 1rem;
            margin-bottom: 0.9rem;
        }
        .sidebar-card-blue {
            background: linear-gradient(180deg, rgba(236,244,255,0.98), rgba(225,238,255,0.98));
            border-left: 5px solid #1a73e8;
        }
        .sidebar-card-green {
            background: linear-gradient(180deg, rgba(235,252,248,0.98), rgba(225,248,241,0.98));
            border-left: 5px solid #00a78e;
        }
        .sidebar-card-gold {
            background: linear-gradient(180deg, rgba(255,249,236,0.98), rgba(255,244,220,0.98));
            border-left: 5px solid #f59e0b;
        }
        .stream-panel {
            padding: 1rem 1.1rem;
            border-radius: 20px;
            border: 1px solid rgba(62,112,180,0.12);
            background: linear-gradient(180deg, rgba(255,255,255,0.9), rgba(242,247,255,0.95));
            margin-bottom: 1rem;
        }
        .stream-panel h3 {
            margin-top: 0;
            color: #102342 !important;
        }
        .history-shell {
            margin-top: 1rem;
            padding: 0.9rem;
            border-radius: 22px;
            background: linear-gradient(180deg, rgba(255,255,255,0.80), rgba(235,244,255,0.92));
            border: 1px solid rgba(55,113,191,0.12);
            box-shadow: 0 16px 32px rgba(20, 62, 120, 0.08);
        }
        .history-title {
            font-size: 0.95rem;
            font-weight: 800;
            color: #183764;
            margin-bottom: 0.4rem;
        }
        .history-subtitle {
            color: #6f83a0;
            font-size: 0.8rem;
            margin-bottom: 0.75rem;
        }
        h1, h2, h3, h4, h5, h6, p, label, span {
            color: #173057;
        }
        .stMarkdown, .stText, .stCaption, .stSelectbox label, .stSlider label {
            color: #173057 !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_hero(title, subtitle, chip_text=None):
    chip = f'<div class="section-chip">{chip_text}</div>' if chip_text else ""
    st.markdown(
        f"""
        <div class="hero-card section-accent">
            {chip}
            <div class="hero-title">{title}</div>
            <div class="hero-subtitle">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_metric_card_grid(items):
    cols = st.columns(len(items))
    variants = ["metric-blue", "metric-green", "metric-gold", "metric-purple"]
    icons = ["◈", "⬢", "✦", "⬣"]
    for idx, (col, (label, value, caption)) in enumerate(zip(cols, items)):
        with col:
            st.markdown(
                f"""
                <div class="metric-card {variants[idx % len(variants)]}">
                    <div class="metric-icon">{icons[idx % len(icons)]}</div>
                    <div class="metric-label">{label}</div>
                    <div class="metric-value">{value}</div>
                    <div class="metric-caption">{caption}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_sidebar_overview(df):
    attack_rate = (df["label"].mean() * 100) if "label" in df.columns else 0.0
    top_protocol = df["proto"].mode().iat[0] if not df["proto"].mode().empty else "N/A"
    top_attack = df["attack_cat"].mode().iat[0] if not df["attack_cat"].mode().empty else "N/A"
    st.sidebar.markdown(
        f"""
        <div class="sidebar-card sidebar-card-blue">
            <div class="metric-label">Dataset</div>
            <div class="metric-value">{len(df):,}</div>
            <div class="metric-caption">network flows loaded</div>
        </div>
        <div class="sidebar-card sidebar-card-green">
            <div class="metric-label">Attack Rate</div>
            <div class="metric-value">{attack_rate:.2f}%</div>
            <div class="metric-caption">top protocol: {str(top_protocol).upper()}</div>
        </div>
        <div class="sidebar-card sidebar-card-gold">
            <div class="metric-label">Dominant Attack</div>
            <div class="metric-value" style="font-size:1.1rem">{top_attack}</div>
            <div class="metric-caption">primary attack category in dataset</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar_history_shell():
    st.sidebar.markdown(
        """
        <div class="history-shell">
            <div class="history-title">Analyst Memory</div>
            <div class="history-subtitle">Recent questions and outputs stay here while you explore the dataset.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_app_header():
    st.markdown(
        """
        <div class="app-header">
            <div class="header-kicker">Shielded AI Workspace</div>
            <h1 class="app-header-title">Traffic Analysis <span class="title-gradient">using LLMs</span></h1>
            <div class="app-header-subtitle">
                Explore network behavior, surface anomalous traffic, compare protocols and attack patterns, and generate analyst-ready intelligence from the UNSW-NB15 dataset in one polished security workspace.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def build_ranked_chart(df, category_col, value_col, title, color="#4f8cff", top_n=8):
    chart_df = df[[category_col, value_col]].copy().head(top_n)
    return (
        alt.Chart(chart_df)
        .mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6, color=color)
        .encode(
            x=alt.X(f"{category_col}:N", sort="-y", title=""),
            y=alt.Y(f"{value_col}:Q", title=""),
            tooltip=[category_col, value_col],
        )
        .properties(height=260, title=title)
        .configure_view(strokeOpacity=0)
        .configure_axis(
            labelColor="#173057",
            titleColor="#173057",
            gridColor="rgba(23,48,87,0.10)",
        )
        .configure_title(color="#102342", fontSize=16)
    )


def build_distribution_chart(series, label, color="#22c55e", top_n=8):
    chart_df = series.head(top_n).rename_axis(label).reset_index(name="Flows")
    return build_ranked_chart(chart_df, label, "Flows", f"Top {label}s", color=color, top_n=top_n)


def build_incident_severity_chart(series):
    chart_df = series.rename_axis("Severity").reset_index(name="Incidents")
    palette = alt.Scale(
        domain=["Critical", "High", "Medium", "Low"],
        range=["#ef4444", "#f97316", "#f59e0b", "#14b8a6"],
    )
    return (
        alt.Chart(chart_df)
        .mark_arc(innerRadius=48, outerRadius=84)
        .encode(
            theta=alt.Theta("Incidents:Q"),
            color=alt.Color("Severity:N", scale=palette),
            tooltip=["Severity", "Incidents"],
        )
        .properties(height=260)
        .configure_view(strokeOpacity=0)
    )

# --- Streamlit Page Configuration ---
st.set_page_config(
    page_title="Network Traffic Analyst",
    page_icon="🛡️",
    layout="wide"
)
inject_premium_css()

render_app_header()

if is_git_lfs_pointer("UNSW_NB15_attack_binary_bits.csv") or is_git_lfs_pointer("NUSW-NB15_features1.csv"):
    st.error("The dataset files in this repo are Git LFS pointer files, not the real CSV data.")
    st.info("Run `git lfs pull` in the project folder to download the actual dataset, then rebuild the Chroma DB with `python build_chroma_db.py`.")
    st.stop()

# --- Initialize Session State for Chat History ---
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []
if 'stream_start_idx' not in st.session_state:
    st.session_state.stream_start_idx = 0

# --- API Key Configuration ---
google_api_key = None
gemini_model_name = "gemini-2.5-flash"
try:
    google_api_key = st.secrets.get("GOOGLE_API_KEY")
    gemini_model_name = st.secrets.get("GEMINI_MODEL", gemini_model_name)
except Exception:
    # A missing secrets.toml should not prevent local use with an environment
    # variable or the password input below.
    google_api_key = os.getenv("GOOGLE_API_KEY")
    gemini_model_name = os.getenv("GEMINI_MODEL", gemini_model_name)
if not google_api_key:
    google_api_key = os.getenv("GOOGLE_API_KEY")
    gemini_model_name = os.getenv("GEMINI_MODEL", gemini_model_name)

if not google_api_key:
    st.warning("Google API Key not found. Please set GOOGLE_API_KEY as an environment variable, in .streamlit/secrets.toml, or enter it below.")
    user_input_key = st.text_input("Enter your Google API Key:", type="password")
    if user_input_key:
        os.environ["GOOGLE_API_KEY"] = user_input_key
        google_api_key = user_input_key
        genai.configure(api_key=user_input_key)
else:
    genai.configure(api_key=google_api_key)

# --- Define feature descriptions ---
feature_descriptions_map = {
    'srcip': 'Source IP address', 'sport': 'Source port number', 'dstip': 'Destination IP address',
    'dsport': 'Destination port number', 'proto': 'Transaction protocol',
    'state': 'Indicates to the state and its dependent protocol, e.g. ACC, CLO, CON, ECO, ECR, FIN, INT, MAS, PAR, REQ, RST, TST, TXD, URH, URN, and (-) (if not used state)',
    'dur': 'Record total duration', 'sbytes': 'Source to destination transaction bytes',
    'dbytes': 'Destination to source transaction bytes', 'sttl': 'Source to destination time to live value',
    'dttl': 'Destination to source time to live value', 'sloss': 'Source packets retransmitted or dropped',
    'dloss': 'Destination packets retransmitted or dropped', 'service': 'http, ftp, smtp, ssh, dns, ftp-data ,irc and (-) if not much used service',
    'Sload': 'Source bits per second', 'Dload': 'Destination bits per second',
    'Spkts': 'Source to destination packet count', 'Dpkts': 'Destination to source packet count',
    'swin': 'Source TCP window advertisement value', 'dwin': 'Destination TCP window advertisement value',
    'stcpb': 'Source TCP base sequence number', 'dtcpb': 'Destination TCP base sequence number',
    'smeansz': 'Mean of the flow packet size transmitted by the src',
    'dmeansz': 'Mean of the flow packet size transmitted by the dst',
    'trans_depth': 'Represents the pipelined depth into the connection of http request/response transaction',
    'res_bdy_len': 'Actual uncompressed content size of the data transferred from the server’s http service.',
    'Sjit': 'Source jitter (mSec)', 'Djit': 'Destination jitter (mSec)', 'Stime': 'record start time',
    'Ltime': 'record last time', 'Sintpkt': 'Source interpacket arrival time (mSec)',
    'Dintpkt': 'Destination interpacket arrival time (mSec)',
    'tcprtt': 'TCP connection setup round-trip time, the sum of ’synack’ and ’ackdat’.',
    'synack': 'TCP connection setup time, the time between the SYN and the SYN_ACK packets.',
    'ackdat': 'TCP connection setup time, the time between the SYN_ACK and the ACK packets.',
    'is_sm_ips_ports': 'If source (1) and destination (3)IP addresses equal and port numbers (2)(4) equal then, this variable takes value 1 else 0',
    'ct_state_ttl': 'No. for each state (6) according to specific range of values for source/destination time to live (10) (11).',
    'ct_flw_http_mthd': 'No. of flows that has methods such as Get and Post in http service.',
    'is_ftp_login': 'If the ftp session is accessed by user and password then 1 else 0.',
    'ct_ftp_cmd': 'No of flows that has a command in ftp session.',
    'ct_srv_src': 'No. of connections that contain the same service (14) and source address (1) in 100 connections according to the last time (26).',
    'ct_srv_dst': 'No. of connections that contain the same service (14) and destination address (3) in 100 connections according to the last time (26).',
    'ct_dst_ltm': 'No. of connections of the same destination address (3) in 100 connections according to the last time (26).',
    'ct_src_ltm': 'No. of connections of the same source address (1) in 100 connections according to the last time (26).',
    'ct_src_dport_ltm': 'No of connections of the same source address (1) and the destination port (4) in 100 connections according to the last time (26).',
    'ct_dst_sport_ltm': 'No of connections of the same destination address (3) and the source port (2) in 100 connections according to the last time (26).',
    'ct_dst_src_ltm': 'No of connections of the same source (1) and the destination (3) address in in 100 connections according to the last time (26).',
    'attack_cat': 'The name of each attack category. In this data set , nine categories e.g. Fuzzers, Analysis, Backdoors, DoS Exploits, Generic, Reconnaissance, Shellcode and Worms',
    'label': '0 for normal and 1 for attack records',
    'b3': 'Binary representation bit 3 of attack category (for Fuzzers, Analysis, Backdoors, DoS Exploits, Generic, Reconnaissance, Shellcode and Worms)',
    'b2': 'Binary representation bit 2 of attack category',
    'b1': 'Binary representation bit 1 of attack category',
    'b0': 'Binary representation bit 0 of attack category'
}


@st.cache_data
def load_dataset():
    try:
        return pd.read_csv(DATA_FILE)
    except (OSError, UnicodeDecodeError, pd.errors.ParserError) as exc:
        # Returning an empty frame lets the UI give a clear dataset-specific
        # message instead of exposing a traceback.
        return pd.DataFrame(attrs={"load_error": str(exc)})


@st.cache_resource
def fit_stream_detector():
    df = load_dataset()
    numeric_cols = [col for col in STREAM_NUMERIC_FEATURES if col in df.columns]
    training_frame = df[numeric_cols].copy()
    training_frame = training_frame.fillna(training_frame.median(numeric_only=True))

    scaler = RobustScaler()
    scaled_values = scaler.fit_transform(training_frame)

    detector = IsolationForest(
        n_estimators=200,
        contamination=0.03,
        random_state=42,
        n_jobs=-1,
    )
    detector.fit(scaled_values)

    baseline_scores = -detector.score_samples(scaled_values)
    threshold = float(pd.Series(baseline_scores).quantile(0.97))
    return {
        "scaler": scaler,
        "detector": detector,
        "numeric_cols": numeric_cols,
        "threshold": threshold,
        "score_mean": float(pd.Series(baseline_scores).mean()),
        "score_std": float(pd.Series(baseline_scores).std()),
    }


def format_number(value):
    if pd.isna(value):
        return "N/A"
    if isinstance(value, float):
        return f"{value:,.2f}"
    return f"{value:,}"


def format_percent(value):
    if pd.isna(value):
        return "N/A"
    return f"{value:.2f}%"


def summarize_top_counts(series, top_n=5):
    counts = series.value_counts().head(top_n)
    return ", ".join(f"{idx} ({val:,})" for idx, val in counts.items()) if not counts.empty else "No data"


def dataframe_to_markdown_table(df):
    display_df = df.fillna("N/A").astype(str)
    headers = list(display_df.columns)
    separator = ["---"] * len(headers)
    rows = ["| " + " | ".join(headers) + " |", "| " + " | ".join(separator) + " |"]
    for _, row in display_df.iterrows():
        rows.append("| " + " | ".join(row.tolist()) + " |")
    return "\n".join(rows)


def extract_protocols_from_query(query, df):
    query_lower = query.lower()
    available_protocols = {str(proto).lower() for proto in df["proto"].dropna().unique()}
    mentioned = []
    for proto in DIRECT_ANALYSIS_PROTOCOLS:
        if proto in available_protocols and re.search(rf"\b{re.escape(proto)}\b", query_lower):
            mentioned.append(proto)
    if len(mentioned) >= 2:
        return mentioned[:4]
    protocol_hint_terms = ["protocol", "traffic", "packet", "packets", "flow", "flows"]
    if ("compare" in query_lower or " vs " in query_lower) and any(term in query_lower for term in protocol_hint_terms):
        default_pair = [proto for proto in ["tcp", "udp"] if proto in available_protocols]
        if len(default_pair) == 2:
            return default_pair
    return []


def is_protocol_comparison_query(query, df):
    query_lower = query.lower()
    protocols = extract_protocols_from_query(query, df)
    comparison_terms = ["compare", "difference", "versus", " vs ", "contrast"]
    return len(protocols) >= 2 and any(term in query_lower for term in comparison_terms)


def extract_attack_categories_from_query(query, df):
    query_lower = query.lower()
    available_categories = set(df["attack_cat"].dropna().astype(str).unique())
    mentioned = []
    for alias, canonical in ATTACK_CATEGORY_ALIASES.items():
        if canonical in available_categories and re.search(rf"\b{re.escape(alias)}\b", query_lower):
            if canonical not in mentioned:
                mentioned.append(canonical)
    return mentioned


def is_service_comparison_query(query, df):
    query_lower = query.lower()
    categories = extract_attack_categories_from_query(query, df)
    comparison_terms = ["compare", "difference", "versus", " vs ", "contrast", "most often", "top"]
    service_terms = ["service", "services"]
    return len(categories) >= 2 and any(term in query_lower for term in comparison_terms) and any(term in query_lower for term in service_terms)


def is_dataset_overview_query(query):
    query_lower = query.lower()
    overview_terms = [
        "overview", "summary", "top attacks", "main threats", "attack distribution",
        "what attacks", "most common", "dataset", "traffic patterns"
    ]
    return any(term in query_lower for term in overview_terms)


def infer_dimension_from_query(query):
    query_lower = query.lower()
    for phrase, dimension in sorted(DIMENSION_KEYWORDS.items(), key=lambda item: len(item[0]), reverse=True):
        if phrase in query_lower:
            return dimension
    return None


def extract_filters_from_query(query, df):
    query_lower = query.lower()
    filtered_df = df
    filter_descriptions = []

    categories = extract_attack_categories_from_query(query, df)
    if categories:
        filtered_df = filtered_df[filtered_df["attack_cat"].isin(categories)]
        filter_descriptions.append(f"attack categories: {', '.join(categories)}")

    if "attack traffic" in query_lower or "malicious traffic" in query_lower or "attack-labeled" in query_lower:
        filtered_df = filtered_df[filtered_df["label"] == 1]
        filter_descriptions.append("attack-labeled flows only")
    elif "normal traffic" in query_lower or "benign traffic" in query_lower:
        filtered_df = filtered_df[filtered_df["label"] == 0]
        filter_descriptions.append("normal flows only")

    protocols = extract_protocols_from_query(query, df)
    if len(protocols) == 1:
        filtered_df = filtered_df[filtered_df["proto"].astype(str).str.lower() == protocols[0]]
        filter_descriptions.append(f"protocol: {protocols[0].upper()}")

    return filtered_df, filter_descriptions


def is_live_or_recent_query(query):
    query_lower = query.lower()
    recent_terms = ["latest", "recent", "today", "current", "news", "this week", "now"]
    return any(term in query_lower for term in recent_terms)


def build_scope_warning_response(query):
    return {
        "mode": "direct",
        "result": (
            "### Scope Notice\n"
            "This app analyzes the loaded UNSW-NB15 network dataset. It does not browse live cyber news or current threat feeds.\n\n"
            f"Your question was: `{query}`\n\n"
            "Ask dataset-grounded questions such as protocol comparisons, attack-category summaries, service distributions, "
            "traffic states, attack rates, suspicious patterns, or mitigation advice based on the loaded logs."
        ),
        "sources": [{
            "content": f"Scope guard for dataset-only analysis in {DATA_FILE}.",
            "id": "scope-guard"
        }]
    }


def is_generic_data_question(query):
    query_lower = query.lower()
    data_terms = [
        "highest", "lowest", "top", "most common", "least common", "dominate",
        "attack rate", "distribution", "average", "avg", "mean", "which", "what"
    ]
    dimension = infer_dimension_from_query(query)
    return dimension is not None and any(term in query_lower for term in data_terms)


def build_grouped_summary(df, dimension):
    grouped = (
        df.groupby(dimension)
        .agg(
            Flows=("label", "size"),
            Attack_Rate=("label", "mean"),
            Avg_Source_Bytes=("sbytes", "mean"),
            Avg_Dest_Bytes=("dbytes", "mean"),
            Avg_Packet_Rate=("rate", "mean"),
            Top_Attack_Category=("attack_cat", lambda s: s.value_counts().idxmax() if not s.empty else "N/A"),
            Top_Service=("service", lambda s: s.value_counts().idxmax() if not s.empty else "N/A"),
            Top_State=("state", lambda s: s.value_counts().idxmax() if not s.empty else "N/A"),
        )
        .reset_index()
    )
    grouped["Attack_Rate"] = grouped["Attack_Rate"] * 100
    grouped = grouped.rename(columns={
        dimension: DIMENSION_LABELS[dimension],
        "Attack_Rate": "Attack Rate",
        "Avg_Source_Bytes": "Avg Source Bytes",
        "Avg_Dest_Bytes": "Avg Dest Bytes",
        "Avg_Packet_Rate": "Avg Packet Rate",
        "Top_Attack_Category": "Top Attack Category",
        "Top_Service": "Top Service",
        "Top_State": "Top State",
    })
    return grouped.sort_values("Flows", ascending=False)


def build_generic_data_response(df, query):
    dimension = infer_dimension_from_query(query)
    if dimension is None:
        return None

    filtered_df, filter_descriptions = extract_filters_from_query(query, df)
    if filtered_df.empty:
        return {
            "mode": "direct",
            "result": "No matching rows were found for that question after applying the requested filters.",
            "sources": []
        }

    grouped = build_grouped_summary(filtered_df, dimension)
    if grouped.empty:
        return {
            "mode": "direct",
            "result": "I could not compute a grouped summary for that question.",
            "sources": []
        }

    query_lower = query.lower()
    sort_column = "Flows"
    sort_label = "flow count"
    ascending = False

    if "attack rate" in query_lower:
        sort_column = "Attack Rate"
        sort_label = "attack rate"
    elif "average source bytes" in query_lower or "avg source bytes" in query_lower:
        sort_column = "Avg Source Bytes"
        sort_label = "average source bytes"
    elif "average destination bytes" in query_lower or "avg destination bytes" in query_lower:
        sort_column = "Avg Dest Bytes"
        sort_label = "average destination bytes"
    elif "average packet rate" in query_lower or "avg packet rate" in query_lower or "packet rate" in query_lower:
        sort_column = "Avg Packet Rate"
        sort_label = "average packet rate"
    elif "most common" in query_lower or "top" in query_lower or "domin" in query_lower:
        sort_column = "Flows"
        sort_label = "flow count"

    if "lowest" in query_lower or "least" in query_lower:
        ascending = True

    ranked = grouped.sort_values(sort_column, ascending=ascending)
    best_row = ranked.iloc[0]
    top_table = ranked.head(10).copy()
    label = DIMENSION_LABELS[dimension]

    lines = []
    lines.append(f"### {label} Ranking")
    if filter_descriptions:
        lines.append(f"Filters applied: {', '.join(filter_descriptions)}")
    lines.append("")
    lines.append("#### Key Finding")
    lines.append(
        f"- `{best_row[label]}` has the {'lowest' if ascending else 'highest'} {sort_label} in this view."
    )
    lines.append(
        f"- Metrics for `{best_row[label]}`: flows {int(best_row['Flows']):,}, attack rate {best_row['Attack Rate']:.2f}%, avg source bytes {best_row['Avg Source Bytes']:.2f}, avg packet rate {best_row['Avg Packet Rate']:.2f}."
    )
    lines.append("")
    lines.append("#### Top Results")
    lines.append(dataframe_to_markdown_table(top_table))
    lines.append("")
    lines.append("#### Analyst Notes")
    lines.append(f"- This answer is computed directly from the dataset by grouping on `{dimension}`.")
    lines.append("- Attack rate comes from the `label` column where `1` means attack traffic.")
    lines.append("- For operational decisions, combine ranking metrics with service/state context rather than relying on one metric alone.")

    return {
        "mode": "direct",
        "result": "\n".join(lines),
        "sources": [{
            "content": f"Direct dataframe analysis over {len(filtered_df):,} filtered rows from {DATA_FILE}.",
            "id": "dataframe-analysis"
        }]
    }


def build_contextual_snapshot(df, query):
    filtered_df, filter_descriptions = extract_filters_from_query(query, df)
    if filtered_df.empty:
        filtered_df = df
        filter_descriptions = ["no matching filters were detected; using the full dataset"]

    lines = []
    lines.append(f"Question: {query}")
    lines.append(f"Dataset rows used: {len(filtered_df):,} of {len(df):,}")
    lines.append(f"Filters: {', '.join(filter_descriptions) if filter_descriptions else 'none'}")
    lines.append(f"Attack-labeled share: {filtered_df['label'].mean() * 100:.2f}%")
    lines.append(f"Top protocols: {summarize_top_counts(filtered_df['proto'], top_n=6)}")
    lines.append(f"Top services: {summarize_top_counts(filtered_df['service'], top_n=6)}")
    lines.append(f"Top states: {summarize_top_counts(filtered_df['state'], top_n=6)}")
    lines.append(f"Top attack categories: {summarize_top_counts(filtered_df['attack_cat'], top_n=6)}")

    for dimension in ["proto", "service", "state", "attack_cat"]:
        label = DIMENSION_LABELS[dimension]
        grouped = build_grouped_summary(filtered_df, dimension).head(5)
        lines.append(f"Top {label.lower()} groups:")
        lines.append(dataframe_to_markdown_table(grouped))

    focus_columns = ["proto", "service", "state", "attack_cat", "label", "dur", "sbytes", "dbytes", "rate", "spkts", "dpkts"]
    available_columns = [col for col in focus_columns if col in filtered_df.columns]
    sample_rows = filtered_df[available_columns].head(8).copy()
    lines.append("Sample matching rows:")
    lines.append(dataframe_to_markdown_table(sample_rows))

    return "\n\n".join(lines)


@st.cache_resource
def load_llm():
    return GoogleGenerativeAI(model=gemini_model_name, temperature=0.1)


def build_contextual_llm_response(df, query):
    llm = load_llm()
    snapshot = build_contextual_snapshot(df, query)
    prompt = f"""You are a cybersecurity analyst answering strictly from the provided dataset summary.

Rules:
- Use only the information in the dataset summary below.
- Do not invent unseen values or claim live/current threat intelligence.
- If the question cannot be fully answered from the dataset, say what is known and what is not available.
- Make the answer specific to the user's question, not a generic template.
- Prefer concise, evidence-based observations with concrete metrics.

Dataset summary:
{snapshot}

Answer the user's question in markdown with:
1. Direct answer
2. Supporting evidence from the dataset
3. Analyst interpretation
4. Recommended next checks or mitigations if relevant
"""
    llm_result = llm.invoke(prompt)
    return {
        "mode": "direct-llm",
        "result": str(llm_result),
        "sources": [{
            "content": f"Structured dataset snapshot derived from {DATA_FILE}.",
            "id": "contextual-dataset-summary"
        }]
    }


def build_storyline_llm_report(storyline_result):
    """Ask Gemini for an evidence-bounded investigation report."""
    if not google_api_key:
        return None, "Gemini is unavailable until GOOGLE_API_KEY is added to Streamlit secrets."
    prompt = f"""You are assisting an incident investigator with a dataset-derived evidence set.

Use only the records and relationship evidence below. This dataset may contain labels,
but labels are dataset annotations, not proof of a live incident. Do not claim a confirmed
attack sequence, causality, live monitoring, attribution, or a time order unless the
schema note explicitly says an ordered timestamp is available.

Write concise markdown with these headings:
1. Observed facts (only direct values or stated relationships)
2. Evidence-linked hypotheses (clearly marked as hypotheses and why they are plausible)
3. Investigation steps (specific additional logs, packet captures, endpoint or identity data)
4. Limitations

Evidence set:
{report_context(storyline_result)}
"""
    try:
        return str(load_llm().invoke(prompt)), None
    except Exception as exc:
        return None, f"Gemini could not generate the report: {exc}"


def render_storyline_reconstructor(df):
    render_hero(
        "Attack Storyline Reconstructor",
        "Select an attack-labeled record, identify evidence-linked traffic, and produce an investigation-ready evidence set. Links are similarities in the dataset—not proof of a sequence or cause.",
        "Evidence-Based Investigation"
    )
    st.caption("This UNSW-NB15 export has no reliable timestamp, source IP, or destination IP fields. Record IDs select records only; they are not used as chronology.")

    if "id" not in df.columns or "label" not in df.columns:
        st.warning("Storyline reconstruction needs `id` and `label` columns. The loaded dataset does not provide both.")
        return

    candidates = df[pd.to_numeric(df["label"], errors="coerce").fillna(0) == 1].copy()
    if candidates.empty:
        st.info("No attack-labeled records are available to reconstruct.")
        return

    controls = st.columns(3)
    with controls[0]:
        categories = ["All"] + sorted(candidates["attack_cat"].dropna().astype(str).unique().tolist()) if "attack_cat" in candidates else ["All"]
        category = st.selectbox("Attack category", categories, key="storyline_category")
    if category != "All":
        candidates = candidates[candidates["attack_cat"].astype(str) == category]
    with controls[1]:
        protocols = ["All"] + sorted(candidates["proto"].dropna().astype(str).unique().tolist()) if "proto" in candidates else ["All"]
        protocol = st.selectbox("Protocol", protocols, key="storyline_protocol")
    if protocol != "All":
        candidates = candidates[candidates["proto"].astype(str) == protocol]
    with controls[2]:
        max_related = st.slider("Maximum related records", 5, 60, 25, 5, key="storyline_max_related")

    options = candidates["id"].head(1000).tolist()
    if not options:
        st.info("No records match the selected filters.")
        return
    seed_id = st.selectbox("Seed record ID", options, key="storyline_seed_id")
    st.caption(f"Showing the first {len(options):,} matching IDs for selection ({len(candidates):,} filtered suspicious records).")

    if st.button("Reconstruct Evidence Set", type="primary", key="reconstruct_storyline"):
        try:
            st.session_state.storyline_result = reconstruct_storyline(df, seed_id, max_related=max_related)
            st.session_state.storyline_report_text = None
        except ValueError as exc:
            st.error(f"Unable to reconstruct storyline: {exc}")

    result = st.session_state.get("storyline_result")
    if result is None:
        return

    st.info(result.schema_note)
    seed_fields = [field for field in ["id", "attack_cat", "label", "proto", "service", "state", "dur", "spkts", "dpkts", "sbytes", "dbytes", "rate"] if field in result.seed.index]
    st.subheader("Selected evidence record")
    st.dataframe(pd.DataFrame([result.seed[seed_fields]]), use_container_width=True, hide_index=True)

    st.subheader("Timeline / evidence set")
    if result.timestamp_column:
        st.caption(f"Events are ordered by `{result.timestamp_column}`.")
        timeline_columns = [column for column in ["id", result.timestamp_column, "attack_cat", "proto", "service", "state"] if column in result.related.columns]
        st.dataframe(result.related[timeline_columns], use_container_width=True, hide_index=True)
    else:
        st.warning("Chronological timeline unavailable: the schema has no reliable timestamp. The records below are an unordered evidence set.")

    if result.evidence.empty:
        st.info("No related suspicious records met the evidence-linking threshold for this seed record.")
    else:
        st.subheader("Relationship visualization")
        chart_data = result.evidence.copy()
        relationship_chart = (
            alt.Chart(chart_data)
            .mark_bar(cornerRadiusEnd=5, color="#14b8a6")
            .encode(
                y=alt.Y("Related record:N", sort="-x", title="Evidence-linked record"),
                x=alt.X("Relationship score:Q", title="Evidence-link score"),
                tooltip=["Seed record", "Related record", "Relationship score", "Evidence"],
            )
            .properties(height=max(220, min(600, 24 * len(chart_data))), title="Links to the selected record (not causal edges)")
            .configure_view(strokeOpacity=0)
        )
        st.altair_chart(relationship_chart, use_container_width=True)

        st.subheader("Evidence table")
        st.dataframe(result.evidence, use_container_width=True, hide_index=True)
        display_fields = [field for field in ["id", "attack_cat", "label", "proto", "service", "state", "dur", "spkts", "dpkts", "sbytes", "dbytes", "rate", "ct_srv_src", "ct_srv_dst", "ct_src_ltm", "ct_dst_ltm"] if field in result.related.columns]
        st.subheader("Related record characteristics")
        st.dataframe(result.related[display_fields], use_container_width=True, hide_index=True)

    st.subheader("AI investigation report")
    if st.button("Generate grounded Gemini report", key="generate_storyline_ai_report"):
        report, error = build_storyline_llm_report(result)
        if error:
            st.error(error)
        else:
            st.session_state.storyline_report_text = report
    if st.session_state.get("storyline_report_text"):
        st.markdown(st.session_state.storyline_report_text)


def get_stream_batch(df, start_idx, batch_size):
    total_rows = len(df)
    start_idx = start_idx % total_rows
    end_idx = start_idx + batch_size
    if end_idx <= total_rows:
        batch = df.iloc[start_idx:end_idx].copy()
    else:
        first = df.iloc[start_idx:].copy()
        second = df.iloc[: end_idx - total_rows].copy()
        batch = pd.concat([first, second], ignore_index=True)
    batch.reset_index(drop=True, inplace=True)
    return batch


def score_stream_batch(batch_df):
    detector_bundle = fit_stream_detector()
    numeric_cols = detector_bundle["numeric_cols"]
    features = batch_df[numeric_cols].copy()
    features = features.fillna(features.median(numeric_only=True))
    scaled = detector_bundle["scaler"].transform(features)
    raw_scores = -detector_bundle["detector"].score_samples(scaled)

    scored_batch = batch_df.copy()
    scored_batch["anomaly_score"] = raw_scores
    scored_batch["risk_level"] = pd.cut(
        scored_batch["anomaly_score"],
        bins=[-float("inf"), detector_bundle["threshold"], detector_bundle["threshold"] * 1.15, float("inf")],
        labels=["Normal Range", "Elevated", "Critical"],
    )
    scored_batch["is_anomaly"] = scored_batch["anomaly_score"] >= detector_bundle["threshold"]
    return scored_batch, detector_bundle


def infer_tactic_hints(proto, service, state, attack_cat):
    hints = []
    proto = str(proto).lower()
    service = str(service).lower()
    state = str(state).upper()
    attack_cat = str(attack_cat)

    if attack_cat in {"Reconnaissance", "Analysis"} or service in {"dns", "ftp", "ssh"}:
        hints.append("Discovery")
    if attack_cat in {"Exploits", "Backdoor", "Shellcode"}:
        hints.append("Initial Access / Execution")
    if attack_cat in {"DoS", "Generic"}:
        hints.append("Impact")
    if service in {"http", "ftp-data", "smtp", "dns"}:
        hints.append("Command and Control / Exfiltration")
    if state in {"INT", "REQ", "CON"}:
        hints.append("Suspicious Session Establishment")
    if proto in {"arp", "ospf"}:
        hints.append("Network Infrastructure Manipulation")

    if not hints:
        hints.append("General Network Anomaly")
    return ", ".join(dict.fromkeys(hints))


def compute_incident_severity(row, threshold):
    score_factor = min(float(row["avg_anomaly_score"]) / max(threshold, 1e-6), 2.0)
    flow_factor = min(float(row["flows"]) / 25.0, 2.0)
    attack_factor = min(float(row["attack_hit_rate"]) / 50.0, 2.0)
    severity = (score_factor * 0.5) + (flow_factor * 0.25) + (attack_factor * 0.25)
    if severity >= 1.5:
        return "Critical"
    if severity >= 1.0:
        return "High"
    if severity >= 0.65:
        return "Medium"
    return "Low"


def summarize_stream_batch(scored_batch, detector_bundle):
    anomaly_df = scored_batch[scored_batch["is_anomaly"]].copy()
    anomaly_count = int(len(anomaly_df))
    attack_eval_count = int(scored_batch["label"].sum()) if "label" in scored_batch.columns else 0

    top_protocol = scored_batch["proto"].mode().iat[0] if not scored_batch["proto"].mode().empty else "N/A"
    dominant_service = scored_batch["service"].mode().iat[0] if not scored_batch["service"].mode().empty else "N/A"

    incidents = (
        anomaly_df.groupby(["proto", "service", "state", "attack_cat"], dropna=False)
        .agg(
            flows=("id", "size"),
            avg_anomaly_score=("anomaly_score", "mean"),
            avg_rate=("rate", "mean"),
            avg_sbytes=("sbytes", "mean"),
            avg_dbytes=("dbytes", "mean"),
            attack_hit_rate=("label", "mean"),
        )
        .reset_index()
        .sort_values(["flows", "avg_anomaly_score"], ascending=[False, False])
        if not anomaly_df.empty
        else pd.DataFrame(columns=["proto", "service", "state", "attack_cat", "flows", "avg_anomaly_score", "avg_rate", "avg_sbytes", "avg_dbytes", "attack_hit_rate"])
    )

    if not incidents.empty:
        incidents["attack_hit_rate"] = incidents["attack_hit_rate"] * 100
        incidents["tactic_hints"] = incidents.apply(
            lambda row: infer_tactic_hints(row["proto"], row["service"], row["state"], row["attack_cat"]),
            axis=1,
        )
        incidents["severity"] = incidents.apply(
            lambda row: compute_incident_severity(row, detector_bundle["threshold"]),
            axis=1,
        )
        incidents = incidents.sort_values(
            ["severity", "flows", "avg_anomaly_score"],
            ascending=[True, False, False],
            key=lambda s: s.map({"Critical": 0, "High": 1, "Medium": 2, "Low": 3}) if s.name == "severity" else s,
        )

    summary = {
        "window_flows": int(len(scored_batch)),
        "anomaly_count": anomaly_count,
        "anomaly_rate": (anomaly_count / len(scored_batch)) * 100 if len(scored_batch) else 0.0,
        "attack_eval_count": attack_eval_count,
        "attack_eval_rate": (attack_eval_count / len(scored_batch)) * 100 if len(scored_batch) else 0.0,
        "top_protocol": top_protocol,
        "dominant_service": dominant_service,
        "mean_anomaly_score": float(scored_batch["anomaly_score"].mean()),
        "critical_flows": int((scored_batch["risk_level"] == "Critical").sum()),
        "incidents": incidents,
        "top_anomalies": scored_batch.sort_values("anomaly_score", ascending=False).head(15),
        "protocol_counts": scored_batch["proto"].value_counts().head(10),
        "service_counts": scored_batch["service"].value_counts().head(10),
        "attack_counts": scored_batch["attack_cat"].value_counts().head(10),
        "threshold": detector_bundle["threshold"],
        "severity_counts": incidents["severity"].value_counts() if not incidents.empty else pd.Series(dtype=int),
    }
    return summary


def summarize_distribution_shift(current_counts, previous_counts, label):
    current_share = current_counts / max(current_counts.sum(), 1)
    previous_share = previous_counts / max(previous_counts.sum(), 1)
    combined_index = current_share.index.union(previous_share.index)
    current_share = current_share.reindex(combined_index, fill_value=0.0)
    previous_share = previous_share.reindex(combined_index, fill_value=0.0)
    delta = (current_share - previous_share).abs().sort_values(ascending=False)
    top = delta.head(3)
    if top.empty:
        return f"No major {label} drift detected."
    parts = []
    for name, value in top.items():
        parts.append(f"{name} ({value * 100:.2f} pp)")
    return f"Top {label} drift: " + ", ".join(parts)


def build_stream_drift_summary(current_summary, previous_summary):
    anomaly_delta = current_summary["anomaly_rate"] - previous_summary["anomaly_rate"]
    attack_delta = current_summary["attack_eval_rate"] - previous_summary["attack_eval_rate"]
    lines = []
    lines.append("### Window Drift Analysis")
    lines.append(
        f"- Anomaly rate changed from {previous_summary['anomaly_rate']:.2f}% to {current_summary['anomaly_rate']:.2f}% ({anomaly_delta:+.2f} pp)."
    )
    lines.append(
        f"- Attack-labeled rate changed from {previous_summary['attack_eval_rate']:.2f}% to {current_summary['attack_eval_rate']:.2f}% ({attack_delta:+.2f} pp)."
    )
    lines.append(f"- {summarize_distribution_shift(current_summary['protocol_counts'], previous_summary['protocol_counts'], 'protocol')}")
    lines.append(f"- {summarize_distribution_shift(current_summary['service_counts'], previous_summary['service_counts'], 'service')}")
    lines.append(f"- {summarize_distribution_shift(current_summary['attack_counts'], previous_summary['attack_counts'], 'attack-category')}")
    return "\n".join(lines)


def build_window_history(df, current_start_idx, batch_size, step_size, windows=8):
    rows = []
    for offset in range(windows - 1, -1, -1):
        idx = current_start_idx - (offset * step_size)
        batch = get_stream_batch(df, idx, batch_size)
        scored_batch, detector_bundle = score_stream_batch(batch)
        summary = summarize_stream_batch(scored_batch, detector_bundle)
        rows.append({
            "Window": f"W-{offset}" if offset else "Current",
            "Start Index": idx % len(df),
            "Anomaly Rate": round(summary["anomaly_rate"], 2),
            "Attack Rate": round(summary["attack_eval_rate"], 2),
            "Critical Flows": summary["critical_flows"],
            "Dominant Protocol": summary["top_protocol"],
        })
    return pd.DataFrame(rows)


def build_stream_snapshot(scored_batch, stream_summary, start_idx):
    lines = []
    lines.append(f"Replay window start index: {start_idx}")
    lines.append(f"Window size: {stream_summary['window_flows']}")
    lines.append(f"Anomaly count: {stream_summary['anomaly_count']} ({stream_summary['anomaly_rate']:.2f}%)")
    lines.append(f"Attack-labeled flows in this window: {stream_summary['attack_eval_count']} ({stream_summary['attack_eval_rate']:.2f}%)")
    lines.append(f"Critical flows: {stream_summary['critical_flows']}")
    lines.append(f"Dominant protocol: {stream_summary['top_protocol']}")
    lines.append(f"Dominant service: {stream_summary['dominant_service']}")
    lines.append(f"Mean anomaly score: {stream_summary['mean_anomaly_score']:.4f}")
    lines.append(f"Anomaly threshold: {stream_summary['threshold']:.4f}")
    lines.append("")
    lines.append("Top protocol counts:")
    lines.append(dataframe_to_markdown_table(stream_summary["protocol_counts"].rename_axis("Protocol").reset_index(name="Flows")))
    lines.append("")
    lines.append("Top service counts:")
    lines.append(dataframe_to_markdown_table(stream_summary["service_counts"].rename_axis("Service").reset_index(name="Flows")))
    lines.append("")
    if not stream_summary["incidents"].empty:
        lines.append("Top incident clusters:")
        lines.append(dataframe_to_markdown_table(stream_summary["incidents"].head(8)))
    lines.append("")
    lines.append("Top anomalous flows:")
    columns = [col for col in ["id", "proto", "service", "state", "attack_cat", "label", "rate", "sbytes", "dbytes", "anomaly_score", "risk_level"] if col in scored_batch.columns]
    lines.append(dataframe_to_markdown_table(stream_summary["top_anomalies"][columns]))
    return "\n\n".join(lines)


def build_stream_llm_brief(scored_batch, stream_summary, start_idx):
    llm = load_llm()
    snapshot = build_stream_snapshot(scored_batch, stream_summary, start_idx)
    prompt = f"""You are a SOC analyst writing a real-time incident brief from a streaming network monitor.

Use only the snapshot below.
Do not invent facts outside the snapshot.
Explain what appears to be happening in this replay window, which clusters look most suspicious, and what an analyst should check next.
Mention whether anomaly spikes align with labeled attacks, but do not treat labels as if they would exist in live production.

Snapshot:
{snapshot}
"""
    result = llm.invoke(prompt)
    return str(result)


def render_realtime_monitor(df):
    st.subheader("Real-Time Threat Monitor")
    st.caption("Research-inspired streaming replay using batch windows, Isolation Forest anomaly scoring, incident clustering, and LLM incident briefing.")

    control_cols = st.columns(4)
    with control_cols[0]:
        batch_size = st.slider("Batch Size", min_value=100, max_value=5000, value=750, step=50)
    with control_cols[1]:
        step_size = st.slider("Replay Step", min_value=50, max_value=2000, value=250, step=50)
    with control_cols[2]:
        if st.button("Advance Stream", key="advance_stream_button", type="primary"):
            st.session_state.stream_start_idx = (st.session_state.stream_start_idx + step_size) % len(df)
    with control_cols[3]:
        if st.button("Reset Stream", key="reset_stream_button"):
            st.session_state.stream_start_idx = 0

    batch = get_stream_batch(df, st.session_state.stream_start_idx, batch_size)
    scored_batch, detector_bundle = score_stream_batch(batch)
    stream_summary = summarize_stream_batch(scored_batch, detector_bundle)
    previous_batch = get_stream_batch(df, st.session_state.stream_start_idx - step_size, batch_size)
    previous_scored_batch, _ = score_stream_batch(previous_batch)
    previous_summary = summarize_stream_batch(previous_scored_batch, detector_bundle)
    drift_summary = build_stream_drift_summary(stream_summary, previous_summary)
    window_history = build_window_history(df, st.session_state.stream_start_idx, batch_size, step_size)

    metric_cols = st.columns(6)
    metric_cols[0].metric("Window Flows", f"{stream_summary['window_flows']:,}")
    metric_cols[1].metric("Anomalies", f"{stream_summary['anomaly_count']:,}", f"{stream_summary['anomaly_rate']:.2f}%")
    metric_cols[2].metric("Critical Flows", f"{stream_summary['critical_flows']:,}")
    metric_cols[3].metric("Top Protocol", str(stream_summary["top_protocol"]).upper())
    metric_cols[4].metric("Attack-Labeled Eval", f"{stream_summary['attack_eval_count']:,}", f"{stream_summary['attack_eval_rate']:.2f}%")
    metric_cols[5].metric("Critical Incidents", f"{int(stream_summary['severity_counts'].get('Critical', 0)):,}")

    st.markdown('<div class="stream-panel">', unsafe_allow_html=True)
    chart_col1, chart_col2, chart_col3 = st.columns(3)
    with chart_col1:
        st.markdown("**Protocol Mix In Current Window**")
        st.altair_chart(
            build_distribution_chart(stream_summary["protocol_counts"], "Protocol", color="#1a73e8", top_n=8),
            use_container_width=True,
        )
    with chart_col2:
        st.markdown("**Attack Categories In Current Window**")
        st.altair_chart(
            build_distribution_chart(stream_summary["attack_counts"], "Attack Category", color="#f97316", top_n=8),
            use_container_width=True,
        )
    with chart_col3:
        st.markdown("**Incident Severity Queue**")
        if stream_summary["severity_counts"].empty:
            st.info("No incidents above threshold.")
        else:
            st.altair_chart(build_incident_severity_chart(stream_summary["severity_counts"]), use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown(drift_summary)

    st.markdown('<div class="stream-panel">', unsafe_allow_html=True)
    trend_col1, trend_col2 = st.columns(2)
    with trend_col1:
        st.markdown("**Anomaly Trend Across Windows**")
        trend_chart = (
            alt.Chart(window_history)
            .mark_line(point=True, color="#1a73e8", strokeWidth=3)
            .encode(
                x=alt.X("Window:N", sort=list(window_history["Window"]), title="Replay Window"),
                y=alt.Y("Anomaly Rate:Q", title="Anomaly Rate (%)"),
                tooltip=["Window", "Start Index", "Anomaly Rate", "Attack Rate", "Critical Flows", "Dominant Protocol"],
            )
            .properties(height=280)
            .configure_view(strokeOpacity=0)
            .configure_axis(labelColor="#173057", titleColor="#173057", gridColor="rgba(23,48,87,0.10)")
            .configure_title(color="#102342")
        )
        st.altair_chart(trend_chart, use_container_width=True)
    with trend_col2:
        st.markdown("**Attack vs Anomaly Alignment**")
        alignment_chart = (
            alt.Chart(window_history.melt(id_vars=["Window"], value_vars=["Anomaly Rate", "Attack Rate"], var_name="Metric", value_name="Value"))
            .mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6)
            .encode(
                x=alt.X("Window:N", title="Replay Window"),
                y=alt.Y("Value:Q", title="Rate (%)"),
                color=alt.Color("Metric:N", scale=alt.Scale(range=["#14b8a6", "#f59e0b"])),
                tooltip=["Window", "Metric", "Value"],
                xOffset="Metric:N",
            )
            .properties(height=280)
            .configure_view(strokeOpacity=0)
            .configure_axis(labelColor="#173057", titleColor="#173057", gridColor="rgba(23,48,87,0.10)")
            .configure_title(color="#102342")
        )
        st.altair_chart(alignment_chart, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown("**Incident Clusters**")
    if stream_summary["incidents"].empty:
        st.info("No anomaly clusters crossed the threshold in this replay window.")
    else:
        st.dataframe(stream_summary["incidents"].head(12), use_container_width=True, hide_index=True)
        incident_names = [
            f"{row['severity']} | {str(row['proto']).upper()} | {row['service']} | {row['attack_cat']}"
            for _, row in stream_summary["incidents"].head(12).iterrows()
        ]
        selected_incident = st.selectbox("Incident Drill-Down", incident_names, key="incident_drilldown")
        selected_idx = incident_names.index(selected_incident)
        incident_row = stream_summary["incidents"].head(12).iloc[selected_idx]
        st.markdown(
            f"""
            <div class="insight-box">
                <strong>Severity:</strong> {incident_row['severity']}<br/>
                <strong>Tactic Hints:</strong> {incident_row['tactic_hints']}<br/>
                <strong>Flows:</strong> {int(incident_row['flows']):,}<br/>
                <strong>Average Anomaly Score:</strong> {incident_row['avg_anomaly_score']:.4f}<br/>
                <strong>Average Packet Rate:</strong> {incident_row['avg_rate']:.2f}<br/>
                <strong>Attack-Hit Rate:</strong> {incident_row['attack_hit_rate']:.2f}%
            </div>
            """,
            unsafe_allow_html=True,
        )
        incidents_csv = stream_summary["incidents"].to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download Incident Queue CSV",
            data=incidents_csv,
            file_name=f"incident_queue_{st.session_state.stream_start_idx}.csv",
            mime="text/csv",
            key="download_incident_csv",
        )

    st.markdown("**Most Anomalous Flows**")
    anomaly_columns = [col for col in ["id", "proto", "service", "state", "attack_cat", "label", "rate", "sbytes", "dbytes", "anomaly_score", "risk_level"] if col in scored_batch.columns]
    st.dataframe(stream_summary["top_anomalies"][anomaly_columns], use_container_width=True, hide_index=True)

    with st.expander("Why This Is Advanced"):
        st.markdown(
            "- Uses an unsupervised anomaly detector inspired by the Isolation Forest research paper for rare-behavior detection.\n"
            "- Treats the dataset as a traffic stream by replaying it in windows.\n"
            "- Clusters anomalous flows into incident groups by protocol, service, state, and attack category.\n"
            "- Adds severity scoring, MITRE-style tactic hints, and drift analysis between adjacent windows.\n"
            "- Lets the LLM generate an analyst brief from structured streaming evidence instead of generic free-form chat."
        )

    if st.button("Generate LLM Incident Brief", key="generate_stream_brief"):
        with st.spinner("Generating incident brief..."):
            incident_brief = build_stream_llm_brief(scored_batch, stream_summary, st.session_state.stream_start_idx)
        st.markdown("### LLM Incident Brief")
        st.markdown(incident_brief)
        st.download_button(
            "Download Incident Brief",
            data=incident_brief,
            file_name=f"incident_brief_{st.session_state.stream_start_idx}.md",
            mime="text/markdown",
            key="download_incident_brief",
        )


def protocol_metrics_table(df, protocols):
    numeric_cols = ["dur", "spkts", "dpkts", "sbytes", "dbytes", "rate", "sjit", "djit", "tcprtt"]
    rows = []
    total_rows = len(df)

    for proto in protocols:
        proto_df = df[df["proto"].astype(str).str.lower() == proto]
        if proto_df.empty:
            continue
        rows.append({
            "Protocol": proto.upper(),
            "Flows": int(len(proto_df)),
            "Share of Dataset": round((len(proto_df) / total_rows) * 100, 2),
            "Attack Rate": round(proto_df["label"].mean() * 100, 2),
            "Top Attack Categories": summarize_top_counts(proto_df["attack_cat"], top_n=4),
            "Top Services": summarize_top_counts(proto_df["service"], top_n=4),
            "Top States": summarize_top_counts(proto_df["state"], top_n=4),
            "Avg Duration": round(proto_df["dur"].mean(), 4),
            "Avg Source Bytes": round(proto_df["sbytes"].mean(), 2),
            "Avg Dest Bytes": round(proto_df["dbytes"].mean(), 2),
            "Avg Packet Rate": round(proto_df["rate"].mean(), 2),
            "Avg Src Packets": round(proto_df["spkts"].mean(), 2),
            "Avg Dst Packets": round(proto_df["dpkts"].mean(), 2),
        })

        if "sjit" in proto_df:
            rows[-1]["Avg Src Jitter"] = round(proto_df["sjit"].mean(), 2)
        if "djit" in proto_df:
            rows[-1]["Avg Dst Jitter"] = round(proto_df["djit"].mean(), 2)
        if "tcprtt" in proto_df and proto == "tcp":
            rows[-1]["Avg TCP RTT"] = round(proto_df["tcprtt"].mean(), 4)

    return pd.DataFrame(rows)


def build_protocol_comparison_response(df, query):
    protocols = extract_protocols_from_query(query, df)
    metrics_df = protocol_metrics_table(df, protocols)
    if metrics_df.empty:
        return {
            "mode": "direct",
            "result": "I could not find enough protocol-specific data to compare the requested protocols in this dataset.",
            "sources": []
        }

    lines = []
    lines.append("### Protocol Comparison")
    lines.append(f"Compared protocols: {', '.join(proto.upper() for proto in protocols)}")
    lines.append(f"Dataset size: {len(df):,} flows")
    lines.append("")
    lines.append("#### High-Level Findings")

    if len(metrics_df) >= 2:
        by_flows = metrics_df.sort_values("Flows", ascending=False)
        by_attack = metrics_df.sort_values("Attack Rate", ascending=False)
        largest = by_flows.iloc[0]
        riskiest = by_attack.iloc[0]
        lines.append(
            f"- `{largest['Protocol']}` is the most prevalent among the compared protocols with {largest['Flows']:,} flows ({largest['Share of Dataset']:.2f}% of the dataset)."
        )
        lines.append(
            f"- `{riskiest['Protocol']}` has the highest attack-labeled share among the compared protocols at {riskiest['Attack Rate']:.2f}%."
        )

    for _, row in metrics_df.iterrows():
        lines.append(
            f"- `{row['Protocol']}`: attack rate {row['Attack Rate']:.2f}%, avg rate {row['Avg Packet Rate']:.2f}, avg source bytes {row['Avg Source Bytes']:.2f}, top services {row['Top Services']}."
        )

    lines.append("")
    lines.append("#### Detailed Metrics")
    lines.append(dataframe_to_markdown_table(metrics_df))
    lines.append("")
    lines.append("#### Analyst Notes")
    lines.append("- This comparison is computed directly from the CSV, not from semantic retrieval, so it is suitable for protocol-level questions.")
    lines.append("- Attack rate is derived from the `label` column where `1` indicates attack traffic and `0` indicates normal traffic.")
    lines.append("- For protocol-specific behavior, top services and states often explain traffic role better than raw volume alone.")

    return {
        "mode": "direct",
        "result": "\n".join(lines),
        "sources": [{
            "content": f"Direct dataframe analysis over {len(df):,} rows from {DATA_FILE}.",
            "id": "dataframe-analysis"
        }]
    }


def build_dataset_overview_response(df):
    attack_rate = df["label"].mean() * 100
    lines = []
    lines.append("### Dataset Overview")
    lines.append(f"- Total flows: {len(df):,}")
    lines.append(f"- Attack-labeled flows: {int(df['label'].sum()):,} ({attack_rate:.2f}%)")
    lines.append(f"- Normal flows: {int((df['label'] == 0).sum()):,} ({100 - attack_rate:.2f}%)")
    lines.append("")
    lines.append("#### Top Protocols")
    lines.append(dataframe_to_markdown_table(df["proto"].value_counts().head(10).rename_axis("Protocol").reset_index(name="Flows")))
    lines.append("")
    lines.append("#### Top Attack Categories")
    lines.append(dataframe_to_markdown_table(df["attack_cat"].value_counts().head(10).rename_axis("Attack Category").reset_index(name="Flows")))
    lines.append("")
    lines.append("#### Top Services")
    lines.append(dataframe_to_markdown_table(df["service"].value_counts().head(10).rename_axis("Service").reset_index(name="Flows")))
    lines.append("")
    lines.append("#### Analyst Notes")
    lines.append("- TCP and UDP dominate the dataset by flow count.")
    lines.append("- `Generic`, `Exploits`, `Fuzzers`, and `DoS` are among the largest attack categories.")
    lines.append("- Many flows use service `-`, which usually means the service was not identified rather than absent traffic.")
    return {
        "mode": "direct",
        "result": "\n".join(lines),
        "sources": [{
            "content": f"Direct dataframe analysis over {len(df):,} rows from {DATA_FILE}.",
            "id": "dataframe-analysis"
        }]
    }


def build_service_comparison_response(df, query):
    categories = extract_attack_categories_from_query(query, df)
    comparison_rows = []

    for category in categories:
        subset = df[df["attack_cat"] == category]
        if subset.empty:
            continue
        top_services = subset["service"].value_counts().head(8)
        comparison_rows.append({
            "Attack Category": category,
            "Flows": int(len(subset)),
            "Attack Rate": round(subset["label"].mean() * 100, 2),
            "Top Services": ", ".join(f"{service} ({count:,})" for service, count in top_services.items()) if not top_services.empty else "No data",
            "Top States": summarize_top_counts(subset["state"], top_n=5),
            "Avg Source Bytes": round(subset["sbytes"].mean(), 2),
            "Avg Dest Bytes": round(subset["dbytes"].mean(), 2),
            "Avg Packet Rate": round(subset["rate"].mean(), 2),
        })

    comparison_df = pd.DataFrame(comparison_rows)
    if comparison_df.empty:
        return {
            "mode": "direct",
            "result": "I could not find enough attack-category data to compare the requested services.",
            "sources": []
        }

    lines = []
    lines.append("### Service Comparison by Attack Category")
    lines.append(f"Compared categories: {', '.join(categories)}")
    lines.append("")
    lines.append("#### High-Level Findings")
    for _, row in comparison_df.iterrows():
        lines.append(
            f"- `{row['Attack Category']}`: {row['Flows']:,} flows, top services {row['Top Services']}, top states {row['Top States']}."
        )
    lines.append("")
    lines.append("#### Detailed Metrics")
    lines.append(dataframe_to_markdown_table(comparison_df))
    lines.append("")
    lines.append("#### Analyst Notes")
    lines.append("- This comparison is computed directly from the CSV and groups flows by `attack_cat`.")
    lines.append("- Service `-` usually means the service was not identified, so interpret it separately from named services like `http` or `dns`.")
    lines.append("- Comparing services by attack category is useful for spotting which application patterns dominate benign versus malicious traffic.")

    return {
        "mode": "direct",
        "result": "\n".join(lines),
        "sources": [{
            "content": f"Direct dataframe analysis over {len(df):,} rows from {DATA_FILE}.",
            "id": "dataframe-analysis"
        }]
    }


def analyze_query(df, query):
    if is_live_or_recent_query(query):
        return build_scope_warning_response(query)
    if is_protocol_comparison_query(query, df):
        return build_protocol_comparison_response(df, query)
    if is_service_comparison_query(query, df):
        return build_service_comparison_response(df, query)
    if is_dataset_overview_query(query):
        return build_dataset_overview_response(df)
    if is_generic_data_question(query):
        response = build_generic_data_response(df, query)
        if response is not None:
            return response
    return build_contextual_llm_response(df, query)

# --- Caching Models and Chain ---
@st.cache_resource
def load_chain_from_prebuilt_db():
    """
    Loads the pre-built Chroma DB and initializes the RAG chain.
    This function runs only once due to st.cache_resource.
    """
    st.info("Loading AI models and pre-built vector database. This will be quick!", icon="⏳")

    # Check if pre-built DB exists
    if not os.path.exists(PERSIST_DIRECTORY):
        st.error(f"Pre-built Chroma database not found at '{PERSIST_DIRECTORY}'.")
        st.error("Please run `python build_chroma_db.py` first to create the database.")
        st.stop()

    # Initialize embedding model (needed to load Chroma DB)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    embedding_model = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL_NAME,
        model_kwargs={'device': device},
        encode_kwargs={'batch_size': 64}
    )

    # Clear cache and collect garbage
    torch.cuda.empty_cache()
    gc.collect()

    # Load Chroma vector store from disk
    docsearch = Chroma(
        persist_directory=PERSIST_DIRECTORY,
        embedding_function=embedding_model
    )
    st.success("Chroma vector database loaded successfully!", icon="✅")


    # Initialize the LLM
    llm = GoogleGenerativeAI(model=gemini_model_name, temperature=0.1)

    # Define the prompt template
    cyber_prompt_template = """As a highly skilled cybersecurity analyst, analyze the following network traffic details:
    {context}

    Based on the provided data, answer the following question: {question}

    Provide your answer in markdown format, including:
    1.  **Threat Classification & Confidence Assessment:**
    *   **Classification:** State the most probable threat category (e.g., Normal, Exploits, DoS, Reconnaissance, Fuzzers, Generic, Shellcode, Worms, Backdoors, Analysis, or "Undetermined" if insufficient evidence).
    *   
    *   **Reasoning for Confidence:** Briefly explain *why* you are confident or not, referencing the specific data points that support your assessment.
    2.  **Confidence Level:** Provide a confidence level (High/Medium/Low) for your classification.
    **Reasoning for Confidence:** Briefly explain *why* you are confident or not, referencing the specific data points that support your assessment.
    3.  *   List specific, quantifiable features and their values from the provided records that are highly indicative of the identified classification or relevant to the question.
    *   Explain *how* these indicators (e.g., high rates, specific states, packet counts, byte transfers, unusual TCP timings, jitter, or contextual features like `ct_srv_src`) collectively point to your conclusion.
    *   Highlight any patterns, anomalies, or relationships you observe across the retrieved records.
    4.  **Actionable Mitigation Steps & Further Recommendations:**
    *   Propose concrete, actionable mitigation strategies directly related to the identified threat or observed patterns.
    *   Suggest immediate steps for incident responders or network administrators.
    *   Identify any further investigations or data points that would be crucial for a more complete understanding or deeper analysis (e.g., "Requires full packet capture for payload analysis," "Need logs from endpoint X").
    5.  
    """

    CYBER_PROMPT = PromptTemplate(
        template=cyber_prompt_template,
        input_variables=["context", "question"]
    )

    # Initialize the QA chain
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=docsearch.as_retriever(search_kwargs={"k":75}),
        chain_type_kwargs={"prompt": CYBER_PROMPT},
        return_source_documents=True
    )

    st.success("AI models and chain initialized!", icon="✅")
    return qa_chain

df = load_dataset()
if df.empty:
    st.error("Unable to load the network dataset. Verify that the CSV is valid and run `git lfs pull` if this repository was cloned without its LFS data.")
    if df.attrs.get("load_error"):
        st.caption(f"Dataset error: {df.attrs['load_error']}")
    st.stop()
render_sidebar_overview(df)
render_sidebar_history_shell()

# --- Main Content Area ---
analysis_tab, monitor_tab, storyline_tab = st.tabs(["Analyst Q&A", "Real-Time Monitor", "Attack Storyline"])

with analysis_tab:
    render_hero(
        "AnalystQ&A",
        "Ask natural-language cybersecurity questions and get structured, dataset-grounded answers with clear evidence, comparisons, and analyst interpretation.",
        "Interactive Analyst Workspace"
    )
    render_metric_card_grid([
        ("Total Flows", f"{len(df):,}", "Loaded from UNSW-NB15"),
        ("Attack Rate", f"{df['label'].mean() * 100:.2f}%", "Based on labeled traffic"),
        ("Top Protocol", str(df['proto'].mode().iat[0]).upper(), "Highest frequency protocol"),
        ("Top Attack", str(df['attack_cat'].mode().iat[0]), "Most common category"),
    ])

    quick_col1, quick_col2, quick_col3, quick_col4 = st.columns(4)
    if quick_col1.button("TCP vs UDP", key="quick_q_tcp_udp"):
        st.session_state.current_query_input = "Compare TCP vs UDP traffic patterns in these logs."
    if quick_col2.button("Highest Attack Rate", key="quick_q_attack_rate"):
        st.session_state.current_query_input = "Which protocol has the highest attack rate?"
    if quick_col3.button("Normal vs DoS", key="quick_q_normal_dos"):
        st.session_state.current_query_input = "Which services appear most often in Normal traffic vs DoS traffic?"
    if quick_col4.button("Mitigation Advice", key="quick_q_mitigation"):
        st.session_state.current_query_input = "What mitigation steps fit the attack patterns shown here?"

    user_query = st.text_area(
        "Enter your query about network traffic patterns or potential threats:",
        "Compare TCP vs UDP traffic patterns in these logs.",
        key="current_query_input"
    )

    if st.button("Analyze Traffic", type="primary"):
        if not user_query:
            st.warning("Please enter a question to analyze.")
        else:
            with st.spinner("Analyzing... Please wait."):
                response = analyze_query(df, user_query)

            st.session_state.chat_history.append({
                "query": user_query,
                "result": response["result"],
                "sources": response.get("sources", [])
            })

            st.subheader("Analysis Result")
            st.markdown(response["result"])

            if response.get("mode") == "rag" and response.get("source_documents"):
                with st.expander("See Source Documents"):
                    for i, doc_info in enumerate(response["source_documents"]):
                        st.write(f"**Document {i+1} (ID: {doc_info.metadata.get('id', 'N/A')}):**")
                        st.text(doc_info.page_content[:500] + "...")
            elif response.get("sources"):
                with st.expander("See Analysis Source"):
                    for source in response["sources"]:
                        st.write(f"- {source['content']}")

    st.markdown("### Dataset Intelligence Overview")
    overview_col1, overview_col2 = st.columns(2)
    with overview_col1:
        protocol_chart = build_distribution_chart(df["proto"].value_counts(), "Protocol", color="#4f8cff")
        st.altair_chart(protocol_chart, use_container_width=True)
        attack_chart = build_distribution_chart(df["attack_cat"].value_counts(), "Attack Category", color="#14b8a6")
        st.altair_chart(attack_chart, use_container_width=True)
    with overview_col2:
        service_chart = build_distribution_chart(df["service"].value_counts(), "Service", color="#f59e0b")
        st.altair_chart(service_chart, use_container_width=True)
        state_chart = build_distribution_chart(df["state"].value_counts(), "State", color="#ef4444")
        st.altair_chart(state_chart, use_container_width=True)

    with st.expander("Interactive Data Explorer"):
        explorer_cols = st.columns(3)
        protocol_filter = explorer_cols[0].selectbox("Protocol Filter", ["All"] + sorted(df["proto"].dropna().astype(str).unique().tolist()))
        attack_filter = explorer_cols[1].selectbox("Attack Filter", ["All"] + sorted(df["attack_cat"].dropna().astype(str).unique().tolist()))
        service_filter = explorer_cols[2].selectbox("Service Filter", ["All"] + sorted(df["service"].dropna().astype(str).unique().tolist()))

        filtered_df = df.copy()
        if protocol_filter != "All":
            filtered_df = filtered_df[filtered_df["proto"] == protocol_filter]
        if attack_filter != "All":
            filtered_df = filtered_df[filtered_df["attack_cat"] == attack_filter]
        if service_filter != "All":
            filtered_df = filtered_df[filtered_df["service"] == service_filter]

        render_metric_card_grid([
            ("Filtered Flows", f"{len(filtered_df):,}", "rows matching current filters"),
            ("Filtered Attack Rate", f"{filtered_df['label'].mean() * 100 if len(filtered_df) else 0:.2f}%", "label-based attack ratio"),
            ("Top State", str(filtered_df['state'].mode().iat[0]) if len(filtered_df) and not filtered_df['state'].mode().empty else "N/A", "most common connection state"),
        ])
        st.dataframe(
            filtered_df.head(30),
            use_container_width=True,
            hide_index=True,
        )

with monitor_tab:
    render_hero(
        "Real-Time Monitor",
        "Replay traffic as a live stream, surface high-risk clusters, track anomaly drift, and generate incident briefs that feel closer to a premium SOC workflow.",
        "Streaming Threat Operations"
    )
    render_realtime_monitor(df)

with storyline_tab:
    render_storyline_reconstructor(df)

# --- Sidebar for Chat History ---
# --- Sidebar for Chat History ---
with st.sidebar:
    st.markdown("### Previous Analyses")

    if st.button("Clear History", key="clear_history_button"):
        st.session_state.chat_history = []
        st.experimental_rerun()  # Force immediate sidebar update

    if st.session_state.chat_history:
        # Reverse chronological display
        for i, entry in enumerate(reversed(st.session_state.chat_history)):
            query_preview = entry['query']
            if len(query_preview) > 60:
                query_preview = query_preview[:57] + "..."

            with st.expander(f"Q: {query_preview}"):
                st.markdown(f"**Question:** {entry['query']}")
                st.markdown(f"**Answer:**\n{entry['result']}")

                # List sources directly under answer, no nested expander
                if entry.get("sources"):
                    st.markdown("**Sources:**")
                    for j, source in enumerate(entry['sources']):
                        st.write(f"- Source {j+1} (ID: {source['id']}): {source['content'][:150]}...")

                st.markdown("---")  # Separator for each entry
    else:
        st.info("No previous analyses yet. Ask a question to see history here!")


st.markdown("---")
st.caption("LLM based cyber threat intelligence system")
