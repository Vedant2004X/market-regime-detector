import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
import warnings
warnings.filterwarnings('ignore')

st.set_page_config(page_title="Market Regime Detector", page_icon="📈", layout="wide")

st.markdown("""
<style>
.stApp { background-color: #0a0a0a; color: #e0e0e0; }
section[data-testid="stSidebar"] { background-color: #111111; border-right: 1px solid #ff6600; }
h1 { color: #ff6600 !important; font-family: 'Courier New', monospace !important; }
h2, h3 { color: #ff6600 !important; font-family: 'Courier New', monospace !important; }
hr { border-color: #ff6600 !important; opacity: 0.3; }
.bull-box { background: linear-gradient(135deg, #0d2b0d, #1a4a1a); border: 2px solid #00ff00; border-radius: 12px; padding: 20px; text-align: center; }
.bear-box { background: linear-gradient(135deg, #2b0d0d, #4a1a1a); border: 2px solid #ff4444; border-radius: 12px; padding: 20px; text-align: center; }
.metric-card { background-color: #1a1a1a; border: 1px solid #333; border-radius: 8px; padding: 16px; text-align: center; }
.alert-box { background: linear-gradient(135deg, #1a1a2b, #2b2b4a); border: 2px solid #ff6600; border-radius: 12px; padding: 16px; margin: 10px 0; }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_models():
    pipeline = joblib.load('regime_pipeline.pkl')
    scaler   = joblib.load('kmeans_scaler.pkl')
    kmeans   = joblib.load('kmeans_model.pkl')
    return pipeline, scaler, kmeans

pipeline, scaler, kmeans = load_models()

def compute_rsi(series, period=14):
    delta    = series.diff()
    gain     = delta.where(delta > 0, 0)
    loss     = -delta.where(delta < 0, 0)
    avg_gain = gain.rolling(period).mean()
    avg_loss = loss.rolling(period).mean()
    rs       = avg_gain / avg_loss
    return 100 - (100 / (1 + rs))

@st.cache_data(ttl=3600)
def fetch_and_build():
    raw = yf.download("^NSEI", start="2007-09-17", end="2024-12-31",
                      auto_adjust=True, progress=False)
    # Flatten multi-level columns if present
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    df = raw[['Close', 'Volume']].copy()
    df.index = pd.to_datetime(df.index)
    if df.index.tz is not None:
        df.index = df.index.tz_localize(None)
    df['return']     = np.log(df['Close'] / df['Close'].shift(1))
    df['volatility'] = df['return'].rolling(20).std()
    df['rsi']        = compute_rsi(df['Close'])
    df['sma_ratio']  = df['Close'].rolling(50).mean() / df['Close'].rolling(200).mean()
    df['momentum']   = df['Close'].pct_change(20)
    df.dropna(inplace=True)
    return df

features = ['return', 'volatility', 'rsi', 'sma_ratio', 'momentum']

# Sidebar
st.sidebar.markdown("## SETTINGS")
st.sidebar.markdown("---")
start_year = st.sidebar.selectbox("Start Year", list(range(2010, 2025)), index=0)
end_year   = st.sidebar.selectbox("End Year",   list(range(2010, 2025)), index=14)
st.sidebar.markdown("---")
st.sidebar.markdown("**Market Regime Detector**")
st.sidebar.markdown("Model: KMeans + Random Forest")
st.sidebar.markdown("Accuracy: **91%** | F1: **0.87**")
st.sidebar.markdown("---")
st.sidebar.markdown("Built by **Vedant**")

if start_year >= end_year:
    st.sidebar.error("Start year must be before end year")
    st.stop()

with st.spinner("Fetching NIFTY50 data..."):
    try:
        df_full = fetch_and_build()
    except Exception as e:
        st.error(f"Data fetch failed: {e}")
        st.stop()

if df_full is None or len(df_full) == 0:
    st.error("Could not fetch data. Please refresh the page.")
    st.stop()

# Filter to selected range
start_dt = pd.Timestamp(f"{start_year}-01-01")
end_dt   = pd.Timestamp(f"{end_year}-12-31")
df = df_full[(df_full.index >= start_dt) & (df_full.index <= end_dt)].copy()

if len(df) < 30:
    st.error(f"Not enough data ({len(df)} rows). Select a wider range.")
    st.stop()

# Predict
df['regime']     = pipeline.predict(df[features])
proba            = pipeline.predict_proba(df[features])
df['confidence'] = proba.max(axis=1) * 100

current_regime = pipeline.predict(df[features].iloc[-1:])[0]
confidence     = pipeline.predict_proba(df[features].iloc[-1:])[0].max() * 100
prev_regime    = df['regime'].iloc[-6] if len(df) > 6 else current_regime
regime_changed = prev_regime != current_regime
last_20        = df['regime'].iloc[-20:].values
flips          = sum(1 for i in range(1, len(last_20)) if last_20[i] != last_20[i-1])

# Header
st.markdown("# MARKET REGIME DETECTOR")
st.markdown("*Bull/Bear classification using KMeans + Random Forest on NIFTY50*")
st.markdown("---")

# Top metrics
col1, col2, col3, col4 = st.columns([2,1,1,1])

with col1:
    if current_regime == 'Bull':
        st.markdown(f"""<div class='bull-box'>
            <div style='font-size:2.5rem'>🟢</div>
            <div style='font-size:2rem; font-weight:800; color:#00ff00'>BULL MARKET</div>
            <div style='color:#aaa'>Confidence: {confidence:.1f}%</div>
        </div>""", unsafe_allow_html=True)
    else:
        st.markdown(f"""<div class='bear-box'>
            <div style='font-size:2.5rem'>🔴</div>
            <div style='font-size:2rem; font-weight:800; color:#ff4444'>BEAR MARKET</div>
            <div style='color:#aaa'>Confidence: {confidence:.1f}%</div>
        </div>""", unsafe_allow_html=True)

with col2:
    close  = float(df['Close'].iloc[-1])
    prev   = float(df['Close'].iloc[-2])
    chg    = ((close - prev) / prev) * 100
    color  = "#00ff00" if chg > 0 else "#ff4444"
    arrow  = "▲" if chg > 0 else "▼"
    st.markdown(f"""<div class='metric-card'>
        <div style='color:#888; font-size:0.75rem'>NIFTY CLOSE</div>
        <div style='color:#e0e0e0; font-size:1.4rem; font-weight:700'>₹{close:,.0f}</div>
        <div style='color:{color}'>{arrow} {abs(chg):.2f}%</div>
    </div>""", unsafe_allow_html=True)

with col3:
    rsi   = float(df['rsi'].iloc[-1])
    rc    = "#ff4444" if rsi > 70 else "#00ff00" if rsi < 30 else "#ffaa00"
    rl    = "OVERBOUGHT" if rsi > 70 else "OVERSOLD" if rsi < 30 else "NEUTRAL"
    st.markdown(f"""<div class='metric-card'>
        <div style='color:#888; font-size:0.75rem'>RSI (14)</div>
        <div style='color:#e0e0e0; font-size:1.4rem; font-weight:700'>{rsi:.1f}</div>
        <div style='color:{rc}; font-size:0.75rem'>{rl}</div>
    </div>""", unsafe_allow_html=True)

with col4:
    vol   = float(df['volatility'].iloc[-1]) * 100
    vc    = "#ff4444" if vol > 1.5 else "#00ff00" if vol < 0.8 else "#ffaa00"
    vl    = "HIGH RISK" if vol > 1.5 else "LOW RISK" if vol < 0.8 else "MODERATE"
    st.markdown(f"""<div class='metric-card'>
        <div style='color:#888; font-size:0.75rem'>VOLATILITY</div>
        <div style='color:#e0e0e0; font-size:1.4rem; font-weight:700'>{vol:.2f}%</div>
        <div style='color:{vc}; font-size:0.75rem'>{vl}</div>
    </div>""", unsafe_allow_html=True)

st.markdown("---")

# Alerts
if regime_changed:
    st.markdown(f"""<div class='alert-box'>
        🚨 <b>REGIME TRANSITION</b> — Shifted from <b>{prev_regime}</b> to <b>{current_regime}</b>
    </div>""", unsafe_allow_html=True)
elif flips >= 3:
    st.markdown(f"""<div class='alert-box'>
        ⚠️ <b>TRANSITION RISK</b> — {flips} regime flips in last 20 days
    </div>""", unsafe_allow_html=True)

# Timeline chart
st.markdown("## REGIME TIMELINE")
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14,8),
                                gridspec_kw={'height_ratios':[3,1]},
                                facecolor='#0a0a0a')
for regime, color in [('Bull','#00ff00'),('Bear','#ff4444'),('Sideways','#ffaa00')]:
    mask = df['regime'] == regime
    if mask.any():
        ax1.scatter(df.index[mask], df['Close'][mask], c=color, s=3, alpha=0.8, label=regime)
for ax in [ax1, ax2]:
    ax.set_facecolor('#0a0a0a')
    ax.tick_params(colors='#888', labelsize=8)
    ax.grid(True, alpha=0.1, color='#333')
    for sp in ax.spines.values(): sp.set_color('#333')
ax1.set_ylabel('Price', color='#e0e0e0')
ax1.set_title(f'NIFTY50 Regimes {start_year}–{end_year}', color='#ff6600')
ax1.legend(facecolor='#1a1a1a', labelcolor='white', fontsize=9)
ax2.fill_between(df.index, df['confidence'], alpha=0.6, color='#ff6600')
ax2.set_ylabel('Confidence %', color='#e0e0e0', fontsize=8)
ax2.set_ylim(0,100)
plt.tight_layout()
st.pyplot(fig)

st.markdown("---")

# Backtest
st.markdown("## BACKTEST — ₹1,00,000 INVESTED")
st.markdown("*Invest during Bull. Cash during Bear.*")

initial = 100000
df['sr'] = np.where(df['regime']=='Bull', df['return'], 0)
df['bh'] = df['return']
df['se'] = initial * np.exp(df['sr'].cumsum())
df['be'] = initial * np.exp(df['bh'].cumsum())

fs = float(df['se'].iloc[-1])
fb = float(df['be'].iloc[-1])
gs = ((fs - initial)/initial)*100
gb = ((fb - initial)/initial)*100
op = gs - gb

b1,b2,b3,b4 = st.columns(4)
with b1:
    c = "#00ff00" if fs > initial else "#ff4444"
    st.markdown(f"""<div class='metric-card'>
        <div style='color:#888; font-size:0.75rem'>REGIME STRATEGY</div>
        <div style='color:{c}; font-size:1.3rem; font-weight:700'>₹{fs:,.0f}</div>
        <div style='color:{c}'>{gs:+.1f}%</div>
    </div>""", unsafe_allow_html=True)
with b2:
    c = "#00ff00" if fb > initial else "#ff4444"
    st.markdown(f"""<div class='metric-card'>
        <div style='color:#888; font-size:0.75rem'>BUY & HOLD</div>
        <div style='color:{c}; font-size:1.3rem; font-weight:700'>₹{fb:,.0f}</div>
        <div style='color:{c}'>{gb:+.1f}%</div>
    </div>""", unsafe_allow_html=True)
with b3:
    c = "#00ff00" if op > 0 else "#ff4444"
    st.markdown(f"""<div class='metric-card'>
        <div style='color:#888; font-size:0.75rem'>OUTPERFORMANCE</div>
        <div style='color:{c}; font-size:1.3rem; font-weight:700'>{op:+.1f}%</div>
        <div style='color:#888; font-size:0.75rem'>vs Buy & Hold</div>
    </div>""", unsafe_allow_html=True)
with b4:
    bd = (df['regime']=='Bull').sum()
    bp = bd/len(df)*100
    st.markdown(f"""<div class='metric-card'>
        <div style='color:#888; font-size:0.75rem'>BULL DAYS</div>
        <div style='color:#00ff00; font-size:1.3rem; font-weight:700'>{bd:,}</div>
        <div style='color:#888; font-size:0.75rem'>{bp:.0f}% of period</div>
    </div>""", unsafe_allow_html=True)

fig2, ax = plt.subplots(figsize=(14,4), facecolor='#0a0a0a')
ax.plot(df.index, df['se'], color='#00ff00', linewidth=1.5, label='Regime Strategy')
ax.plot(df.index, df['be'], color='#ff6600', linewidth=1.5, label='Buy & Hold', alpha=0.7)
ax.axhline(y=initial, color='#555', linestyle='--', linewidth=0.8)
ax.set_facecolor('#0a0a0a')
ax.set_ylabel('Portfolio (₹)', color='#e0e0e0')
ax.tick_params(colors='#888', labelsize=8)
ax.legend(facecolor='#1a1a1a', labelcolor='white', fontsize=9)
ax.set_title('Equity Curve', color='#ff6600')
ax.grid(True, alpha=0.1, color='#333')
for sp in ax.spines.values(): sp.set_color('#333')
plt.tight_layout()
st.pyplot(fig2)

st.markdown("---")

# Feature importance + signals
st.markdown("## WHAT DRIVES THE PREDICTION?")
c1, c2 = st.columns(2)
with c1:
    imp = pipeline.named_steps['model'].feature_importances_
    si  = np.argsort(imp)
    fig3, ax = plt.subplots(figsize=(6,4), facecolor='#0a0a0a')
    ax.barh([features[i] for i in si], [imp[i] for i in si], color='#ff6600', alpha=0.8)
    ax.set_facecolor('#0a0a0a')
    ax.set_xlabel('Importance', color='#e0e0e0')
    ax.tick_params(colors='#888', labelsize=8)
    ax.set_title('Feature Importances', color='#ff6600')
    ax.grid(True, alpha=0.1, color='#333', axis='x')
    for sp in ax.spines.values(): sp.set_color('#333')
    plt.tight_layout()
    st.pyplot(fig3)

with c2:
    st.markdown("### CURRENT SIGNALS")
    lr = df[features].iloc[-1]
    sdf = pd.DataFrame({
        'Feature': ['Return','Volatility','RSI','SMA Ratio','Momentum'],
        'Value':   [f"{lr['return']*100:.3f}%", f"{lr['volatility']*100:.3f}%",
                    f"{lr['rsi']:.1f}", f"{lr['sma_ratio']:.4f}", f"{lr['momentum']*100:.2f}%"],
        'Signal':  [
            '🔴 Neg' if lr['return']    < 0     else '🟢 Pos',
            '🔴 High' if lr['volatility']>0.015  else '🟢 Low',
            '🔴 Overbought' if lr['rsi']>70 else '🟢 Oversold' if lr['rsi']<30 else '🟡 Neutral',
            '🟢 Uptrend' if lr['sma_ratio']>1   else '🔴 Downtrend',
            '🔴 Neg' if lr['momentum']  < 0     else '🟢 Pos',
        ]
    })
    st.dataframe(sdf, use_container_width=True, hide_index=True)

st.markdown("---")
st.markdown("## RECENT DATA")
disp = df[['Close','rsi','volatility','sma_ratio','regime','confidence']].tail(15).copy()
disp['volatility'] = (disp['volatility']*100).round(3)
disp['confidence'] = disp['confidence'].round(1)
disp.index = disp.index.strftime('%Y-%m-%d')
st.dataframe(disp, use_container_width=True)

st.markdown("---")
st.markdown("""<div style='text-align:center; color:#555; font-size:0.75rem;'>
Market Regime Detector | Vedant | KMeans + Random Forest | Accuracy 91% | F1 0.87 | Not financial advice
</div>""", unsafe_allow_html=True)
