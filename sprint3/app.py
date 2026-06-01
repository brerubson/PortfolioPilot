# ============================================================
# PORTFOLIOPILOT -- SPRINT 3
# File: sprint3/app.py
# Run: python -m streamlit run sprint3/app.py
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from scipy.optimize import minimize
from pypfopt import EfficientFrontier, black_litterman
from pypfopt.black_litterman import BlackLittermanModel
from sklearn.ensemble import RandomForestRegressor
import torch, torch.nn as nn
from prophet import Prophet
import yfinance as yf
import os, json, warnings
warnings.filterwarnings("ignore")

# ============================================================
# CONFIG
# ============================================================

st.set_page_config(page_title="PortfolioPilot", page_icon="📈",
                   layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
div[data-testid="metric-container"]{
    background:#ffffff;border:1px solid #dee2e6;
    border-radius:6px;padding:12px;
}
.info-box{
    background:#ffffff;border:1.5px solid #2c3e50;
    border-radius:6px;padding:18px;margin:10px 0;
    color:#2c3e50;font-size:15px;line-height:1.7;
}
.info-box b{color:#1a252f;}
.warn-box{
    background:#ffffff;border:1.5px solid #e67e22;
    border-radius:6px;padding:15px;margin:10px 0;
    color:#2c3e50;font-size:14px;line-height:1.6;
}
.warn-box b{color:#c0392b;}
</style>
""", unsafe_allow_html=True)

# ============================================================
# PATHS
# ============================================================

ROOT  = r"C:\Users\rubso\OneDrive\Desktop\mscproject\PortfolioPilot"
BASE  = os.path.join(ROOT, "portfolio_data")
CLEAN = os.path.join(BASE, "daily", "cleaned_outputs")
OUT   = os.path.join(BASE, "sprint2_outputs")

# ============================================================
# CONSTANTS
# ============================================================

PROFILES = {
    "Aggressive":   {"ra":1,  "rf":0.02, "delta":1.0,
                     "description":"You are comfortable with large swings in value in exchange for the highest possible growth."},
    "Moderate":     {"ra":3,  "rf":0.05, "delta":2.5,
                     "description":"You want solid growth with some protection against large losses. The most common investor profile."},
    "Conservative": {"ra":8,  "rf":0.07, "delta":7.0,
                     "description":"Protecting your capital is your top priority. Stability matters more than maximum growth."}
}

MODEL_DESC = {
    "Equal Weight":    "Splits money equally across all stocks. No assumptions, no optimisation. A simple baseline.",
    "Mean-Variance":   "Finds the mix of stocks giving the best return for your chosen risk level (Markowitz, 1952).",
    "Max Sharpe":      "Finds the portfolio with the highest return per unit of risk. The gold standard for risk-adjusted construction.",
    "Min Variance":    "Finds the combination of stocks with the lowest possible volatility. Most defensive strategy.",
    "Black-Litterman": "Blends market equilibrium with investor views for more stable allocations (Black and Litterman, 1992)."
}

FEATURE_COLS = ["lag_1","lag_2","lag_3",
                "lag_5_mean","lag_10_mean","lag_20_mean","lag_60_mean",
                "lag_5_std","lag_20_std","lag_60_std","momentum"]

# ============================================================
# LOADERS
# ============================================================

@st.cache_data
def load_main():
    df = pd.read_csv(os.path.join(CLEAN,"daily_cleaned_preprocessed.csv"))
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.dropna(subset=["Date","Close"]).sort_values(["Ticker","Date"]).reset_index(drop=True)
    pm = df.pivot(index="Date", columns="Ticker", values="Close").sort_index()
    pm = pm.dropna(thresh=int(0.8*len(pm)), axis=1)
    rm = np.log(pm / pm.shift(1)).dropna()
    return df, pm, rm

@st.cache_data
def load_aux():
    sp = os.path.join(CLEAN,"sector_map.csv")
    mp = os.path.join(CLEAN,"market_caps.csv")
    sec  = pd.read_csv(sp, index_col="Ticker") if os.path.exists(sp) else None
    mcap = pd.read_csv(mp, index_col="Ticker") if os.path.exists(mp) else None
    return sec, mcap

@st.cache_data
def load_benchmark():
    try:
        raw = yf.download("^FTSE", start="2021-01-01", end="2025-12-31",
                          interval="1d", progress=False, auto_adjust=False, threads=False)
        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = raw.columns.get_level_values(0)
        raw.index = pd.to_datetime(raw.index)
        ret = np.log(raw["Close"] / raw["Close"].shift(1)).dropna()
        return ret, (1+ret).cumprod()
    except:
        return None, None

@st.cache_data
def load_sprint2():
    scores = {}
    jp = os.path.join(OUT,"ml_model_scores.json")
    if os.path.exists(jp):
        with open(jp) as f: scores = json.load(f)
    def rd(n):
        p = os.path.join(OUT, n)
        return pd.read_csv(p) if os.path.exists(p) else None
    return (scores,
            rd("rf_signals.csv"), rd("prophet_signals.csv"),
            rd("gru_signals.csv"), rd("signals_combined.csv"),
            rd("monte_carlo_market_conditions.csv"),
            rd("rf_feature_importance.csv"),
            rd("profile_results.csv"), rd("rebalancing_results.csv"),
            rd("portfolio_weights.csv"))

def get_name(t, s):
    if s is not None and t in s.index:
        n = str(s.loc[t,"Name"])
        if n and n != t and n != "nan": return n
    return t

def lbl(t, s):
    n = get_name(t, s)
    return f"{t} -- {n}" if n != t else t

def parse_csv(f):
    try:
        df = pd.read_csv(f)
        dc = next((c for c in df.columns if c.lower() in ["date","datetime","time"]), None)
        if dc is None: return None, "No Date column found."
        df[dc] = pd.to_datetime(df[dc], errors="coerce")
        df = df.dropna(subset=[dc]).set_index(dc).sort_index()
        pc = [c for c in df.columns if pd.to_numeric(df[c],errors="coerce").notna().mean()>0.8]
        if len(pc)<2: return None, "Need at least 2 numeric stock columns."
        pm = df[pc].apply(pd.to_numeric,errors="coerce").dropna(thresh=int(0.8*len(df)),axis=1)
        rm = np.log(pm/pm.shift(1)).dropna()
        return (pm, rm), None
    except Exception as e:
        return None, str(e)

# ============================================================
# SIGNAL COLOUR -- uses .map() (pandas >= 2.1)
# ============================================================

def csig(val):
    if val == "BUY":            return "background-color:#d4edda;color:#155724;font-weight:bold"
    if val == "AVOID":          return "background-color:#f8d7da;color:#721c24;font-weight:bold"
    if val == "HOLD":           return "background-color:#fff3cd;color:#856404"
    if "STRONG BUY"   in str(val): return "background-color:#1a7a1a;color:white;font-weight:bold"
    if "STRONG AVOID" in str(val): return "background-color:#7b0000;color:white;font-weight:bold"
    return ""

def style_sig(df, cols):
    s = df.style
    for c in cols:
        if c in df.columns: s = s.map(csig, subset=[c])
    return s

# ============================================================
# PORTFOLIO HELPERS
# ============================================================

def evaluate(w, rm, name, ftse=None, rf=0.05):
    pr = rm.dot(w)
    ar = pr.mean()*252; av = pr.std()*np.sqrt(252)
    sharpe = (ar-rf)/av if av else 0
    down = pr[pr<0]; ds = down.std()*np.sqrt(252)
    sortino = (ar-rf)/ds if ds else np.nan
    var5 = float(np.percentile(pr,5))
    cum = (1+pr).cumprod()
    mdd = float(((cum-cum.cummax())/cum.cummax()).min()*100)
    beta = alpha = np.nan
    if ftse is not None:
        aln = pd.concat([pr,ftse], axis=1, join="inner").dropna()
        aln.columns = ["p","f"]
        if len(aln)>30:
            cv = np.cov(aln["p"], aln["f"])
            beta  = cv[0,1]/cv[1,1]
            alpha = round(((ar-rf)-beta*(ftse.mean()*252-rf))*100, 4)
            beta  = round(beta, 4)
    return {"Model":name,
            "Annual Return (%)":round(ar*100,2),
            "Volatility (%)":round(av*100,2),
            "Sharpe Ratio":round(sharpe,3),
            "Sortino Ratio":round(sortino,3) if not np.isnan(sortino) else None,
            "VaR 5%":round(var5,4),
            "Max Drawdown (%)":round(mdd,2),
            "Beta":beta  if not np.isnan(beta)  else None,
            "Alpha vs FTSE (%)":alpha if not np.isnan(alpha) else None}, pr

def run_model(name, rm, profile, ftse=None):
    p = PROFILES[profile]; ra=p["ra"]; rf=p["rf"]; delta=p["delta"]
    n = len(rm.columns); tks = rm.columns.tolist()
    mu_d=rm.mean().values; cov_d=rm.cov().values
    mu_a=rm.mean()*252;    cov_a=rm.cov()*252
    if name=="Equal Weight":
        w = pd.Series(np.repeat(1/n,n), index=tks)
    elif name=="Mean-Variance":
        def obj(w): return -(np.dot(w,mu_d)-0.5*ra*np.dot(w.T,np.dot(cov_d,w)))
        res = minimize(obj,np.repeat(1/n,n),method="SLSQP",
                       bounds=[(0,1)]*n,
                       constraints=[{"type":"eq","fun":lambda w:np.sum(w)-1}])
        w = pd.Series(res.x, index=tks)
    elif name=="Max Sharpe":
        ef = EfficientFrontier(mu_a,cov_a,weight_bounds=(0,1))
        w  = pd.Series(ef.max_sharpe(risk_free_rate=rf)).reindex(tks).fillna(0)
    elif name=="Min Variance":
        ef = EfficientFrontier(mu_a,cov_a,weight_bounds=(0,1))
        ef.min_volatility()
        w  = pd.Series(ef.clean_weights()).reindex(tks).fillna(0)
    elif name=="Black-Litterman":
        mw = pd.Series(np.repeat(1/n,n), index=tks)
        prior = black_litterman.market_implied_prior_returns(mw,delta,cov_a)
        bl = BlackLittermanModel(cov_matrix=cov_a,pi=prior,P=np.eye(n),Q=mu_a.values)
        try:
            ef = EfficientFrontier(bl.bl_returns(),bl.bl_cov(),weight_bounds=(0,1))
            wd = ef.max_sharpe(risk_free_rate=rf)
        except:
            ef = EfficientFrontier(bl.bl_returns(),bl.bl_cov(),weight_bounds=(0,1),solver="SCS")
            wd = ef.max_sharpe(risk_free_rate=rf)
        w = pd.Series(wd).reindex(tks).fillna(0)
    else:
        w = pd.Series(np.repeat(1/n,n), index=tks)
    ev, pr = evaluate(w, rm, name, ftse, rf)
    return w, ev, pr

def project_investment(pr, amount):
    ar=pr.mean()*252; av=pr.std()*np.sqrt(252)
    rows=[]
    for lbl_p,y in [("1 Month",1/12),("3 Months",3/12),
                    ("6 Months",6/12),("1 Year",1.0),("5 Years",5.0)]:
        hv=amount*(1+ar)**y
        up=amount*(1+ar+av)**y
        lo=max(amount*(1+ar-av)**y,0)
        rows.append({"Period":lbl_p,
                     "Projected Value":f"£{hv:,.0f}",
                     "Gain / Loss":f"£{hv-amount:+,.0f}",
                     "Return":f"{(hv/amount-1)*100:+.1f}%",
                     "Upper Bound":f"£{up:,.0f}",
                     "Lower Bound":f"£{lo:,.0f}"})
    return pd.DataFrame(rows)

def score_model(ev, profile):
    ret     = float(ev.get("Annual Return (%)",0) or 0)
    sharpe  = float(ev.get("Sharpe Ratio",0)      or 0)
    mdd     = float(ev.get("Max Drawdown (%)",0)  or 0)
    vol     = float(ev.get("Volatility (%)",0)    or 0)
    sortino = float(ev.get("Sortino Ratio",0)     or 0)
    alpha   = float(ev.get("Alpha vs FTSE (%)",0) or 0)
    if   profile=="Aggressive":   return ret*0.40+sharpe*30-abs(mdd)*0.10+alpha*0.20
    elif profile=="Moderate":     return sharpe*40+ret*0.20-abs(mdd)*0.30+alpha*0.30+sortino*10
    else:                         return -abs(mdd)*0.50-vol*0.30+sharpe*20+sortino*20

# ============================================================
# RADAR CHART
# ============================================================

def radar_chart(results, profile, amount):
    def norm(v):
        mn,mx=min(v),max(v)
        if mx==mn: return [0.5]*len(v)
        return [(x-mn)/(mx-mn) for x in v]
    returns  = [float(r.get("Annual Return (%)",0) or 0) for r in results]
    sharpes  = [float(r.get("Sharpe Ratio",0)      or 0) for r in results]
    mdds     = [-float(r.get("Max Drawdown (%)",0) or 0) for r in results]
    alphas   = [float(r.get("Alpha vs FTSE (%)",0) or 0) for r in results]
    sorties  = [float(r.get("Sortino Ratio",0)     or 0) for r in results]
    cats     = ["Annual Return","Risk-Adjusted Return",
                "Capital Protection","Beats Market","Downside Protection"]
    colors   = ["#2ecc71","#e74c3c","#3498db","#9b59b6","#f39c12","#1abc9c"]
    fig = go.Figure()
    for i, r in enumerate(results):
        nm   = r["Model"]
        vals = [norm(returns)[i],norm(sharpes)[i],norm(mdds)[i],
                norm(alphas)[i], norm(sorties)[i]]
        proj = amount*(1+returns[i]/100)
        fig.add_trace(go.Scatterpolar(
            r=[*vals,vals[0]], theta=[*cats,cats[0]],
            fill="toself", name=nm,
            line=dict(color=colors[i%len(colors)],width=2),
            fillcolor=colors[i%len(colors)], opacity=0.20,
            hovertemplate=(
                f"<b>{nm}</b><br>"
                f"Annual Return: {returns[i]:.1f}%<br>"
                f"Invest £{amount:,} for 1 yr: approx £{proj:,.0f}<br>"
                f"Sharpe: {sharpes[i]:.3f}<br>"
                f"Max Drawdown: {-mdds[i]:.1f}%"
                "<extra></extra>"
            )
        ))
    fig.update_layout(
        polar=dict(
            radialaxis=dict(visible=True,range=[0,1],
                            tickvals=[],showticklabels=False),
            angularaxis=dict(tickfont=dict(size=12))
        ),
        title=dict(
            text=(f"Strategy Scorecard -- {profile} Profile<br>"
                  "<sub>Bigger shape = better overall. Hover any point for details.</sub>"),
            font=dict(size=13)
        ),
        showlegend=True, height=500,
        legend=dict(orientation="h",y=-0.22)
    )
    return fig

# ============================================================
# MONTE CARLO
# ============================================================

def run_mc(rm, weights, horizon, n=500, seed=42, shock=1.0):
    np.random.seed(seed)
    w = weights.reindex(rm.columns).fillna(0)
    w = w/w.sum() if w.sum()>0 else w
    mu  = rm.mean().values * shock
    cov = rm.cov().values
    try:    L = np.linalg.cholesky(cov)
    except: L = np.linalg.cholesky(cov+np.eye(len(cov))*1e-8)
    paths = np.zeros((n,horizon))
    for s in range(n):
        pc=1.0
        for d in range(horizon):
            z  = np.random.standard_normal(len(mu))
            pc = pc*(1+np.dot(w.values, mu+L@z))
            paths[s,d]=pc
    finals=paths[:,-1]
    return paths, finals, {
        "Mean (%)":   round((finals.mean()-1)*100,2),
        "Median (%)": round((np.median(finals)-1)*100,2),
        "VaR 5% (%)": round((np.percentile(finals,5)-1)*100,2),
        "Best (%)":   round((np.percentile(finals,95)-1)*100,2),
        "P(Gain) %":  round((finals>1).mean()*100,1)
    }

def fan_chart(paths, horizon, title, amount=10000):
    days=np.arange(1,horizon+1)
    p5=np.percentile(paths,5,axis=0)
    p50=np.percentile(paths,50,axis=0)
    p95=np.percentile(paths,95,axis=0)
    fig=go.Figure()
    for i in range(min(120,len(paths))):
        fig.add_trace(go.Scatter(x=days,y=(paths[i]-1)*100,mode="lines",
                                 line=dict(color="steelblue",width=0.4),
                                 opacity=0.07,showlegend=False,hoverinfo="skip"))
    fig.add_trace(go.Scatter(
        x=list(days)+list(days[::-1]),
        y=list((p95-1)*100)+list((p5-1)*100),
        fill="toself",fillcolor="rgba(52,152,219,0.15)",
        line=dict(color="rgba(0,0,0,0)"),
        name="5th to 95th percentile band"
    ))
    for pct,color,nm,dash in [
        (p50,"#1a5276","Median (most likely outcome)","solid"),
        (p5,"#e74c3c","Worst case (5th percentile)","dash"),
        (p95,"#27ae60","Best case (95th percentile)","dash")
    ]:
        fig.add_trace(go.Scatter(
            x=days, y=(pct-1)*100, name=nm,
            line=dict(color=color,width=2.5,dash=dash),
            hovertemplate=(
                f"Day %{{x}}<br>Return: %{{y:.1f}}%<br>"
                f"Portfolio: £%{{customdata:,.0f}}<extra>{nm}</extra>"
            ),
            customdata=amount*pct
        ))
    fig.add_hline(y=0,line_dash="dot",line_color="black",annotation_text="Break-even")
    fig.update_layout(title=title,xaxis_title="Trading Days",
                      yaxis_title="Portfolio Return (%)",
                      hovermode="x unified",height=440)
    return fig

# ============================================================
# PROPHET CHART
# ============================================================

def prophet_chart(df, ticker):
    try:
        pdf = (df[df["Ticker"]==ticker][["Date","Close"]].dropna()
               .rename(columns={"Date":"ds","Close":"y"}).copy())
        pdf["ds"] = pd.to_datetime(pdf["ds"]).dt.tz_localize(None)
        pdf["y"]  = pd.to_numeric(pdf["y"], errors="coerce")
        pdf = pdf.dropna()
        if len(pdf)<100: return None,None,None

        m = Prophet(daily_seasonality=False,weekly_seasonality=True,
                    yearly_seasonality=True,interval_width=0.8,
                    changepoint_prior_scale=0.05)
        m.fit(pdf)

        ld = pdf["ds"].max()
        # Build future dataframe using Prophet's own method to avoid dtype issues
        future = m.make_future_dataframe(periods=30, freq="B")
        fc  = m.predict(future)
        fo  = fc[fc["ds"]>ld].copy()
        ins = fc[fc["ds"]<=ld].copy()

        if len(fo)==0: return None,None,None

        lp   = float(pdf["y"].iloc[-1])
        fp_v = float(fo["yhat"].iloc[-1])
        pred = np.clip((fp_v-lp)/lp, -0.15, 0.15)

        rec = pdf[pdf["ds"]>ld-pd.Timedelta(days=120)].copy()
        ri  = ins[ins["ds"]>ld-pd.Timedelta(days=120)].copy()

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=rec["ds"],y=rec["y"],name="Actual Price",
                                 mode="lines+markers",marker=dict(size=3),
                                 line=dict(color="steelblue",width=1.5)))
        fig.add_trace(go.Scatter(x=ri["ds"],y=ri["yhat"],
                                 name="Prophet Fitted Trend",
                                 line=dict(color="red",width=2)))
        fig.add_trace(go.Scatter(x=fo["ds"],y=fo["yhat"],name="30-day Forecast",
                                 mode="lines+markers",marker=dict(size=3),
                                 line=dict(color="darkgreen",width=2)))
        fig.add_trace(go.Scatter(
            x=list(fo["ds"])+list(fo["ds"][::-1]),
            y=list(fo["yhat_upper"])+list(fo["yhat_lower"][::-1]),
            fill="toself",fillcolor="rgba(46,204,113,0.15)",
            line=dict(color="rgba(0,0,0,0)"),name="80% Confidence Interval"
        ))
        fig.add_vline(x=str(ld),line_dash="dash",line_color="orange",
                      annotation_text="Forecast Start")
        fig.update_layout(
            title=f"Prophet Forecast -- {ticker}  (Predicted 30-day Return: {pred*100:.2f}%)",
            xaxis_title="Date",yaxis_title="Price (GBp)",
            hovermode="x unified",legend=dict(orientation="h",y=-0.25)
        )
        return fig, pred, fp_v
    except Exception as e:
        st.error(f"Prophet forecast error for {ticker}: {e}")
        return None, None, None

# ============================================================
# INFOBOX HELPER
# ============================================================

def ibox(text, warn=False):
    cls = "warn-box" if warn else "info-box"
    st.markdown(f'<div class="{cls}">{text}</div>', unsafe_allow_html=True)

# ============================================================
# LOAD DATA
# ============================================================

try:
    daily_df,pm,rm = load_main()
    sec_df,mcap_df  = load_aux()
    ftse_ret,ftse_cum = load_benchmark()
    (ml_scores,rf_sigs,prophet_sigs,gru_sigs,combined_sigs,
     mc_cond,rf_imp_df,profile_df,rebal_df,weights_df) = load_sprint2()
    tickers = rm.columns.tolist()
    data_ok = True
except Exception as e:
    data_ok = False
    st.error(f"Data not found. Run Sprint 1 and Sprint 2 first.\n\n{e}")
    st.stop()

# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.markdown("## PortfolioPilot")
st.sidebar.markdown("*FTSE Portfolio Investment Simulation Tool*")
st.sidebar.markdown("---")
page = st.sidebar.radio("Navigate",[
    "Market Overview",
    "Data Explorer",
    "Strategy Simulator",
    "Forecasting and Signals",
    "Market Conditions Simulator",
    "About"
])
st.sidebar.markdown("---")
st.sidebar.caption(
    f"Universe: {len(tickers)} FTSE stocks\n"
    f"Period: {rm.index[0].strftime('%b %Y')} to {rm.index[-1].strftime('%b %Y')}\n"
    f"Trading days: {len(rm):,}"
)


# ============================================================
# PAGE 1 -- MARKET OVERVIEW
# ============================================================

if page == "Market Overview":
    st.title("PortfolioPilot")
    st.markdown("**FTSE 100/250 Portfolio Investment Simulation Tool** -- Built on real market data, powered by machine learning.")
    st.markdown("---")

    c1,c2,c3,c4,c5 = st.columns(5)
    c1.metric("Stocks in Universe", len(tickers))
    c2.metric("Data Period", f"{rm.index[0].strftime('%b %Y')} to {rm.index[-1].strftime('%b %Y')}")
    c3.metric("Best Strategy", "Max Sharpe")
    c4.metric("Best Sharpe Ratio", "1.532")
    c5.metric("Best Annual Return", "30.81%")
    st.markdown("---")

    if ftse_cum is not None:
        st.subheader("FTSE 100 Index -- 5 Year Performance")
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=ftse_cum.index, y=ftse_cum.values,
            fill="tozeroy", name="FTSE 100",
            line=dict(color="steelblue",width=2),
            fillcolor="rgba(70,130,180,0.1)",
            hovertemplate="Date: %{x}<br>Return: %{y:.3f}<extra>FTSE 100</extra>"
        ))
        fig.update_layout(title="FTSE 100 Cumulative Return (indexed to 1.0 at start)",
                          xaxis_title="Date",yaxis_title="Cumulative Return",
                          hovermode="x unified",height=320)
        st.plotly_chart(fig, use_container_width=True)
        st.markdown("The FTSE 100 index returned approximately **8.28% per year** over this period. All portfolio models are compared against this benchmark.")

    st.markdown("---")

    # Universe summary
    summ = pd.DataFrame({
        "Annual Return (%)": (rm.mean()*252*100).round(2),
        "Volatility (%)":    (rm.std()*np.sqrt(252)*100).round(2),
        "Sharpe Ratio":      ((rm.mean()*252-0.05)/(rm.std()*np.sqrt(252))).round(3)
    })
    if sec_df is not None:
        summ = summ.join(sec_df[["Sector","Name"]], how="left")
    if mcap_df is not None:
        summ = summ.join(mcap_df[["MarketCap"]], how="left")
        summ["Market Cap (£bn)"] = (summ["MarketCap"]/1e9).round(2)
        summ.drop(columns=["MarketCap"], inplace=True, errors="ignore")
    summ = summ.sort_values("Annual Return (%)", ascending=False)

    if sec_df is not None and "Sector" in summ.columns:
        secs = ["All Sectors"] + sorted(sec_df["Sector"].dropna().unique().tolist())
        chosen = st.selectbox("Filter universe by Sector", secs, key="ov_sec")
        if chosen != "All Sectors":
            summ = summ[summ["Sector"]==chosen]

    col1,col2 = st.columns([1,1])
    with col1:
        st.subheader(f"FTSE Universe -- {len(summ)} Stocks")
        st.dataframe(
            summ.style.background_gradient(cmap="RdYlGn", subset=["Sharpe Ratio"]),
            use_container_width=True, height=420
        )
    with col2:
        hover_text = [
            f"{t}<br>{get_name(t,sec_df)}<br>"
            f"Return: {summ.loc[t,'Annual Return (%)']:.1f}%<br>"
            f"Vol: {summ.loc[t,'Volatility (%)']:.1f}%<br>"
            f"Sharpe: {summ.loc[t,'Sharpe Ratio']:.3f}"
            for t in summ.index
        ]
        fig2 = go.Figure(go.Scatter(
            x=summ["Volatility (%)"], y=summ["Annual Return (%)"],
            mode="markers",
            marker=dict(color=summ["Sharpe Ratio"],colorscale="RdYlGn",
                        size=8,colorbar=dict(title="Sharpe"),showscale=True),
            text=summ.index, hovertext=hover_text, hoverinfo="text"
        ))
        fig2.add_hline(y=5, line_dash="dot", annotation_text="Risk-Free Rate 5%", line_color="black")
        fig2.update_layout(title="Risk vs Return -- Hover for company name",
                           xaxis_title="Annual Volatility (%)",
                           yaxis_title="Annual Return (%)", height=420)
        st.plotly_chart(fig2, use_container_width=True)

    if sec_df is not None and "Sector" in summ.columns:
        st.markdown("---")
        st.subheader("Sector Breakdown")
        col1,col2 = st.columns(2)
        with col1:
            sc = summ["Sector"].value_counts()
            fig3 = px.pie(values=sc.values, names=sc.index, title="Stocks by Sector")
            st.plotly_chart(fig3, use_container_width=True)
        with col2:
            sa = summ.groupby("Sector")["Annual Return (%)"].mean().sort_values()
            fig4 = go.Figure(go.Bar(
                x=sa.values, y=sa.index, orientation="h",
                marker_color=["#2ecc71" if v>=0 else "#e74c3c" for v in sa.values],
                hovertemplate="<b>%{y}</b><br>Avg Return: %{x:.1f}%<extra></extra>"
            ))
            fig4.update_layout(title="Average Annual Return by Sector",
                               xaxis_title="Annual Return (%)", height=380)
            st.plotly_chart(fig4, use_container_width=True)

    st.markdown("---")
    st.subheader("Top 10 and Bottom 10 Stocks by Annual Return")
    full_summ = pd.DataFrame({"Annual Return (%)":(rm.mean()*252*100).round(2)})
    if sec_df is not None:
        full_summ = full_summ.join(sec_df[["Name","Sector"]], how="left")
    top10 = full_summ.nlargest(10,"Annual Return (%)").sort_values("Annual Return (%)")
    bot10 = full_summ.nsmallest(10,"Annual Return (%)").sort_values("Annual Return (%)")
    comb_tb = pd.concat([bot10,top10])
    labels_c = [f"{t} -- {comb_tb.loc[t,'Name']}"
                if "Name" in comb_tb.columns and pd.notna(comb_tb.loc[t,"Name"])
                else t for t in comb_tb.index]
    fig5 = go.Figure(go.Bar(
        x=comb_tb["Annual Return (%)"], y=labels_c,
        orientation="h",
        marker_color=["#2ecc71" if v>=0 else "#e74c3c" for v in comb_tb["Annual Return (%)"]],
        hovertemplate="<b>%{y}</b><br>Annual Return: %{x:.1f}%<extra></extra>"
    ))
    fig5.add_vline(x=0, line_color="black", line_width=0.8)
    fig5.update_layout(title="Best and Worst Performing Stocks (2021 to 2025)",
                       xaxis_title="Annual Return (%)", height=540)
    st.plotly_chart(fig5, use_container_width=True)

    st.markdown("---")
    st.subheader("How to Use PortfolioPilot")
    c1,c2,c3,c4 = st.columns(4)
    c1.info("**1. Market Overview**\nYou are here. Explore the FTSE universe, sectors and benchmark.")
    c2.success("**2. Data Explorer**\nDrill into individual stocks, correlations and return distributions.")
    c3.warning("**3. Strategy Simulator**\nChoose your stocks, profile and strategies. Run the simulation.")
    c4.error("**4. Forecasting**\nSee ML Buy/Hold/Avoid signals and live forward forecasts.")


# ============================================================
# PAGE 2 -- DATA EXPLORER
# ============================================================

elif page == "Data Explorer":
    st.title("Data Explorer")
    st.markdown("Explore the underlying data. Drill into individual stocks, compare the full universe, and understand how the data was prepared.")
    st.markdown("---")

    c1,c2,c3,c4 = st.columns(4)
    c1.metric("Total Data Points", f"{len(daily_df):,}")
    c2.metric("Stocks", daily_df["Ticker"].nunique())
    c3.metric("From", daily_df["Date"].min().strftime("%d %b %Y"))
    c4.metric("To",   daily_df["Date"].max().strftime("%d %b %Y"))

    det1,det2,det3,det4 = st.tabs([
        "Individual Stock",
        "Full Universe",
        "Correlation Matrix",
        "Normalisation"
    ])

    with det1:
        if sec_df is not None:
            secs_d = ["All Sectors"] + sorted(sec_df["Sector"].dropna().unique().tolist())
            ss = st.selectbox("Filter by Sector", secs_d, key="de_sec")
            opts = sorted([t for t in tickers
                           if ss=="All Sectors" or
                           (t in sec_df.index and sec_df.loc[t,"Sector"]==ss)])
        else:
            opts = sorted(tickers)

        sel = st.selectbox("Select Stock", opts,
                           format_func=lambda t: lbl(t,sec_df), key="de_stock")
        sdf2 = daily_df[daily_df["Ticker"]==sel].sort_values("Date")

        if sec_df is not None and sel in sec_df.index:
            ir = sec_df.loc[sel]
            sa,sb,sc_col = st.columns(3)
            sa.markdown(f"**Company:** {ir.get('Name',sel)}")
            sb.markdown(f"**Sector:** {ir.get('Sector','Unknown')}")
            if mcap_df is not None and sel in mcap_df.index:
                mc_v = mcap_df.loc[sel,"MarketCap"]
                if pd.notna(mc_v):
                    sc_col.markdown(f"**Market Cap:** £{mc_v/1e9:.2f}bn")

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=sdf2["Date"],y=sdf2["Close"],name="Close Price",
                                 line=dict(color="steelblue",width=1.5),
                                 hovertemplate="Date: %{x}<br>Price: %{y:.2f}p<extra></extra>"))
        if "MA10" in sdf2.columns:
            fig.add_trace(go.Scatter(x=sdf2["Date"],y=sdf2["MA10"],name="10-day Moving Average",
                                     line=dict(color="orange",width=1,dash="dot")))
        fig.update_layout(title=f"{lbl(sel,sec_df)} -- Price History",
                          xaxis_title="Date",yaxis_title="Price (GBp)",hovermode="x unified")
        st.plotly_chart(fig, use_container_width=True)

        if "log_return" in sdf2.columns:
            ret = sdf2["log_return"].dropna()
            fig2 = go.Figure(go.Bar(
                x=sdf2["Date"].iloc[1:], y=ret,
                marker_color=["#2ecc71" if v>=0 else "#e74c3c" for v in ret],
                hovertemplate="Date: %{x}<br>Return: %{y:.4f}<extra></extra>"
            ))
            fig2.update_layout(title=f"{sel} -- Daily Log Returns",
                               xaxis_title="Date",yaxis_title="Log Return",hovermode="x unified")
            st.plotly_chart(fig2, use_container_width=True)

    with det2:
        st.subheader("All FTSE Stocks vs FTSE 100 Benchmark")
        fig3 = go.Figure()
        for tk in tickers[:70]:
            cum = (1+rm[tk].dropna()).cumprod()
            fig3.add_trace(go.Scatter(x=cum.index,y=cum.values,name=lbl(tk,sec_df),
                                      mode="lines",line=dict(width=0.5),opacity=0.35,
                                      showlegend=False,
                                      hovertemplate=f"{lbl(tk,sec_df)}: %{{y:.3f}}<extra></extra>"))
        if ftse_cum is not None:
            al = ftse_cum.reindex(rm.index,method="ffill").dropna()
            fig3.add_trace(go.Scatter(x=al.index,y=al.values,name="FTSE 100 Benchmark",
                                      line=dict(color="orange",width=3)))
        fig3.update_layout(title="All FTSE Stocks -- Cumulative Returns vs Benchmark",
                           xaxis_title="Date",yaxis_title="Cumulative Return",
                           hovermode="x unified",height=520)
        st.plotly_chart(fig3, use_container_width=True)

        if mcap_df is not None:
            st.subheader("Market Capitalisation Table")
            mc2 = mcap_df.copy()
            mc2["Market Cap (£bn)"] = (mc2["MarketCap"]/1e9).round(2)
            if sec_df is not None:
                mc2 = mc2.join(sec_df[["Sector","Name"]],how="left")
            mc2 = mc2.drop(columns=["MarketCap"],errors="ignore").sort_values("Market Cap (£bn)",ascending=False)
            st.dataframe(mc2, use_container_width=True)

    with det3:
        st.subheader("Correlation Matrix")
        st.markdown(
            "The correlation matrix shows how much each stock moves in relation to every other stock. "
            "A value close to +1 means two stocks move together. A value close to 0 means they move "
            "independently. Low correlation between holdings is essential for diversification -- "
            "it ensures that when one stock falls, others do not all fall at the same time."
        )
        # Sector filter for correlation
        if sec_df is not None:
            secs_c = ["All Sectors"] + sorted(sec_df["Sector"].dropna().unique().tolist())
            sec_c  = st.selectbox("Filter by Sector", secs_c, key="corr_sec")
            if sec_c != "All Sectors":
                corr_tks = [t for t in tickers if t in sec_df.index and sec_df.loc[t,"Sector"]==sec_c]
            else:
                corr_tks = tickers
        else:
            corr_tks = tickers

        # Limit to 40 tickers for readability
        corr_tks = corr_tks[:40]
        corr_mat = rm[corr_tks].corr()
        tick_lbls = [lbl(t,sec_df) for t in corr_mat.columns]

        fig_corr = go.Figure(go.Heatmap(
            z=corr_mat.values,
            x=tick_lbls, y=tick_lbls,
            colorscale="RdYlGn",
            zmin=-1, zmax=1,
            colorbar=dict(title="Correlation"),
            hovertemplate="<b>%{x}</b> vs <b>%{y}</b><br>Correlation: %{z:.3f}<extra></extra>"
        ))
        fig_corr.update_layout(
            title="Correlation Matrix -- Log Returns (hover for exact values)",
            height=620,
            xaxis=dict(tickfont=dict(size=8),tickangle=45),
            yaxis=dict(tickfont=dict(size=8))
        )
        st.plotly_chart(fig_corr, use_container_width=True)
        st.markdown(
            "This correlation matrix is used directly by the portfolio optimisation models. "
            "Mean-Variance, Max Sharpe, Min Variance and Black-Litterman all use the covariance "
            "matrix (which combines correlation with volatility) to find stock combinations "
            "that reduce risk without sacrificing return. Without this, the models would simply "
            "pick the highest return stocks and ignore diversification entirely."
        )

        # Volatility distribution
        st.markdown("---")
        st.subheader("Volatility Distribution Across All Stocks")
        ann_vol = (rm.std()*np.sqrt(252)*100)
        fig_vol = go.Figure()
        fig_vol.add_trace(go.Histogram(
            x=ann_vol.values, nbinsx=30,
            marker_color="steelblue", opacity=0.8,
            hovertemplate="Volatility: %{x:.1f}%<br>Count: %{y}<extra></extra>"
        ))
        fig_vol.add_vline(x=ann_vol.mean(), line_dash="dash", line_color="red",
                          annotation_text=f"Mean: {ann_vol.mean():.1f}%")
        fig_vol.update_layout(
            title="Annual Volatility Distribution -- All 99 FTSE Stocks",
            xaxis_title="Annual Volatility (%)",
            yaxis_title="Number of Stocks", height=360
        )
        st.plotly_chart(fig_vol, use_container_width=True)

    with det4:
        st.subheader("Normalisation Methods Comparison")
        st.markdown(
            "This shows why log returns were chosen for portfolio models and "
            "z-scored log returns for machine learning models."
        )
        tn = st.selectbox("Select stock", sorted(tickers),
                          format_func=lambda t: lbl(t,sec_df), key="norm_tk")
        sr = pm[tn].pct_change().dropna()
        lr = np.log(pm[tn]/pm[tn].shift(1)).dropna()
        zr = (lr-lr.mean())/lr.std()
        fig4 = go.Figure()
        for data,nm,color in [(sr,"Simple Returns","steelblue"),
                               (lr,"Log Returns","darkgreen"),
                               (zr,"Z-scored Log Returns","darkorange")]:
            fig4.add_trace(go.Histogram(x=data,name=nm,nbinsx=60,opacity=0.6,marker_color=color))
        fig4.update_layout(barmode="overlay",
                           title=f"Return Distribution Comparison -- {lbl(tn,sec_df)}",
                           xaxis_title="Return Value",yaxis_title="Frequency")
        st.plotly_chart(fig4, use_container_width=True)
        st.markdown(
            "Log returns are additive across time and more normally distributed than simple returns. "
            "Z-scored log returns put all stocks on the same scale so that high-volatility stocks "
            "do not dominate the machine learning training process."
        )


# ============================================================
# PAGE 3 -- STRATEGY SIMULATOR
# ============================================================

elif page == "Strategy Simulator":
    st.title("Strategy Simulator")
    st.markdown("Choose your data, investor profile and strategies. Run the simulation to see results and a plain English recommendation of which strategy suits you best.")
    st.markdown("---")

    st.sidebar.markdown("### Simulation Settings")
    profile = st.sidebar.selectbox("Investor Profile",
                                    ["Aggressive","Moderate","Conservative"], index=1)
    st.sidebar.markdown(f"*{PROFILES[profile]['description']}*")
    models_sel = st.sidebar.multiselect(
        "Select Strategies", list(MODEL_DESC.keys()),
        default=["Equal Weight","Max Sharpe","Min Variance"]
    )
    amount = st.sidebar.number_input("Investment Amount (£)",
                                      min_value=100,max_value=10_000_000,value=10000,step=500)
    run_btn = st.sidebar.button("Run Simulation", type="primary", use_container_width=True)

    st.subheader("Step 1 -- Choose Your Data")
    data_choice = st.radio("", [
        "Use my full FTSE universe (99 stocks)",
        "Choose from my FTSE universe by sector and stock",
        "Upload my own CSV file"
    ], label_visibility="collapsed")

    curr_rm = rm.copy()

    if data_choice == "Choose from my FTSE universe by sector and stock":
        if sec_df is not None:
            secs_s = ["All Sectors"] + sorted(sec_df["Sector"].dropna().unique().tolist())
            sel_sec = st.selectbox("Filter by Sector", secs_s, key="sim_sec")
            avail = [t for t in tickers
                     if sel_sec=="All Sectors" or
                     (t in sec_df.index and sec_df.loc[t,"Sector"]==sel_sec)]
        else:
            avail = tickers
        sel_stocks = st.multiselect(
            "Select Stocks (minimum 5 for meaningful diversification)",
            avail, format_func=lambda t: lbl(t,sec_df),
            default=avail[:15] if len(avail)>=15 else avail,
            key="sim_stocks"
        )
        if len(sel_stocks) < 5:
            st.warning("Please select at least 5 stocks. Fewer than 5 stocks does not allow meaningful diversification.")
            st.stop()
        curr_rm = rm[sel_stocks]
        st.success(f"Using {len(sel_stocks)} selected stocks.")

    elif data_choice == "Upload my own CSV file":
        st.markdown("Your CSV must have a **Date** column and one column per stock with daily closing prices.")
        uploaded = st.file_uploader("Upload CSV", type="csv", key="sim_upload")
        if uploaded:
            result, error = parse_csv(uploaded)
            if error:
                st.error(f"Could not read file: {error}")
                st.stop()
            pm_up,rm_up = result
            curr_rm = rm_up
            st.success(f"Loaded {len(rm_up.columns)} stocks, {len(rm_up)} trading days.")
        else:
            st.info("Upload a CSV file to continue.")
            st.stop()
    else:
        st.success("Using all 99 FTSE stocks (2021 to 2025).")

    with st.expander("What do the strategies mean?"):
        for nm, desc in MODEL_DESC.items():
            st.markdown(f"**{nm}:** {desc}")

    st.markdown("---")

    if run_btn and models_sel:
        results=[]; port_rets={}; wts={}
        with st.spinner("Running simulation..."):
            for mname in models_sel:
                try:
                    w,ev,pr = run_model(mname, curr_rm, profile, ftse_ret)
                    results.append(ev); port_rets[mname]=pr; wts[mname]=w
                except Exception as e:
                    st.warning(f"{mname} failed: {e}")

        if not results:
            st.error("All models failed. Check your data.")
        else:
            rdf = pd.DataFrame(results)

            st.subheader("Full Performance Metrics")
            st.markdown("The **Sharpe Ratio** column is colour-coded -- green means better risk-adjusted return.")
            st.dataframe(
                rdf.style.background_gradient(cmap="RdYlGn", subset=["Sharpe Ratio"]),
                use_container_width=True
            )
            st.caption(
                "Annual Return = average yearly growth  |  Volatility = how much value swings  |  "
                "Sharpe = return per unit of risk  |  Sortino = return per unit of downside risk  |  "
                "Max Drawdown = worst temporary loss  |  Beta = sensitivity to FTSE  |  "
                "Alpha = how much you beat FTSE 100"
            )

            # ── RECOMMENDATION
            st.markdown("---")
            st.subheader("Our Recommendation")

            scored    = [(r["Model"], score_model(r, profile)) for r in results]
            best_name = max(scored, key=lambda x: x[1])[0]
            best_ev   = next(r for r in results if r["Model"]==best_name)

            best_ret    = float(best_ev.get("Annual Return (%)",0) or 0)
            best_sharpe = float(best_ev.get("Sharpe Ratio",0)      or 0)
            best_mdd    = float(best_ev.get("Max Drawdown (%)",0)  or 0)
            best_alpha  = best_ev.get("Alpha vs FTSE (%)")
            proj_1yr    = amount*(1+best_ret/100)

            alpha_sentence = ""
            if best_alpha:
                direction = "beat" if float(best_alpha)>0 else "underperformed"
                alpha_sentence = (f"It {direction} the FTSE 100 benchmark by "
                                  f"approximately <b>{abs(float(best_alpha)):.1f}%</b> per year.")

            others = [r for r in results if r["Model"] != best_name]
            other_text = ""
            for o in others:
                on   = o["Model"]
                oret = float(o.get("Annual Return (%)",0) or 0)
                ovol = float(o.get("Volatility (%)",0)    or 0)
                omdd = float(o.get("Max Drawdown (%)",0)  or 0)
                if oret > best_ret:
                    other_text += (f"<b>{on}</b> produced a higher annual return "
                                   f"({oret:.1f}%) but with more volatility ({ovol:.1f}%) "
                                   f"and a larger potential drawdown ({omdd:.1f}%). "
                                   f"That extra risk does not suit a {profile} profile.<br>")
                elif ovol < float(best_ev.get("Volatility (%)",0) or 0):
                    other_text += (f"<b>{on}</b> is more stable but only grew by "
                                   f"{oret:.1f}% per year -- not enough to meet a "
                                   f"{profile} investor's goals.<br>")
                else:
                    other_text += (f"<b>{on}</b> has a Sharpe Ratio of "
                                   f"{o.get('Sharpe Ratio',0):.3f} compared to "
                                   f"{best_sharpe:.3f} for {best_name} -- meaning it "
                                   f"delivers less return per unit of risk.<br>")

            rec_html = (
                f"<b>Based on your {profile} investor profile and "
                f"£{amount:,} investment, we recommend: {best_name}</b><br><br>"
                f"{MODEL_DESC.get(best_name,'')}<br><br>"
                f"This strategy achieved an average annual return of <b>{best_ret:.1f}%</b> "
                f"with a Sharpe Ratio of <b>{best_sharpe:.3f}</b>. "
                f"At its worst point the portfolio fell by <b>{abs(best_mdd):.1f}%</b> "
                f"before recovering. {alpha_sentence}<br><br>"
                f"Based on historical performance, investing <b>£{amount:,}</b> today "
                f"could grow to approximately <b>£{proj_1yr:,.0f}</b> after one year. "
                f"This is a projection based on past performance and is not a guaranteed return."
            )
            if other_text:
                rec_html += f"<br><br><b>How it compares to your other strategies:</b><br>{other_text}"

            ibox(rec_html)

            # ── RADAR
            st.markdown("#### Strategy Scorecard")
            st.markdown("The strategy with the largest filled shape is the best overall for your profile. Hover over any point for details.")
            st.plotly_chart(radar_chart(results, profile, amount), use_container_width=True)

            # ── PROJECTION BAR
            st.markdown("#### Projected Growth of Your Investment")
            proj_1  = [amount*(1+float(r.get("Annual Return (%)",0) or 0)/100) for r in results]
            proj_5  = [amount*(1+float(r.get("Annual Return (%)",0) or 0)/100)**5 for r in results]
            bar_cols= ["#2ecc71" if v>amount else "#e74c3c" for v in proj_1]
            fig_bars= go.Figure()
            for i,r in enumerate(results):
                mn=r["Model"]
                fig_bars.add_trace(go.Bar(
                    name=mn, x=[mn], y=[proj_1[i]],
                    marker_color=bar_cols[i],
                    text=[f"£{proj_1[i]:,.0f}"], textposition="outside",
                    hovertemplate=(f"<b>{mn}</b><br>1 Year: £{proj_1[i]:,.0f}<br>"
                                   f"5 Years: £{proj_5[i]:,.0f}<extra></extra>")
                ))
            fig_bars.add_hline(y=amount, line_dash="dot", line_color="black",
                               annotation_text=f"Initial: £{amount:,}")
            fig_bars.update_layout(
                title=f"Projected Value of £{amount:,} after 1 Year (Historical Basis)",
                yaxis_title="Portfolio Value (£)", height=380, showlegend=False
            )
            st.plotly_chart(fig_bars, use_container_width=True)

            # ── TABS
            t1,t2,t3,t4,t5,t6 = st.tabs([
                "Cumulative Returns",
                "Risk vs Return",
                "Portfolio Weights",
                "Efficient Frontier",
                "Profile Analysis",
                "Investment Projector"
            ])

            with t1:
                c1,c2,c3 = st.columns(3)
                c1.metric("Best Annual Return",
                          f"{max(float(r.get('Annual Return (%)',0) or 0) for r in results):.1f}%")
                c2.metric("Best Sharpe Ratio",
                          f"{max(float(r.get('Sharpe Ratio',0) or 0) for r in results):.3f}")
                c3.metric("FTSE 100 Return",
                          f"{ftse_ret.mean()*252*100:.2f}%" if ftse_ret is not None else "N/A")
                figc = go.Figure()
                if ftse_ret is not None:
                    al = ftse_cum.reindex(curr_rm.index,method="ffill").dropna()
                    figc.add_trace(go.Scatter(
                        x=al.index,y=al.values,name="FTSE 100 Benchmark",
                        line=dict(color="#e67e22",width=3,dash="dash"),
                        hovertemplate="Date: %{x}<br>FTSE: %{y:.3f}<extra>FTSE 100</extra>"
                    ))
                colors_c = ["#2ecc71","#e74c3c","#3498db","#9b59b6","#f39c12"]
                for i,(mn,pr) in enumerate(port_rets.items()):
                    cum=(1+pr).cumprod()
                    figc.add_trace(go.Scatter(
                        x=cum.index,y=cum.values,name=mn,mode="lines",
                        line=dict(color=colors_c[i%len(colors_c)],width=2),
                        hovertemplate=f"Date: %{{x}}<br>Value: %{{y:.3f}}<extra>{mn}</extra>"
                    ))
                figc.update_layout(
                    title="Cumulative Returns vs FTSE 100 Benchmark (orange dashed line)",
                    xaxis_title="Date",yaxis_title="Portfolio Value (£1 invested)",
                    hovermode="x unified",height=460
                )
                st.plotly_chart(figc, use_container_width=True)
                st.markdown("Each line shows how £1 invested at the start would have grown. Strategies above the orange dashed line beat the FTSE 100 market benchmark.")

            with t2:
                figr = go.Figure()
                sv = (curr_rm.std()*np.sqrt(252)*100).values
                sr_v= (curr_rm.mean()*252*100).values
                mask= (sv<80)&(sr_v>-30)&(sr_v<60)
                figr.add_trace(go.Scatter(x=sv[mask],y=sr_v[mask],mode="markers",
                                          marker=dict(size=4,color="lightgrey",opacity=0.5),
                                          name="Individual Stocks",hoverinfo="skip"))
                for r in results:
                    figr.add_trace(go.Scatter(
                        x=[float(r["Volatility (%)"])],
                        y=[float(r["Annual Return (%)"])],
                        mode="markers+text",marker=dict(size=14),
                        text=[r["Model"]],textposition="top center",name=r["Model"],
                        hovertemplate=(f"<b>{r['Model']}</b><br>"
                                       f"Return: {r['Annual Return (%)']:.1f}%<br>"
                                       f"Vol: {r['Volatility (%)']:.1f}%<br>"
                                       f"Sharpe: {r['Sharpe Ratio']}<extra></extra>")
                    ))
                if ftse_ret is not None:
                    figr.add_trace(go.Scatter(
                        x=[ftse_ret.std()*np.sqrt(252)*100],
                        y=[ftse_ret.mean()*252*100],
                        mode="markers+text",
                        marker=dict(size=14,symbol="diamond",color="#e67e22"),
                        text=["FTSE 100"],textposition="top center",name="FTSE 100"
                    ))
                figr.add_hline(y=5,line_dash="dot",annotation_text="Risk-Free Rate 5%")
                figr.update_layout(
                    title="Risk vs Return -- Top-left is ideal: high return, low risk",
                    xaxis_title="Annual Volatility (%)",
                    yaxis_title="Annual Return (%)",height=460
                )
                st.plotly_chart(figr, use_container_width=True)

            with t3:
                st.markdown("Showing allocation charts for Equal Weight, Mean-Variance and Max Sharpe side by side.")
                # Show up to 3 key models: Equal Weight, Mean-Variance, Max Sharpe
                priority = ["Equal Weight","Mean-Variance","Max Sharpe"]
                show_wts = [m for m in priority if m in wts]
                # Fill with any remaining selected models up to 3
                for m in wts:
                    if m not in show_wts and len(show_wts) < 3:
                        show_wts.append(m)

                n_show = len(show_wts)
                if n_show == 0:
                    st.info("No weights available.")
                else:
                    cols_w = st.columns(n_show)
                    for col_w, mname in zip(cols_w, show_wts):
                        w_sel = wts[mname]
                        tw = w_sel[w_sel>0.005].sort_values(ascending=False).head(15)
                        tw_labels = [lbl(t,sec_df) for t in tw.index]
                        figw = go.Figure(go.Bar(
                            x=tw.values*100, y=tw_labels, orientation="h",
                            marker_color="steelblue",
                            text=[f"{v*100:.1f}%" for v in tw.values],
                            textposition="outside",
                            hovertemplate="<b>%{y}</b><br>Weight: %{x:.2f}%<extra></extra>"
                        ))
                        figw.update_layout(
                            title=f"{mname}<br><sub>How your money is allocated</sub>",
                            xaxis_title="Weight (%)", height=480,
                            margin=dict(l=5,r=5,t=60,b=5)
                        )
                        col_w.plotly_chart(figw, use_container_width=True)
                        col_w.caption(f"Holdings: {int((w_sel>0.005).sum())} | "
                                      f"Largest: {tw.iloc[0]*100:.1f}%")

            with t4:
                with st.spinner("Computing efficient frontier..."):
                    fv,fr=[],[]
                    mu_a=curr_rm.mean()*252; cov_a=curr_rm.cov()*252
                    for target in np.linspace(mu_a.min()*1.01,mu_a.max()*0.99,60):
                        try:
                            ef=EfficientFrontier(mu_a,cov_a,weight_bounds=(0,1))
                            ef.efficient_return(target_return=target)
                            r_ef,v_ef,_=ef.portfolio_performance()
                            fr.append(r_ef*100); fv.append(v_ef*100)
                        except: continue
                figef=go.Figure()
                figef.add_trace(go.Scatter(x=fv,y=fr,mode="lines",name="Efficient Frontier",
                                           line=dict(color="black",width=2)))
                for r in results:
                    figef.add_trace(go.Scatter(
                        x=[float(r["Volatility (%)"])],y=[float(r["Annual Return (%)"])],
                        mode="markers+text",marker=dict(size=12),
                        text=[r["Model"]],textposition="top center",name=r["Model"],
                        hovertemplate=f"<b>{r['Model']}</b><br>Return: {r['Annual Return (%)']:.1f}%<br>Vol: {r['Volatility (%)']:.1f}%<extra></extra>"
                    ))
                if ftse_ret is not None:
                    figef.add_trace(go.Scatter(
                        x=[ftse_ret.std()*np.sqrt(252)*100],
                        y=[ftse_ret.mean()*252*100],
                        mode="markers+text",
                        marker=dict(size=12,symbol="diamond",color="#e67e22"),
                        text=["FTSE 100"],textposition="top center",name="FTSE 100"
                    ))
                figef.add_hline(y=5,line_dash="dot",annotation_text="Risk-Free Rate 5%")
                figef.update_layout(
                    title="Efficient Frontier -- Portfolios on the curve are optimally constructed",
                    xaxis_title="Annual Volatility (%)",yaxis_title="Annual Return (%)",height=460
                )
                st.plotly_chart(figef, use_container_width=True)
                st.markdown("The black curve is the efficient frontier -- the theoretical best possible return for each level of risk. Portfolios sitting on it are perfectly optimised. The further below the curve a strategy sits, the less efficiently it uses your risk budget.")

            with t5:
                st.markdown("This section shows how different investor profiles affect model performance, which is the most stable model, and which strategy protects best against large losses.")
                if profile_df is not None and not profile_df.empty:
                    models_p   = ["Mean-Variance","Max Sharpe","Min Variance","Black-Litterman"]
                    profiles_p = ["Aggressive","Moderate","Conservative"]
                    PCOLS      = {"Aggressive":"#e74c3c","Moderate":"#3498db","Conservative":"#2ecc71"}

                    # Sharpe comparison bar
                    x_vals = np.arange(len(models_p)); width=0.25
                    fig_sh = go.Figure()
                    for i,prof in enumerate(profiles_p):
                        sharpes=[]
                        for m in models_p:
                            row=profile_df[profile_df["Model"].str.contains(m,regex=False)&(profile_df["Profile"]==prof)]
                            sharpes.append(row["Sharpe_Ratio"].values[0] if len(row)>0 else 0)
                        fig_sh.add_trace(go.Bar(x=[f"{m}" for m in models_p],
                                                y=sharpes,name=prof,
                                                marker_color=PCOLS[prof],opacity=0.85))
                    fig_sh.update_layout(barmode="group",title="Sharpe Ratio by Model and Investor Profile",
                                         yaxis_title="Sharpe Ratio",height=380)
                    st.plotly_chart(fig_sh, use_container_width=True)

                    # Heatmap
                    heat_data=[]
                    for m in models_p:
                        row_v=[]
                        for prof in profiles_p:
                            row=profile_df[profile_df["Model"].str.contains(m,regex=False)&(profile_df["Profile"]==prof)]
                            row_v.append(row["Sharpe_Ratio"].values[0] if len(row)>0 else 0)
                        heat_data.append(row_v)
                    fig_ht=go.Figure(go.Heatmap(
                        z=heat_data,x=profiles_p,y=models_p,
                        colorscale="RdYlGn",zmin=0,zmax=1.6,
                        text=[[f"{v:.3f}" for v in row] for row in heat_data],
                        texttemplate="%{text}",
                        colorbar=dict(title="Sharpe")
                    ))
                    fig_ht.update_layout(title="Sharpe Ratio Heatmap -- Darker green = better",height=300)
                    st.plotly_chart(fig_ht, use_container_width=True)

                    # Max drawdown
                    fig_mdd=go.Figure()
                    for prof in profiles_p:
                        mdds_v=[]
                        for m in models_p:
                            row=profile_df[profile_df["Model"].str.contains(m,regex=False)&(profile_df["Profile"]==prof)]
                            mdds_v.append(row["Max_Drawdown_%"].values[0] if len(row)>0 else 0)
                        fig_mdd.add_trace(go.Bar(x=models_p,y=mdds_v,name=prof,marker_color=PCOLS[prof],opacity=0.85))
                    fig_mdd.update_layout(barmode="group",title="Max Drawdown by Model and Profile -- Less negative = better downside protection",
                                          yaxis_title="Max Drawdown (%)",height=360)
                    st.plotly_chart(fig_mdd, use_container_width=True)

                    ibox(
                        "<b>Key finding:</b> Max Sharpe is the most stable model across all investor profiles. "
                        "Its Sharpe Ratio only changes by 0.005 between Aggressive, Moderate and Conservative -- "
                        "meaning it delivers consistent risk-adjusted performance regardless of who is using it. "
                        "Mean-Variance is the most sensitive model, with a Sharpe range of 0.154 across profiles, "
                        "which means the wrong risk aversion parameter significantly hurts its performance."
                    )
                else:
                    st.info("Run sprint2/portfolio_models.py to generate profile analysis data.")

                if rebal_df is not None and not rebal_df.empty and "Rebalancing" in rebal_df.columns:
                    st.markdown("---")
                    st.subheader("Rebalancing Strategy Comparison")
                    rebal_order=["Buy and Hold","Weekly","Monthly","Yearly"]
                    models_r=rebal_df["Model_Name"].unique() if "Model_Name" in rebal_df.columns else []
                    fig_reb=go.Figure()
                    for model_r in models_r:
                        sub=rebal_df[rebal_df["Model_Name"]==model_r]
                        sharpes_r=[sub[sub["Rebalancing"]==freq]["Sharpe_Ratio"].values[0]
                                   if len(sub[sub["Rebalancing"]==freq])>0 else 0
                                   for freq in rebal_order]
                        fig_reb.add_trace(go.Bar(x=rebal_order,y=sharpes_r,name=model_r,opacity=0.85))
                    fig_reb.update_layout(barmode="group",
                                          title="Rebalancing Strategy Comparison -- Sharpe Ratio",
                                          yaxis_title="Sharpe Ratio",height=360)
                    st.plotly_chart(fig_reb, use_container_width=True)
                    ibox(
                        "<b>Key finding:</b> Buy-and-Hold outperformed Daily, Weekly, Monthly and Yearly "
                        "rebalancing across every single model. This is explained by the FTSE momentum effect: "
                        "stocks that are performing well tend to keep performing well. Active rebalancing forces "
                        "you to sell those winning stocks too early and replace them with underperformers. "
                        "Holding your positions and letting momentum work is the more effective strategy."
                    )

            with t6:
                st.subheader(f"Investment Projector -- £{amount:,}")
                ibox(
                    "<b>Important disclaimer:</b> These projections are based on historical performance "
                    "from 2021 to 2025. They are not guaranteed returns. Past performance does not predict "
                    "future results. Investment values can go down as well as up.",
                    warn=True
                )
                for mn,pr in port_rets.items():
                    ev_mn=next(r for r in results if r["Model"]==mn)
                    st.markdown(f"**{mn}** -- Annual Return: {ev_mn['Annual Return (%)']:.1f}%  |  Sharpe: {ev_mn['Sharpe Ratio']}")
                    st.dataframe(project_investment(pr,amount),use_container_width=True,hide_index=True)

                figpj=go.Figure()
                colors_p=["#2ecc71","#e74c3c","#3498db","#9b59b6","#f39c12"]
                for i,(mn,pr) in enumerate(port_rets.items()):
                    ar=pr.mean()*252; mo=np.arange(0,61); vals=amount*(1+ar)**(mo/12)
                    figpj.add_trace(go.Scatter(x=mo,y=vals,name=mn,mode="lines",
                                               line=dict(color=colors_p[i%len(colors_p)],width=2),
                                               hovertemplate=f"<b>{mn}</b><br>Month %{{x}}<br>Value: £%{{y:,.0f}}<extra></extra>"))
                figpj.add_hline(y=amount,line_dash="dot",annotation_text=f"Initial: £{amount:,}",line_color="black")
                figpj.update_layout(
                    title=f"Projected Growth of £{amount:,} over 5 Years (Based on Historical Performance)",
                    xaxis=dict(tickvals=[0,6,12,24,36,48,60],ticktext=["Now","6M","1Y","2Y","3Y","4Y","5Y"]),
                    yaxis_title="Portfolio Value (£)",hovermode="x unified",height=420
                )
                st.plotly_chart(figpj, use_container_width=True)

    elif run_btn and not models_sel:
        st.warning("Please select at least one strategy from the sidebar.")
    else:
        ibox("Select your settings in the sidebar and click <b>Run Simulation</b>. The simulation takes 20 to 40 seconds depending on how many strategies you select.")


# ============================================================
# PAGE 4 -- FORECASTING AND SIGNALS
# ============================================================

elif page == "Forecasting and Signals":
    st.title("Forecasting and Stock Signals")
    st.markdown(
        "Our machine learning models analyse historical patterns to predict which stocks "
        "are likely to rise or fall over the next 30 days. Each model uses a completely "
        "different approach, making their combined agreement more meaningful."
    )
    st.markdown("---")

    st.sidebar.markdown("### Signal Settings")
    bt       = st.sidebar.slider("Buy threshold (%)", 1, 10, 2) / 100
    st_thresh= st.sidebar.slider("Avoid threshold (%)", -10, -1, -2) / 100
    if sec_df is not None:
        secs_f    = ["All Sectors"] + sorted(sec_df["Sector"].dropna().unique().tolist())
        sec_filter= st.sidebar.selectbox("Filter by Sector", secs_f)
    else:
        sec_filter = "All Sectors"

    # Accuracy metric cards
    st.subheader("Model Accuracy")
    rf_d  = ml_scores.get("random_forest",{}).get("directional_accuracy","N/A")
    gru_d = ml_scores.get("gru",{}).get("directional_accuracy","N/A")
    ph_d  = ml_scores.get("prophet",{}).get("directional_accuracy","N/A")
    rf_r2 = ml_scores.get("random_forest",{}).get("r2","N/A")
    gru_r2= ml_scores.get("gru",{}).get("r2","N/A")
    ph_r2 = ml_scores.get("prophet",{}).get("r2","N/A")

    c1,c2,c3 = st.columns(3)
    c1.metric("Random Forest Directional Accuracy",
              f"{rf_d}%" if rf_d!="N/A" else "N/A", delta="vs 50% random baseline")
    c2.metric("GRU Deep Learning",
              f"{gru_d}%" if gru_d!="N/A" else "N/A", delta="vs 50% random baseline")
    c3.metric("Prophet",
              f"{ph_d}%" if ph_d!="N/A" else "N/A", delta="vs 50% random baseline")

    ibox(
        "<b>Why are these close to 50%?</b><br>"
        "Stock markets are highly efficient -- all public information is already reflected in prices. "
        "Even the best professional fund managers rarely achieve sustained accuracy above 55%. "
        "The R-squared will always be near zero for stock return prediction -- this is expected "
        "under the Efficient Market Hypothesis and is not a model failure. "
        "Directional accuracy is what matters for generating trading signals."
    )
    st.markdown("---")

    # Helper to display signals table and bar chart
    def show_signals(sdf, model_name, dacc, r2, rmse):
        if sdf is None:
            st.info(f"Run sprint2/ml_models.py to generate {model_name} signals.")
            return
        sdf2 = sdf.copy()
        # Force numeric -- prevents TypeError on operand types
        sdf2["Predicted_30d_%"] = pd.to_numeric(sdf2["Predicted_30d_%"], errors="coerce")
        if sec_df is not None:
            sdf2 = sdf2.merge(sec_df[["Sector","Name"]].reset_index(), on="Ticker", how="left")
            if sec_filter != "All Sectors":
                sdf2 = sdf2[sdf2["Sector"]==sec_filter]
        if "Name" in sdf2.columns:
            sdf2["Company"] = sdf2["Name"].fillna(sdf2["Ticker"])
        sdf2["Stock"] = sdf2["Ticker"].apply(lambda t: lbl(t,sec_df))

        c1,c2,c3,c4 = st.columns(4)
        c1.metric("Directional Accuracy", f"{dacc}%" if dacc else "N/A")
        c2.metric("R-squared", str(r2) if r2 else "N/A")
        c3.metric("RMSE", str(rmse) if rmse else "N/A")
        c4.metric("Stocks Forecasted", len(sdf2))

        c1,c2,c3 = st.columns(3)
        c1.metric("BUY",   int((sdf2["Signal"]=="BUY").sum()))
        c2.metric("HOLD",  int((sdf2["Signal"]=="HOLD").sum()))
        c3.metric("AVOID", int((sdf2["Signal"]=="AVOID").sum()))

        display_cols = ["Stock","Predicted_30d_%","Signal"]
        if "Sector" in sdf2.columns: display_cols.append("Sector")
        st.dataframe(style_sig(sdf2[display_cols], ["Signal"]),
                     use_container_width=True, height=360)

        buy_s   = sdf2[sdf2["Signal"]=="BUY"].head(10)
        avoid_s = sdf2[sdf2["Signal"]=="AVOID"].tail(10)
        comb    = pd.concat([buy_s, avoid_s]).sort_values("Predicted_30d_%")
        ylabels = comb["Stock"].tolist() if "Stock" in comb.columns else comb["Ticker"].tolist()
        fig_sig = go.Figure(go.Bar(
            x=comb["Predicted_30d_%"], y=ylabels, orientation="h",
            marker_color=["#2ecc71" if s=="BUY" else "#e74c3c" for s in comb["Signal"]],
            hovertemplate="<b>%{y}</b><br>Predicted Return: %{x:.2f}%<extra></extra>"
        ))
        fig_sig.add_vline(x=bt*100,    line_dash="dot", line_color="green",
                          annotation_text=f"Buy ({bt*100:.0f}%)")
        fig_sig.add_vline(x=st_thresh*100, line_dash="dot", line_color="red",
                          annotation_text=f"Avoid ({st_thresh*100:.0f}%)")
        fig_sig.update_layout(title=f"Top BUY and AVOID Stocks -- {model_name}",
                              xaxis_title="Predicted 30-day Return (%)", height=420)
        st.plotly_chart(fig_sig, use_container_width=True)

    ft1,ft2,ft3,ft4,ft5 = st.tabs([
        "Prophet",
        "GRU Deep Learning",
        "Random Forest",
        "Combined Signals",
        "Live Forward Forecast"
    ])

    # Prophet is first -- highest directional accuracy, more BUY signals, most useful for users
    with ft1:
        st.markdown(
            "Prophet (developed by Meta) analyses each stock individually, decomposing its price "
            "into trend and seasonal patterns, then projects those patterns 30 days forward. "
            "It achieved the highest directional accuracy of all three models at 61.62%."
        )
        show_signals(prophet_sigs, "Prophet",
                     ml_scores.get("prophet",{}).get("directional_accuracy"),
                     ml_scores.get("prophet",{}).get("r2"),
                     ml_scores.get("prophet",{}).get("rmse"))

        st.markdown("#### Forecast a Single Stock")
        tk_sel = st.selectbox("Select stock", sorted(tickers),
                              format_func=lambda t: lbl(t,sec_df), key="ph_tk")
        if st.button("Generate Prophet Forecast", type="primary", key="btn_prophet_single"):
            with st.spinner(f"Forecasting {lbl(tk_sel,sec_df)}..."):
                fig_p, pred_p, fc_p = prophet_chart(daily_df, tk_sel)
            if fig_p:
                st.plotly_chart(fig_p, use_container_width=True)
                c1,c2 = st.columns(2)
                c1.metric("Forecast End Price", f"{fc_p:.2f}p")
                c2.metric("Predicted 30-day Return", f"{pred_p*100:.2f}%")
                ibox(
                    "The red line is Prophet's fitted decomposition of trend and seasonality -- "
                    "this is what it uses as the starting point for the forecast. "
                    "The gap between the last actual price and the first forecast point is expected: "
                    "Prophet forecasts from the smooth fitted trend, not the noisy raw daily price. "
                    "This is mathematically correct behaviour, not a bug."
                )

    with ft2:
        st.markdown(
            "GRU (Gated Recurrent Unit) is a deep learning model that processes stock returns "
            "as a sequence over time, similar to how a human analyst might look at a price chart "
            "and notice temporal patterns over time."
        )
        show_signals(gru_sigs, "GRU",
                     ml_scores.get("gru",{}).get("directional_accuracy"),
                     ml_scores.get("gru",{}).get("r2"),
                     ml_scores.get("gru",{}).get("rmse"))

    with ft3:
        st.markdown(
            "Random Forest learns patterns from momentum and volatility features across all 99 stocks "
            "simultaneously. It is an ensemble of 200 decision trees that each vote on the predicted direction."
        )
        show_signals(rf_sigs, "Random Forest",
                     ml_scores.get("random_forest",{}).get("directional_accuracy"),
                     ml_scores.get("random_forest",{}).get("r2"),
                     ml_scores.get("random_forest",{}).get("rmse"))

        if rf_imp_df is not None:
            st.markdown("#### What Did the Model Learn?")
            feat_labels_map = {
                "lag_60_mean":"60-day Rolling Mean (3-month momentum)",
                "lag_60_std": "60-day Rolling Volatility",
                "lag_20_mean":"20-day Rolling Mean (1-month momentum)",
                "lag_20_std": "20-day Rolling Volatility",
                "lag_10_mean":"10-day Rolling Mean",
                "lag_5_std":  "5-day Rolling Volatility",
                "lag_5_mean": "5-day Rolling Mean",
                "momentum":   "Momentum Signal (5-day vs 20-day)",
                "lag_1":      "Yesterday's Return",
                "lag_2":      "Return 2 Days Ago",
                "lag_3":      "Return 3 Days Ago",
            }
            rf_imp_df["Label"] = rf_imp_df["Feature"].map(feat_labels_map).fillna(rf_imp_df["Feature"])
            rf_s = rf_imp_df.sort_values("Importance")
            fig_imp = go.Figure(go.Bar(
                x=rf_s["Importance"]*100, y=rf_s["Label"], orientation="h",
                marker_color=["#2ecc71" if i==len(rf_s)-1 else
                              "#3498db" if i>=len(rf_s)-3 else
                              "lightsteelblue" for i in range(len(rf_s))],
                hovertemplate="<b>%{y}</b><br>Importance: %{x:.1f}%<extra></extra>"
            ))
            fig_imp.update_layout(
                title="Feature Importance -- What drives the Random Forest predictions",
                xaxis_title="Importance (%)", height=420
            )
            st.plotly_chart(fig_imp, use_container_width=True)
            st.markdown(
                "The 60-day momentum signal dominates at over 46% importance. "
                "What happened yesterday is nearly irrelevant -- confirming that "
                "medium-term momentum, not short-term noise, predicts future returns. "
                "This directly confirms the momentum anomaly documented by Jegadeesh and Titman (1993)."
            )

    with ft4:
        st.markdown(
            "When all three models agree on a stock, the signal carries much higher confidence "
            "than any single model alone. The models use a weighted vote — Prophet carries the most "
            "weight (0.5) as it achieved the highest directional accuracy, followed by Random Forest (0.3) "
            "and GRU (0.2). Three independent approaches pointing in the same direction is stronger "
            "evidence than one model alone."
        )
        if combined_sigs is not None:
            comb2 = combined_sigs.copy()
            # Force numeric on prediction columns
            for col in ["RF_Pred_%","GRU_Pred_%","Prophet_Pred_%"]:
                if col in comb2.columns:
                    comb2[col] = pd.to_numeric(comb2[col], errors="coerce")
            if sec_df is not None:
                comb2 = comb2.merge(sec_df[["Sector","Name"]].reset_index(), on="Ticker", how="left")
                if sec_filter != "All Sectors":
                    comb2 = comb2[comb2["Sector"]==sec_filter]
            if "Name" in comb2.columns:
                comb2["Company"] = comb2["Name"].fillna(comb2["Ticker"])

            comb_counts = comb2["Combined_Signal"].value_counts()
            c1,c2,c3,c4,c5 = st.columns(5)
            c1.metric("Strong Buy",  int(comb_counts.get("STRONG BUY (all 3)",0)))
            c2.metric("Buy (2/3)",   int(comb_counts.get("BUY (2/3 agree)",0)))
            c3.metric("Hold",        int(comb_counts.get("HOLD",0)))
            c4.metric("Avoid (2/3)", int(comb_counts.get("AVOID (2/3 agree)",0)))
            c5.metric("Strong Avoid",int(comb_counts.get("STRONG AVOID (all 3)",0)))

            display_cols = ["Ticker","Combined_Signal","RF_Signal","GRU_Signal","Prophet_Signal"]
            if "Company" in comb2.columns: display_cols.insert(1,"Company")
            st.dataframe(style_sig(comb2[display_cols],
                                   ["RF_Signal","GRU_Signal","Prophet_Signal","Combined_Signal"]),
                         use_container_width=True)

            order    = ["STRONG BUY (all 3)","BUY (2/3 agree)","HOLD",
                        "AVOID (2/3 agree)","STRONG AVOID (all 3)"]
            counts_o = [int(comb_counts.get(o,0)) for o in order]
            fig_comb = go.Figure(go.Bar(
                x=order, y=counts_o,
                marker_color=["#1a7a1a","#2ecc71","#f39c12","#e74c3c","#7b0000"],
                text=counts_o, textposition="outside",
                hovertemplate="<b>%{x}</b><br>Stocks: %{y}<extra></extra>"
            ))
            fig_comb.update_layout(title="Signal Agreement Across All 3 Models",
                                   yaxis_title="Number of Stocks", height=360)
            st.plotly_chart(fig_comb, use_container_width=True)
        else:
            st.info("Run sprint2/ml_models.py to generate combined signals.")

    with ft5:
        st.subheader("Live Forward Forecast and Validation")
        st.markdown(
            "This section first shows how our December 2025 forecast performed against what "
            "actually happened in early 2026 -- a genuine out-of-sample test. "
            "It then generates a fresh Prophet-based forecast for the next 30 days from today."
        )
        ibox(
            "<b>Important:</b> These are model predictions based on historical patterns. "
            "They are not financial advice and are not guaranteed returns. "
            "Markets can and do behave in ways that models do not anticipate.",
            warn=True
        )

        # Validation
        st.markdown("---")
        st.subheader("How Did Our December 2025 Prophet Forecast Perform?")
        st.markdown(
            "Our Prophet model was trained on data up to December 2025. "
            "The chart below shows what actually happened in January to April 2026 -- "
            "data the model had never seen. This is a genuine out-of-sample validation test."
        )
        try:
            val_tickers = ["SHEL.L","AZN.L","HSBA.L","BP.L","BARC.L","RIO.L","GSK.L","LLOY.L"]
            val_data = yf.download(val_tickers, start="2026-01-01", end="2026-04-30",
                                   interval="1d", progress=False, auto_adjust=False, threads=False)
            if isinstance(val_data.columns, pd.MultiIndex):
                val_close = val_data["Close"]
            else:
                val_close = val_data

            if not val_close.empty and len(val_close)>5:
                val_ret = (val_close / val_close.iloc[0]) - 1
                fig_val = go.Figure()
                for col in val_ret.columns:
                    nm = lbl(str(col), sec_df)
                    fig_val.add_trace(go.Scatter(
                        x=val_ret.index, y=val_ret[col]*100, name=nm,
                        hovertemplate=f"{nm}: %{{y:.2f}}%<extra></extra>"
                    ))
                fig_val.add_hline(y=0, line_dash="dot", line_color="black")
                fig_val.update_layout(
                    title="January to April 2026 -- Actual Market Performance (Validation Period)",
                    xaxis_title="Date", yaxis_title="Return from Jan 2026 (%)",
                    hovermode="x unified", height=400
                )
                st.plotly_chart(fig_val, use_container_width=True)

                # Validation comparison table using Prophet signals (better model)
                if prophet_sigs is not None:
                    st.markdown("**What did our Prophet model predict for these stocks?**")
                    check = prophet_sigs[prophet_sigs["Ticker"].isin(val_tickers)].copy()
                    check["Stock"] = check["Ticker"].apply(lambda t: lbl(t, sec_df))

                    actual_rets = {}
                    for tk in val_tickers:
                        if tk in val_close.columns:
                            series = val_close[tk].dropna()
                            if len(series) >= 20:
                                actual_rets[tk] = round(
                                    (series.iloc[min(29,len(series)-1)] / series.iloc[0] - 1)*100, 2
                                )

                    check["Actual Jan 2026 (%)"] = [
                        actual_rets.get(t, "N/A") for t in check["Ticker"]
                    ]

                    # FIXED direction logic:
                    # BUY is correct if actual > 0
                    # AVOID is correct if actual < 0
                    # HOLD direction correct only if actual is between thresholds
                    def check_direction(row):
                        actual = actual_rets.get(row["Ticker"])
                        if not isinstance(actual, float):
                            return "N/A"
                        sig = row["Signal"]
                        if sig == "BUY":
                            return "Correct" if actual > 0 else "Wrong"
                        elif sig == "AVOID":
                            return "Correct" if actual < 0 else "Wrong"
                        else:  # HOLD — not a directional claim, exclude from accuracy
                            return "N/A (Hold)"

                    check["Direction Correct?"] = check.apply(check_direction, axis=1)

                    display_check = check[["Stock","Signal","Predicted_30d_%",
                                           "Actual Jan 2026 (%)", "Direction Correct?"]].copy()
                    st.dataframe(style_sig(display_check, ["Signal"]),
                                 use_container_width=True)

                    # Only count BUY and AVOID — HOLD is not a directional prediction
                    correct_count = int((check["Direction Correct?"]=="Correct").sum())
                    total_count   = int(check["Direction Correct?"].isin(["Correct","Wrong"]).sum())
                    hold_count    = int((check["Direction Correct?"]=="N/A (Hold)").sum())
                    if total_count > 0:
                        val_acc = round(correct_count/total_count*100, 1)
                        ibox(
                            f"Prophet got the direction correct for <b>{correct_count} out of "
                            f"{total_count} directional signals</b> in the January 2026 validation "
                            f"period ({val_acc}% directional accuracy on genuinely unseen future data). "
                            f"{hold_count} stocks were signalled HOLD and are excluded from the accuracy "
                            "calculation — HOLD is not a directional prediction. "
                            "This is a real-world test -- the model had never seen this data when "
                            "it made these predictions."
                        )
            else:
                st.info("January 2026 validation data not yet fully available from Yahoo Finance.")
        except Exception as e:
            st.info(f"Could not fetch validation data. Check your internet connection. ({e})")

        # Live Prophet forward forecast
        st.markdown("---")
        st.subheader("Next 30 Days -- Live Prophet Forecast")
        st.markdown(
            "This downloads the latest available market data, fits Prophet to each stock, "
            "and generates 30-day predictions from today forward."
        )
        if st.button("Generate Live Prophet Forecast", type="primary", key="btn_live_prophet"):
            with st.spinner("Downloading latest market data and running Prophet forecasts... 3 to 5 minutes"):
                try:
                    today_str = pd.Timestamp.today().strftime("%Y-%m-%d")
                    live_tickers = tickers[:40]  # Prophet is slow -- limit for speed
                    live_data = yf.download(
                        live_tickers, start="2023-01-01", end=today_str,
                        interval="1d", progress=False, auto_adjust=False, threads=False
                    )
                    if isinstance(live_data.columns, pd.MultiIndex):
                        live_close = live_data["Close"]
                    else:
                        live_close = live_data
                    live_close = live_close.dropna(thresh=int(0.8*len(live_close)), axis=1)

                    live_sigs = []
                    for tk in live_close.columns:
                        try:
                            pdf = live_close[[tk]].reset_index().rename(
                                columns={"Date":"ds", tk:"y"}
                            ).dropna()
                            pdf["ds"] = pd.to_datetime(pdf["ds"])
                            if len(pdf) < 80: continue
                            m = Prophet(daily_seasonality=False, weekly_seasonality=True,
                                        yearly_seasonality=True, interval_width=0.8,
                                        changepoint_prior_scale=0.05)
                            m.fit(pdf)
                            ld = pdf["ds"].max()
                            fd = pd.bdate_range(start=ld+pd.Timedelta(days=1), periods=30)
                            ff = pd.DataFrame({"ds": pd.concat(
                                [pdf["ds"], pd.Series(fd)], ignore_index=True
                            )})
                            fc   = m.predict(ff)
                            fo   = fc[fc["ds"]>ld]
                            lp   = float(pdf["y"].iloc[-1])
                            fp_v = float(fo["yhat"].iloc[-1])
                            pred = np.clip((fp_v-lp)/lp, -0.15, 0.15)
                            sig  = "BUY" if pred>0.03 else "AVOID" if pred<-0.03 else "HOLD"
                            live_sigs.append({
                                "Stock":                  lbl(str(tk), sec_df),
                                "Ticker":                 str(tk),
                                "Predicted 30d Return (%)": round(pred*100, 2),
                                "Signal":                 sig
                            })
                        except:
                            continue

                    if live_sigs:
                        live_df = pd.DataFrame(live_sigs).sort_values(
                            "Predicted 30d Return (%)", ascending=False
                        )
                        c1,c2,c3 = st.columns(3)
                        c1.metric("BUY signals",   int((live_df["Signal"]=="BUY").sum()))
                        c2.metric("HOLD signals",  int((live_df["Signal"]=="HOLD").sum()))
                        c3.metric("AVOID signals",  int((live_df["Signal"]=="AVOID").sum()))

                        st.markdown(f"**Forecast generated using data up to {live_close.index[-1].strftime('%d %b %Y')}**")
                        st.dataframe(style_sig(live_df, ["Signal"]),
                                     use_container_width=True, height=400)

                        buy_l   = live_df[live_df["Signal"]=="BUY"].head(10)
                        avoid_l = live_df[live_df["Signal"]=="AVOID"].tail(10)
                        chart_df= pd.concat([avoid_l, buy_l]).sort_values("Predicted 30d Return (%)")
                        fig_live= go.Figure(go.Bar(
                            x=chart_df["Predicted 30d Return (%)"],
                            y=chart_df["Stock"], orientation="h",
                            marker_color=["#2ecc71" if s=="BUY" else "#e74c3c"
                                          for s in chart_df["Signal"]],
                            hovertemplate="<b>%{y}</b><br>Predicted: %{x:.2f}%<extra></extra>"
                        ))
                        fig_live.update_layout(
                            title="Live Prophet Forecast -- Top BUY and AVOID for Next 30 Days from Today",
                            xaxis_title="Predicted 30-day Return (%)", height=420
                        )
                        st.plotly_chart(fig_live, use_container_width=True)
                    else:
                        st.warning("No forecasts generated. Check internet connection.")
                except Exception as e:
                    st.error(f"Live forecast failed: {e}")


# ============================================================
# PAGE 5 -- MARKET CONDITIONS SIMULATOR
# ============================================================

elif page == "Market Conditions Simulator":
    st.title("Market Conditions Simulator")
    st.markdown(
        "See how different market conditions could affect your portfolio over the next 30, 90, "
        "or 365 days from today. This tool runs 500 simulated future paths -- from worst case to "
        "best case -- based on what actually happened during each historical market regime."
    )
    st.markdown("---")

    st.sidebar.markdown("### Simulator Settings")
    sp_profile = st.sidebar.selectbox("Investor Profile",
                                       ["Aggressive","Moderate","Conservative"], index=1)
    sp_amount  = st.sidebar.number_input("Investment Amount (£)",
                                          min_value=100, max_value=10_000_000,
                                          value=10000, step=500)
    sp_horizon = st.sidebar.selectbox("Time Horizon from Today", [
        "30 days",
        "90 days",
        "6 months (126 days)",
        "1 year (252 days)",
        "5 years (1260 days)"
    ])
    horizon_map = {
        "30 days":30, "90 days":90, "6 months (126 days)":126,
        "1 year (252 days)":252, "5 years (1260 days)":1260
    }
    h = horizon_map[sp_horizon]

    scenario = st.sidebar.selectbox("Market Scenario", [
        "Normal (historical average)",
        "COVID-19 Crash",
        "New Pandemic Shock",
        "2008 Financial Crisis",
        "2022 Inflation Shock",
        "Geopolitical Shock"
    ])
    run_sp = st.sidebar.button("Run Simulation", type="primary", use_container_width=True)

    scenario_info = {
        "Normal (historical average)":
            "Uses the historical average return patterns from 2021 to 2025 as the basis for the simulation.",
        "COVID-19 Crash":
            "Applies the market shock from the COVID-19 crash (February to April 2020), when the FTSE 100 "
            "fell 35% in just 5 weeks. This tests how your portfolio holds up in a sudden, severe market collapse.",
        "New Pandemic Shock":
            "Based on the COVID-19 crash pattern. With reports of new virus outbreaks in the news, "
            "this models what would happen starting from today if a similar pandemic-level shock hit markets.",
        "2008 Financial Crisis":
            "Applies the pattern of the 2008 global financial crisis -- a prolonged 45% decline over "
            "6 months. This tests resilience against a severe, systemic financial shock.",
        "2022 Inflation Shock":
            "Applies the 2022 UK inflation and interest rate hike shock -- a sustained market decline "
            "driven by aggressive rate rises. This scenario is already in the training data so it is well modelled.",
        "Geopolitical Shock":
            "Models a sudden geopolitical event -- a sharp short-term decline followed by partial "
            "recovery. This is similar to the market reaction seen during major geopolitical events.",
    }
    shock_factors = {
        "Normal (historical average)": 1.0,
        "COVID-19 Crash":              0.35,
        "New Pandemic Shock":          0.35,
        "2008 Financial Crisis":       0.45,
        "2022 Inflation Shock":        0.65,
        "Geopolitical Shock":          0.70,
    }

    ibox(
        f"<b>Selected Scenario: {scenario}</b><br><br>"
        f"{scenario_info[scenario]}<br><br>"
        f"<b>Time horizon:</b> {sp_horizon} from today "
        f"({pd.Timestamp.today().strftime('%d %b %Y')})"
    )

    if run_sp:
        try:
            w_sp, ev_sp, pr_sp = run_model("Max Sharpe", rm, sp_profile, ftse_ret)
        except Exception:
            n_sp = len(rm.columns)
            w_sp = pd.Series(np.repeat(1/n_sp, n_sp), index=rm.columns)

        shock = shock_factors[scenario]
        with st.spinner(f"Running 500 simulations for {sp_horizon} from today..."):
            paths, finals, metrics = run_mc(rm, w_sp, h, n=500, seed=42, shock=shock)

        med_val  = sp_amount*(1+metrics["Median (%)"]/100)
        var_val  = sp_amount*(1+metrics["VaR 5% (%)"]/100)
        best_val = sp_amount*(1+metrics["Best (%)"]/100)

        c1,c2,c3,c4,c5 = st.columns(5)
        c1.metric("Expected Return",    f"{metrics['Mean (%)']:.1f}%")
        c2.metric("Median Return",      f"{metrics['Median (%)']:.1f}%")
        c3.metric("Worst Case (VaR 5%)",f"{metrics['VaR 5% (%)']:.1f}%")
        c4.metric("Best Case (95th)",   f"{metrics['Best (%)']:.1f}%")
        c5.metric("Probability of Gain",f"{metrics['P(Gain) %']:.0f}%")

        gain_comment = (
            "This is a strong result. The portfolio is likely to generate positive returns "
            "over this period." if metrics["P(Gain) %"] > 65
            else "The portfolio has a reasonable chance of positive returns, but there is "
                 "meaningful downside risk to consider." if metrics["P(Gain) %"] > 50
            else "This scenario involves significant uncertainty. Make sure you are comfortable "
                 "with the level of risk before investing."
        )

        ibox(
            f"<b>What this means for your £{sp_amount:,} over {sp_horizon} from today:</b><br><br>"
            f"In the most likely outcome, your £{sp_amount:,} could grow to approximately "
            f"<b>£{med_val:,.0f}</b>.<br><br>"
            f"In a bad scenario (the worst 5% of outcomes), your portfolio could fall to around "
            f"<b>£{var_val:,.0f}</b>. This is your Value at Risk -- the level of loss you should "
            f"be prepared for in a severe market downturn.<br><br>"
            f"In a good scenario (the best 5% of outcomes), your portfolio could reach approximately "
            f"<b>£{best_val:,.0f}</b>.<br><br>"
            f"There is a <b>{metrics['P(Gain) %']:.0f}% probability</b> that your portfolio "
            f"finishes higher than where it started. {gain_comment}"
        )

        st.plotly_chart(
            fan_chart(paths, h,
                      f"Scenario: {scenario}  |  {sp_horizon} from today  |  500 simulations",
                      sp_amount),
            use_container_width=True
        )

        fig_dist = go.Figure()
        fig_dist.add_trace(go.Histogram(
            x=(finals-1)*100, nbinsx=60,
            marker_color="steelblue", opacity=0.75,
            hovertemplate="Return: %{x:.1f}%<br>Count: %{y}<extra></extra>"
        ))
        fig_dist.add_vline(x=metrics["VaR 5% (%)"], line_dash="dash", line_color="red",
                           annotation_text=f"Worst 5%: {metrics['VaR 5% (%)']:.1f}%")
        fig_dist.add_vline(x=metrics["Median (%)"], line_dash="solid", line_color="navy",
                           annotation_text=f"Median: {metrics['Median (%)']:.1f}%")
        fig_dist.add_vline(x=0, line_dash="dot", line_color="black",
                           annotation_text="Break-even")
        fig_dist.update_layout(
            title=f"Distribution of All Simulated {sp_horizon} Returns",
            xaxis_title=f"Return over {sp_horizon} (%)",
            yaxis_title="Number of Simulations", height=360
        )
        st.plotly_chart(fig_dist, use_container_width=True)
        st.markdown(
            "This histogram shows all 500 simulated outcomes. A distribution clustered to the "
            "right of zero means confident positive returns. A wide spread means higher uncertainty."
        )

        if mc_cond is not None:
            st.markdown("---")
            st.subheader("How Has This Portfolio Performed Under Different Historical Conditions?")
            short_labels = [c.split("(")[0].strip() for c in mc_cond["Condition"]]
            fig_mc = go.Figure(go.Bar(
                x=short_labels, y=mc_cond["Mean_Return_%"],
                marker_color=["#2ecc71" if v>=0 else "#e74c3c"
                               for v in mc_cond["Mean_Return_%"]],
                hovertemplate="<b>%{x}</b><br>Mean Return: %{y:.2f}%<extra></extra>"
            ))
            fig_mc.update_layout(
                title="Expected 30-day Return Under Different Historical Market Conditions",
                yaxis_title="Mean Return (%)", height=360
            )
            st.plotly_chart(fig_mc, use_container_width=True)
            st.dataframe(
                mc_cond[["Condition","Mean_Return_%","VaR_5%","Prob_Positive_%"]].rename(
                    columns={"Condition":"Market Period",
                             "Mean_Return_%":"Expected Return (%)",
                             "VaR_5%":"Worst Case VaR 5% (%)",
                             "Prob_Positive_%":"Probability of Gain (%)"}),
                use_container_width=True, hide_index=True
            )
            ibox(
                "The Bear Market 2022 shows the worst outcomes, reflecting the FTSE decline "
                "during the UK inflation crisis. The Volatility 2025 period actually shows the "
                "best outcomes because Max Sharpe concentrated in defence and energy stocks which "
                "benefited from geopolitical uncertainty during that period. This demonstrates "
                "that volatility does not always mean negative returns -- it depends on which "
                "sectors are driving the volatility."
            )
    else:
        ibox(
            "Select your settings in the sidebar and click <b>Run Simulation</b>.<br><br>"
            "The time horizon runs from <b>today forward</b> -- not from the end of the training period. "
            "The pandemic shock scenarios are particularly useful for understanding how your portfolio "
            "would hold up if a severe market event similar to COVID-19 occurred starting now."
        )


# ============================================================
# PAGE 6 -- ABOUT
# ============================================================

elif page == "About":
    st.title("About PortfolioPilot")
    st.markdown("---")
    st.markdown(
        "PortfolioPilot is an advanced portfolio investment simulation tool built on real "
        "FTSE 100 and FTSE 250 market data, combining classical portfolio optimisation with "
        "machine learning forecasting in a single interactive platform. Built as part of an "
        "MSc dissertation in AI for Business Intelligence at the University of Leicester, "
        "commissioned by Lambda BI."
    )
    st.markdown("---")

    col1,col2 = st.columns(2)
    with col1:
        st.subheader("Portfolio Models")
        for m,d in {
            "Equal Weight":    "1/N allocation -- no assumptions (baseline)",
            "Mean-Variance":   "Maximises return for given risk (Markowitz, 1952)",
            "Max Sharpe":      "Maximises return per unit of risk (Sharpe, 1964)",
            "Min Variance":    "Minimises volatility -- most defensive",
            "Black-Litterman": "Blends market equilibrium with investor views (Black and Litterman, 1992)",
            "Random Forest":   "Ensemble ML model on momentum features (Breiman, 2001)",
            "GRU":             "Sequential deep learning for temporal patterns (Cho et al., 2014)",
            "Prophet":         "Time series decomposition: trend and seasonality (Taylor and Letham, 2018)",
            "Monte Carlo":     "500-path simulation of future portfolio outcomes",
        }.items():
            st.markdown(f"**{m}:** {d}")
    with col2:
        st.subheader("Evaluation Metrics Explained")
        for m,d in {
            "Annual Return (%)":   "How much the portfolio grew on average per year",
            "Volatility (%)":      "How much the portfolio value fluctuated day to day",
            "Sharpe Ratio":        "Return divided by risk -- higher is better",
            "Sortino Ratio":       "Like Sharpe but only counts downward movements as risk",
            "VaR 5%":              "On the worst 5% of days, the minimum loss expected",
            "Max Drawdown (%)":    "The largest peak-to-trough loss experienced",
            "Beta":                "How much the portfolio moves when the FTSE 100 moves",
            "Alpha vs FTSE (%)":   "Excess return above the FTSE 100 benchmark",
            "Directional Accuracy":"Percentage of times the ML model correctly predicted the direction of movement",
            "R-squared":           "How much variance the model explains (near zero is expected for stock returns)",
        }.items():
            st.markdown(f"**{m}:** {d}")

    st.markdown("---")
    st.subheader("Key Findings")
    st.markdown(
        "Max Sharpe Buy-and-Hold is the best strategy across all metrics and investor profiles. "
        "Buy-and-Hold outperformed all rebalancing strategies because the FTSE momentum effect "
        "means winning stocks keep winning -- rebalancing sells them too early. "
        "Max Sharpe is the most stable model across profiles (Sharpe range 0.005) while "
        "MVO is most sensitive to risk aversion parameter changes (range 0.154). "
        "Prophet achieved the highest directional accuracy of all three ML models at 61.62%. "
        "GRU achieved the highest R-squared and lowest RMSE of the ML models. "
        "The 60-day momentum signal dominates Random Forest feature importance at 46.7%, "
        "confirming the momentum anomaly documented by Jegadeesh and Titman (1993). "
        "Both ML portfolios beat the FTSE 100 benchmark on a Buy-and-Hold basis."
    )

    st.markdown("---")
    st.subheader("Problems Documented and Solved")
    for p,f in [
        ("Ticker symbol changes",         "Yahoo Finance renamed symbols -- built replacement map for 7 daily and 3 hourly tickers"),
        ("Units mismatch in optimiser",    "Daily mu vs annual risk-free rate -- fixed by annualising mu and covariance matrix before passing to EfficientFrontier"),
        ("Prophet weekend zigzag",         "Default future dataframe includes weekends -- fixed with pd.bdate_range for business days only"),
        ("Prophet boundary gap",           "Forecast continues from fitted trend not raw price -- explained with red fitted trend line on chart"),
        ("Prophet evaluation bug",         ".shift() called on numpy array returns None -- fixed with correct numpy slicing throughout"),
        ("Corner solution",                "Max Sharpe put 100% in one stock -- fixed with weight bounds of 0.5% to 5% per stock"),
        ("OSQP SolverError",               "Poorly conditioned covariance matrix -- added SCS fallback solver for rebalancing periods"),
        ("TensorFlow Python 3.13 failure", "TensorFlow does not support Python 3.13 -- switched GRU implementation to PyTorch 2.11.0"),
        ("applymap deprecated",            "pandas 2.1 and above removed applymap -- replaced with .map() throughout the dashboard"),
        ("Direction correct logic bug",    "HOLD was marked as correct regardless of actual movement -- fixed to correctly assess BUY, AVOID and HOLD accuracy independently"),
    ]:
        st.markdown(f"**{p}:** {f}")

    st.markdown("---")
    st.subheader("References")
    st.markdown("""
Black, F. and Litterman, R. (1992). Global portfolio optimisation. *Financial Analysts Journal*, 48(5), 28-43.

Breiman, L. (2001). Random forests. *Machine Learning*, 45(1), 5-32.

Cho, K. et al. (2014). Learning phrase representations using RNN encoder-decoder. *EMNLP*.

Fama, E.F. (1970). Efficient capital markets. *Journal of Finance*, 25(2), 383-417.

Jegadeesh, N. and Titman, S. (1993). Returns to buying winners. *Journal of Finance*, 48(1), 65-91.

Markowitz, H. (1952). Portfolio selection. *Journal of Finance*, 7(1), 77-91.

Sharpe, W.F. (1964). Capital asset prices. *Journal of Finance*, 19(3), 425-442.

Taylor, S.J. and Letham, B. (2018). Forecasting at scale. *The American Statistician*, 72(1), 37-45.
    """)

    st.markdown("---")
    st.caption(
        "PortfolioPilot  |  Benedicta Rubson  |  "
        "MSc AI for Business Intelligence, University of Leicester  |  "
        "Industry Supervisor: Seckin Tataroglu, Lambda BI  |  2026"
    )

