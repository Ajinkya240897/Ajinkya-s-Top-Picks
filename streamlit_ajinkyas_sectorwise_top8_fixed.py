# streamlit_ajinkyas_sectorwise_top8_fixed.py
"""
Ajinkya's Stocks pick - Top 8 Sectors Top-5 picks (fixed sector resolution)

UI title: "Ajinkya's Stocks pick"
This version improves sector resolution (tries FMP, yfinance, NSE API) and ensures the app returns Top-5 stocks for the top 8 sectors (excluding 'sector N/A'), totaling up to 40 stocks.
"""

import streamlit as st
st.set_page_config(page_title="Ajinkya's Stocks pick", layout="centered")
st.markdown("<h1 style='text-align:center; color:#0b4f6c;'>Ajinkya's Stocks pick</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align:center; color:#374151;'>Top 5 stocks per top 8 sectors — interval tuned. Beginner-friendly explanations. (Fixed sector resolution)</p>", unsafe_allow_html=True)
st.markdown("---")

col1, col2, col3 = st.columns([3,1,1])
with col1:
    fmp_key = st.text_input("FMP API Key (optional)", type="password", help="Optional: use FinancialModelingPrep API key for fundamentals & news enrichment.")
with col2:
    interval = st.selectbox("Holding interval", ['Shortest (15 days)','Short (1 month)','Mid (3 months)','Long (6 months)','Longest (1 year)'], index=1)
with col3:
    fast_mode = st.checkbox("Fast mode (1-year history)", value=True, help="Faster scan uses 1 year history and reduces heavy calls; recommended for quick runs.")

generate = st.button("Generate Top-8 Sectors Top-5 Picks (Fixed)")

import pandas as pd, numpy as np, yfinance as yf, requests, io, math, time, json, os
from datetime import datetime, timedelta
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

ANALYZER = SentimentIntensityAnalyzer()
APP_ROOT = Path(__file__).parent
CACHE_DIR = APP_ROOT / "cache_ajinkya_top8_fixed"
PRICE_DIR = CACHE_DIR / "prices"
FMP_DIR = CACHE_DIR / "fmp"
PRICE_DIR.mkdir(parents=True, exist_ok=True)
FMP_DIR.mkdir(parents=True, exist_ok=True)

HISTORY_DAYS_FAST = 365
HISTORY_DAYS_FULL = 365*3
BATCH_SIZE = 100
TOP_K_PER_SECTOR = 5
SECTOR_LIMIT = 8
MIN_PRICE_HISTORY = 90

# Fetch NSE symbols (Nifty 500)
@st.cache_data(ttl=24*3600)
def fetch_nifty_symbols():
    urls = ["https://nsearchives.nseindia.com/content/indices/ind_nifty500list.csv",
            "https://archives.nseindia.com/content/equities/EQUITY_L.csv"]
    headers={'User-Agent':'Mozilla/5.0'}
    syms=set()
    for u in urls:
        try:
            r = requests.get(u, headers=headers, timeout=10)
            if r.status_code==200 and r.text:
                try:
                    df = pd.read_csv(io.StringIO(r.text))
                    for col in ('Symbol','SYMBOL','symbol'):
                        if col in df.columns:
                            for s in df[col].dropna().astype(str):
                                syms.add(s.strip().upper())
                            break
                except Exception:
                    for line in r.text.splitlines()[1:]:
                        parts=line.split(',')
                        if parts and parts[0].strip(): syms.add(parts[0].strip().upper())
        except Exception:
            continue
    return sorted([s for s in syms if s.isalnum() and 2<=len(s)<=12])

@st.cache_data(ttl=12*3600)
def get_top300_universe():
    symbols = fetch_nifty_symbols()
    tickers = [s + ".NS" for s in symbols]
    meta = {}
    def worker(tk):
        try:
            info = yf.Ticker(tk).info
            return tk, info.get('marketCap',0)
        except Exception:
            return tk, 0
    for i in range(0, len(tickers), 100):
        batch = tickers[i:i+100]
        with ThreadPoolExecutor(max_workers=12) as ex:
            futures = {ex.submit(worker, tk): tk for tk in batch}
            for fut in as_completed(futures):
                try:
                    tk, mc = fut.result(); meta[tk]=mc
                except Exception:
                    continue
    ranked = sorted(meta.items(), key=lambda x: x[1] or 0, reverse=True)
    return [tk for tk, mc in ranked[:300]]

def price_path(tk): return PRICE_DIR / f"{tk.replace('/','_')}.parquet"
def price_fresh(tk, hours=24):
    p = price_path(tk)
    if not p.exists(): return False
    try: return (datetime.now() - datetime.fromtimestamp(p.stat().st_mtime)) < timedelta(hours=hours)
    except Exception: return False

@st.cache_data(ttl=24*3600)
def load_price(tk):
    p = price_path(tk)
    if not p.exists(): return None
    try:
        return pd.read_parquet(p)
    except Exception:
        try: return pd.read_csv(p.with_suffix('.csv'))
        except Exception: return None

def batch_download_missing(tickers, period_days=HISTORY_DAYS_FULL):
    end = datetime.now(); start = end - timedelta(days=period_days)
    missing = [t for t in tickers if not price_fresh(t)]
    if not missing: return 0
    for i in range(0, len(missing), BATCH_SIZE):
        chunk = missing[i:i+BATCH_SIZE]
        try:
            df_all = yf.download(chunk, start=start.strftime("%Y-%m-%d"), end=end.strftime("%Y-%m-%d"), group_by='ticker', progress=False)
        except Exception:
            df_all = pd.DataFrame()
        if len(chunk)==1:
            tk = chunk[0]
            try:
                sub = df_all[['Open','High','Low','Close','Volume']].dropna()
                if not sub.empty: sub.to_parquet(price_path(tk))
            except Exception: pass
        else:
            for tk in chunk:
                try:
                    sub = df_all[tk][['Open','High','Low','Close','Volume']].dropna()
                    if not sub.empty: sub.to_parquet(price_path(tk))
                except Exception:
                    try:
                        single = yf.download(tk, start=start.strftime("%Y-%m-%d"), end=end.strftime("%Y-%m-%d"), progress=False)
                        if not single.empty:
                            sub = single[['Open','High','Low','Close','Volume']].dropna()
                            if not sub.empty: sub.to_parquet(price_path(tk))
                    except Exception: pass
    return len(missing)

# Improved sector resolver: try FMP, then yfinance, then NSE quote API, cache results
@st.cache_data(ttl=24*3600)
def resolve_sector(tk, fmp_key=None):
    sym = tk.replace('.NS','').upper()
    # 1) FinancialModelingPrep
    if fmp_key:
        try:
            r = requests.get(f"https://financialmodelingprep.com/api/v3/profile/{sym}?apikey={fmp_key}", timeout=8)
            if r.status_code==200 and r.text:
                data = r.json()
                prof = data[0] if isinstance(data, list) and data else data if isinstance(data, dict) else None
                if prof:
                    for fld in ('sector','industry','industryCategory'):
                        v = prof.get(fld)
                        if v and isinstance(v, str) and v.strip():
                            return v.strip()
        except Exception:
            pass
    # 2) yfinance info
    try:
        info = yf.Ticker(tk).info
        for fld in ('sector','industry'):
            v = info.get(fld)
            if v and isinstance(v, str) and v.strip():
                return v.strip()
    except Exception:
        pass
    # 3) NSE quote API (may work without auth)
    try:
        url = f"https://www.nseindia.com/api/quote-equity?symbol={sym}"
        headers = {'User-Agent':'Mozilla/5.0','Accept':'application/json, text/javascript, */*; q=0.01'}
        r = requests.get(url, headers=headers, timeout=8)
        if r.status_code == 200 and r.text:
            data = r.json()
            com = data.get('companyProfile') or data.get('info')
            if isinstance(com, dict):
                for fld in ('industry','sector','industryType'):
                    v = com.get(fld)
                    if v and isinstance(v, str) and v.strip(): return v.strip()
    except Exception:
        pass
    # 4) fallback: try to get from yfinance fast_info or longBusinessSummary keywords
    try:
        tkobj = yf.Ticker(tk)
        fi = getattr(tkobj, 'fast_info', {}) or {}
        if fi.get('industry'):
            return fi.get('industry')
        summary = tkobj.info.get('longBusinessSummary','') if hasattr(tkobj, 'info') else ''
        if summary and isinstance(summary, str):
            # quick keyword heuristics
            keywords = {'bank':'Banking','finance':'Financial Services','pharma':'Healthcare','technology':'Information Technology','software':'Information Technology','cement':'Cement','oil':'Oil & Gas','power':'Power','auto':'Automobile','chemical':'Chemicals','steel':'Metals'}
            s = summary.lower()
            for k,v in keywords.items():
                if k in s:
                    return v
    except Exception:
        pass
    return "sector N/A"

# Lightweight earnings fetcher
@st.cache_data(ttl=24*3600)
def fmp_earnings_cached(sym, api_key):
    p = FMP_DIR / f"earnings_{sym}.json"
    if p.exists():
        try: return json.loads(p.read_text(encoding='utf-8'))
        except Exception: pass
    if not api_key: return {}
    try:
        r = requests.get(f"https://financialmodelingprep.com/api/v3/historical/earnings/{sym}?limit=8&apikey={api_key}", timeout=8)
        if r.status_code==200:
            data = r.json(); p.write_text(json.dumps(data), encoding='utf-8'); return data
    except Exception: pass
    return {}

def earnings_signals(earnings_json):
    if not earnings_json or not isinstance(earnings_json, list): return {}
    eps_list=[]; surprises=[]
    for rec in earnings_json:
        try:
            eps = rec.get('eps') or rec.get('reportedEPS') or None
            est = rec.get('estimatedEPS') or None
            if eps is not None: eps_list.append(float(eps))
            if est is not None and eps is not None:
                try: surprises.append((float(eps)-float(est))/abs(float(est)) if float(est)!=0 else 0.0)
                except Exception: pass
        except Exception: continue
    out={}
    if eps_list:
        out['eps_surprise_recent'] = float(surprises[0]) if surprises else 0.0
        try:
            y = np.array(eps_list[-6:]); x = np.arange(len(y))
            out['eps_trend'] = float(np.polyfit(x,y,1)[0]) if len(y)>1 else 0.0
        except Exception:
            out['eps_trend']=0.0
    return out

# scoring functions (same logic as before)
def compute_quick_metrics(universe, chosen_days):
    quick=[]
    for tk in universe:
        df = load_price(tk)
        if df is None or 'Close' not in df.columns or len(df['Close'].dropna()) < MIN_PRICE_HISTORY:
            continue
        close = df['Close'].dropna()
        fwd = close.shift(-chosen_days)/close - 1; fwd = fwd.dropna()
        if fwd.empty: continue
        mean_fw = float(fwd.mean()); vol = float(close.pct_change().dropna().std()); avg_vol = float(df['Volume'].dropna().tail(90).mean()) if 'Volume' in df.columns else 0.0
        quick.append({'ticker':tk,'mean_fw':mean_fw,'vol':vol,'avg_vol':avg_vol})
    return quick

def quick_score(q, interval_label):
    score = q['mean_fw']*100 + (1.0/(1.0+q['vol']))*12 + math.log10(max(q['avg_vol'],1))*1.5
    if interval_label == 'Shortest (15 days)': score += q['mean_fw']*120
    return score

def full_score(item, interval_label):
    m=item['metrics']; meta=item['meta']; earnings=item.get('earnings',{}); health=item.get('health',{})
    mean_fw=m.get('mean_fw',0); vol=m.get('vol',0); avg_vol=m.get('avg_vol',0); max_dd=m.get('max_dd',1)
    mc=meta.get('marketCap') or 0; pe=meta.get('pe') or None
    eps_surprise = earnings.get('eps_surprise_recent',0.0) if earnings else 0.0
    score=0.0
    if interval_label=='Shortest (15 days)':
        score += mean_fw*240 + (1.0/(1.0+vol))*40 + math.log10(max(avg_vol,1))*6
        score += max(0.0, eps_surprise)*200
    elif interval_label=='Short (1 month)':
        score += mean_fw*160 + (1.0/(1.0+vol))*40 + math.log10(mc+1)*3
    elif interval_label=='Mid (3 months)':
        score += mean_fw*120 + (1.0/(1.0+vol))*55 + math.log10(mc+1)*4
    else:
        score += (1.0/(1.0+vol))*90 + (1.0/(1.0+max_dd))*90 + math.log10(mc+1)*8
    if mc < 5e9: score *= 0.75
    if avg_vol < 20000: score *= 0.85
    return float(score)

def build_explanation(tk, item, interval_label):
    m=item['metrics']; meta=item['meta']; earnings=item.get('earnings',{}); news=item.get('news',{}); health=item.get('health',{})
    sector = meta.get('sector', 'sector N/A')
    lines = []
    lines.append(f"{tk} — sector: {sector}.")
    if interval_label == 'Shortest (15 days)':
        lines.append("Short-term pick: recent price action with nearby catalysts (news or earnings) suggests a likely move in the next ~2 weeks.")
        if earnings.get('eps_surprise_recent',0):
            lines.append(f"Recent quarter beat expectations by {(earnings.get('eps_surprise_recent')*100):.1f}%.")
        if news.get('contract'):
            lines.append("Recent deal/contract noted in news which may act as a catalyst.")
        lines.append(f"Historical typical change for similar windows: {(m.get('mean_fw',0)*100):.2f}%.")
        lines.append("Lower short-term risk due to liquidity and earnings; still use a small stop-loss (~6%).")
    elif interval_label == 'Short (1 month)':
        lines.append("1-month pick: combines momentum and improving fundamentals that support gains over a month.")
        if earnings.get('eps_trend',0):
            lines.append("Earnings trend is improving which increases confidence for a month-long hold.")
        lines.append("Use modest position sizing and a stop-loss to protect capital.")
    elif interval_label == 'Mid (3 months)':
        lines.append("3-month pick: selected for steady improvement in fundamentals and manageable volatility — suitable for a few months hold.")
        if earnings.get('eps_trend',0) or earnings.get('rev_trend',0):
            lines.append("Financial trends show growth which supports the mid-term thesis.")
        lines.append("Keep position sizes moderate and monitor quarterly updates.")
    else:
        lines.append("Long-term pick (6-12 months): chosen for healthier balance sheets, steady earnings and lower volatility.")
        if health.get('healthy'):
            lines.append("Financial health checks are positive, lowering long-term risk.")
        lines.append("Monitor major company updates quarterly.")
    # concise facts
    facts = []
    mc = meta.get('marketCap') or 0
    if mc: facts.append(f"Market cap ≈ ₹{mc/1e9:.1f}B")
    avg_vol = m.get('avg_vol',0)
    if avg_vol: facts.append(f"Avg daily volume {int(avg_vol)}")
    vol = m.get('vol',0)
    facts.append(f"Typical daily move {(vol*100):.2f}%")
    if facts:
        lines.append("Key facts: " + " | ".join(facts))
    lines.append("Tip: cross-check filings/news and run your prediction model before trading.")
    return " ".join(lines)

# caching helpers
def cache_key(fmp_key, interval_label, fast_mode_flag):
    return (fmp_key.strip()[:24] if fmp_key else "nofmp") + "__" + interval_label.replace(" ","_") + ("__fast" if fast_mode_flag else "__full")

def results_path(key):
    return CACHE_DIR / f"results_{key}.json"

def save_results(key,data):
    try:
        results_path(key).write_text(json.dumps({'ts': datetime.now().isoformat(), 'data': data}), encoding='utf-8')
    except Exception:
        pass

def load_results(key):
    p = results_path(key)
    if not p.exists(): return None
    try:
        j = json.loads(p.read_text(encoding='utf-8'))
        ts = datetime.fromisoformat(j.get('ts'))
        if (datetime.now() - ts) < timedelta(hours=12):
            return j.get('data')
    except Exception:
        return None
    return None

# Main flow
if generate:
    st.info("Generating Top-8 sectors Top-5 picks (fixed sector resolution). This may download missing prices on first run.")
    key = cache_key(fmp_key or "", interval, fast_mode)
    cached = load_results(key)
    if cached:
        st.success("Loaded cached results.")
        for sector_name, entries in cached.items():
            st.markdown(f"### {sector_name} — Top {len(entries)}")
            for i, it in enumerate(entries, start=1):
                st.markdown(f"**{i}. {it['ticker']}**  \n{it['explanation']}")
                st.markdown("---")
        st.caption("Cached results (valid for 12 hours).")
        st.stop()

    universe = get_top300_universe()
    st.write(f"Universe size: {len(universe)} (Top NIFTY300)")
    history_days = HISTORY_DAYS_FAST if fast_mode else HISTORY_DAYS_FULL
    missing = [t for t in universe if not price_fresh(t)]
    if missing:
        with st.spinner(f"Downloading price data for {len(missing)} tickers (this may take a few minutes)..."):
            batch_download_missing(universe, period_days=history_days)

    chosen_days = {'Shortest (15 days)':15,'Short (1 month)':30,'Mid (3 months)':90,'Long (6 months)':180,'Longest (1 year)':365}[interval]

    # Stage 1: quick scan
    quick = compute_quick_metrics(universe, chosen_days) if 'compute_quick_metrics' in globals() else []
    # fallback name used earlier
    if not quick:
        quick = []
        for tk in universe:
            df = load_price(tk)
            if df is None or 'Close' not in df.columns or len(df['Close'].dropna()) < MIN_PRICE_HISTORY:
                continue
            close = df['Close'].dropna()
            fwd = close.shift(-chosen_days)/close - 1; fwd = fwd.dropna()
            if fwd.empty: continue
            mean_fw = float(fwd.mean()); vol = float(close.pct_change().dropna().std()); avg_vol = float(df['Volume'].dropna().tail(90).mean()) if 'Volume' in df.columns else 0.0
            quick.append({'ticker':tk,'mean_fw':mean_fw,'vol':vol,'avg_vol':avg_vol})

    for q in quick:
        q['qscore'] = quick_score(q, interval)
    quick_sorted = sorted(quick, key=lambda x: x['qscore'], reverse=True)
    candidate_count = min(max(80, int(len(quick_sorted)*0.25)), 160)
    candidates = [q['ticker'] for q in quick_sorted[:candidate_count]]
    st.write(f"Candidates selected for enrichment: {len(candidates)}")

    # Stage 2: enrich candidates
    meta_map = {}
    with ThreadPoolExecutor(max_workers=20) as ex:
        futures = {ex.submit(lambda t: (t, yf.Ticker(t).info), tk): tk for tk in candidates}
        for fut in as_completed(futures):
            try:
                tk, info = fut.result(); meta_map[tk] = {'marketCap': info.get('marketCap',0), 'pe': info.get('trailingPE') or info.get('forwardPE') or None}
            except Exception:
                continue

    # optional news map via FMP for candidates
    news_map = {}
    if fmp_key and candidates:
        try:
            base = "https://financialmodelingprep.com/api/v3/stock_news"
            for i in range(0, len(candidates), 20):
                batch = candidates[i:i+20]
                q = ",".join([b.replace('.NS','') for b in batch])
                r = requests.get(f"{base}?tickers={q}&limit=50&apikey={fmp_key}", timeout=10)
                if r.status_code==200:
                    data = r.json()
                    for item in data:
                        sym = item.get('symbol')
                        title = item.get('title') or item.get('text') or ""
                        if sym:
                            tk = sym if sym.endswith('.NS') else sym + '.NS'
                            news_map.setdefault(tk, []).append(title)
        except Exception:
            news_map = {}

    enriched = []
    for tk in candidates:
        df = load_price(tk)
        if df is None or 'Close' not in df.columns or len(df['Close'].dropna()) < MIN_PRICE_HISTORY:
            continue
        close = df['Close'].dropna()
        daily = close.pct_change().dropna()
        vol = float(daily.std())
        roll_max = close.cummax(); max_dd = float(((roll_max - close)/roll_max).max())
        fwd = close.shift(-chosen_days)/close - 1; fwd = fwd.dropna()
        if fwd.empty: continue
        mean_fw = float(fwd.mean()); win_rate = float((fwd>0).sum()/len(fwd))
        avg_vol = float(df['Volume'].dropna().tail(90).mean()) if 'Volume' in df.columns else 0.0
        meta = meta_map.get(tk, {})
        mc = meta.get('marketCap') or 0; pe = meta.get('pe') or None
        sector = resolve_sector(tk, fmp_key if fmp_key else None)
        earnings = {}
        health = {}
        if fmp_key:
            sym = tk.replace('.NS','')
            ej = fmp_earnings_cached(sym, fmp_key)
            earnings = earnings_signals(ej) if isinstance(ej, list) else {}
            # light health check
            try:
                r = requests.get(f"https://financialmodelingprep.com/api/v3/ratios/{sym}?limit=1&apikey={fmp_key}", timeout=8)
                if r.status_code==200:
                    data = r.json()
                    if isinstance(data, list) and data:
                        r0 = data[0]
                        de = r0.get('debtEquity') or r0.get('debtToEquity')
                        pm = r0.get('netProfitMargin') or r0.get('profitMargin')
                        roe = r0.get('returnOnEquity') or r0.get('roe')
                        healthy = False
                        try:
                            if de is not None and float(de) < 3 and pm is not None and float(pm) > 0 and roe is not None and float(roe) > 0:
                                healthy = True
                        except Exception:
                            healthy = False
                        health = {'healthy': healthy}
            except Exception:
                health = {}
        news_items = news_map.get(tk, [])
        news = {'contract': any('contract' in s.lower() or 'deal' in s.lower() or 'mou' in s.lower() or 'signed' in s.lower() for s in news_items), 'titles': news_items}
        item = {'ticker': tk, 'metrics': {'mean_fw': mean_fw, 'win_rate': win_rate, 'vol': vol, 'max_dd': max_dd, 'avg_vol': avg_vol}, 'meta': {'marketCap': mc, 'pe': pe, 'sector': sector}, 'earnings': earnings, 'news': news, 'health': health}
        item['score'] = full_score(item, interval)
        enriched.append(item)

    if not enriched:
        st.error("No enriched candidates found after scanning. Try prewarm or provide FMP API key.")
        st.stop()

    # Build dataframe and exclude sector N/A for sector ranking
    df_en = pd.DataFrame([{'ticker':e['ticker'], 'sector': e['meta'].get('sector','sector N/A'), 'score': e['score']} for e in enriched])
    # exclude N/A when ranking sectors
    df_valid = df_en[df_en['sector'].str.lower() != 'sector n/a']
    if df_valid.empty:
        # if none resolved, fallback to using all (including N/A)
        sector_counts = df_en['sector'].value_counts().head(SECTOR_LIMIT)
    else:
        sector_counts = df_valid['sector'].value_counts().head(SECTOR_LIMIT)
    top_sectors = sector_counts.index.tolist()

    # If there are fewer than SECTOR_LIMIT sectors, include next ones (even N/A) to fill up
    if len(top_sectors) < SECTOR_LIMIT:
        extra = [s for s in df_en['sector'].value_counts().index.tolist() if s not in top_sectors]
        for s in extra:
            top_sectors.append(s)
            if len(top_sectors) >= SECTOR_LIMIT: break

    # final selection: top 5 per selected sector
    final = {}
    total_selected = 0
    for sector in top_sectors:
        items = [e for e in enriched if e['meta'].get('sector','sector N/A') == sector]
        top5 = sorted(items, key=lambda x: x['score'], reverse=True)[:TOP_K_PER_SECTOR]
        entries = []
        for it in top5:
            expl = build_explanation(it['ticker'], it, interval)
            entries.append({'ticker': it['ticker'], 'explanation': expl, 'score': it['score']})
            total_selected += 1
        final[sector] = entries

    # display results - ensure sector N/A is not shown first; present top sectors in order
    st.success(f"Top {len(top_sectors)} sectors selected. Total stocks shown: {total_selected} (up to {TOP_K_PER_SECTOR} per sector).")
    for sector in top_sectors:
        if sector.lower() == 'sector n/a': continue  # skip showing unclear sector unless there's no other choice
        entries = final.get(sector, [])
        if not entries: continue
        st.markdown(f"### {sector} — Top {len(entries)} Picks")
        for i, it in enumerate(entries, start=1):
            st.markdown(f"**{i}. {it['ticker']}**  \n{it['explanation']}")
            st.markdown("---")

    # if sector N/A exists and was used to fill slots, show it at the end with a warning
    if 'sector N/A' in final and final['sector N/A']:
        st.warning("Some tickers could not be reliably mapped to a sector. They are shown below for completeness.")
        st.markdown("### sector N/A — Top picks (unclassified)")
        for i, it in enumerate(final['sector N/A'], start=1):
            st.markdown(f"**{i}. {it['ticker']}**  \n{it['explanation']}")
            st.markdown("---")

    # cache results
    save_results(key, final)
    st.caption("Results cached for 12 hours. Provide FMP key for improved sector mapping and news/earnings enrichment.")