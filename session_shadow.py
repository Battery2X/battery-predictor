"""
session_shadow.py — v46: 23x5(2026-12-06~) 세션 분리 섀도 기록 + 일봉 오염 감사.
모델·라벨·임계값을 건드리지 않는다(읽기·기록만) → 검증 시계 영향 없음.

하는 일 (매일 predict.yml 에서 실행, 실패해도 조용히 건너뜀)
1) 30분봉(prepost=True)을 받아 거래일별로 세션을 나눈다(미 동부 기준).
   - 야간 on  : 20:00~04:00 (20:00 이후 체결은 '다음 거래일'로 배정 — 거래소 규칙과 같게)
   - 프리 pre : 04:00~09:30
   - 정규 rth : 09:30~16:00
   - 애프터 post: 16:00~20:00
2) 거래일마다 전일 정규장 종가 대비 야간·프리 수익률, 정규장 시가→종가 수익률 등을 logs/session_shadow.csv 에 쌓는다.
   (같은 거래일·종목은 마지막 값으로 덮어써서 재실행해도 중복 없음)
3) 같은 날의 일봉(1d)과 30분봉 정규장 값을 비교해 '일봉에 야간·장외 체결이 섞였는지' 표시한다.
   - d_hi_out / d_lo_out: 일봉 고가·저가가 정규장 범위를 0.1% 넘게 벗어남 → 일봉 High/Low 기반 피처 오염 의심
   - d_open_gap_bp: 일봉 시가와 정규장 첫 30분봉 시가 차이(bp)
4) 표본이 쌓이면 '야간·프리 수익률 부호 → 정규장 시가→종가 부호' 적중률을 참고로 보고한다(20건 미만은 못 믿음 표시).

실행: python session_shadow.py daily [logs] [reports]
"""
import os
import sys

import numpy as np
import pandas as pd

ET = "America/New_York"
BASE = ["SPY", "QQQ", "SMH", "NVDA", "AAPL", "TSLA", "AMD", "AVGO", "TSM", "MU"]
COLS = ["trade_date", "ticker", "prev_close", "on_n", "on_last", "on_ret", "on_vol",
        "pre_n", "pre_last", "pre_ret", "rth_n", "rth_open", "rth_close", "rth_hi", "rth_lo", "rth_ret",
        "d_open", "d_high", "d_low", "d_close", "d_open_gap_bp", "d_close_gap_bp", "d_hi_out", "d_lo_out", "run_at"]
OUT_TOL = 0.001          # 일봉 고저가 정규장 범위를 0.1% 넘게 벗어나면 '섞임 의심'
MIN_TRUST = 20           # 이 미만이면 적중률을 못 믿음


def _to_et(idx):
    idx = pd.DatetimeIndex(idx)
    if idx.tz is None:                      # 시간대 정보가 없으면 UTC 로 간주
        idx = idx.tz_localize("UTC")
    return idx.tz_convert(ET)


def default_fetch(sym, interval):
    import yfinance as yf
    if interval == "1d":
        return yf.download(sym, period="1mo", interval="1d", progress=False, multi_level_index=False, auto_adjust=False)
    return yf.download(sym, period="5d", interval=interval, prepost=True, progress=False, multi_level_index=False, auto_adjust=False)


def label_sessions(bars):
    """30분봉(시작 시각 기준) → trade_date·session 열 추가. 20:00 ET 이후 봉은 다음 '평일'로 배정."""
    b = bars.copy()
    et = _to_et(b.index)
    mins = et.hour * 60 + et.minute
    day = pd.DatetimeIndex(et.date)
    nxt = day + pd.offsets.BDay(1)
    b["trade_date"] = np.where(mins >= 20 * 60, nxt, day)
    b["trade_date"] = pd.to_datetime(b["trade_date"])
    sess = np.select([(mins >= 20 * 60) | (mins < 4 * 60), mins < 9 * 60 + 30, mins < 16 * 60],
                     ["on", "pre", "rth"], default="post")
    b["session"] = sess
    return b


def summarize(sym, bars, daily, now_et):
    """한 종목 → 거래일별 행 목록. 정규장이 끝난(16:00 ET 지난) 거래일만."""
    if bars is None or len(bars) == 0 or daily is None or len(daily) == 0:
        return []
    need = {"Open", "High", "Low", "Close"}
    if not need.issubset(bars.columns) or not need.issubset(daily.columns):
        print(f"⚠️ [{sym}] 시세 열 부족 — 건너뜀")
        return []
    b = label_sessions(bars.dropna(subset=["Close"]))
    d = daily.dropna(subset=["Close"]).copy()
    d.index = pd.DatetimeIndex(d.index).tz_localize(None).normalize() if pd.DatetimeIndex(d.index).tz is not None \
        else pd.DatetimeIndex(d.index).normalize()
    today = pd.Timestamp(now_et.date())
    rows = []
    for td, g in b.groupby("trade_date"):
        td = pd.Timestamp(td)
        if td > today or (td == today and now_et.hour < 16):
            continue                                    # 정규장 미완료
        r = g[g.session == "rth"]
        prev = d[d.index < td]
        if len(r) == 0 or len(prev) == 0:
            continue
        pc = float(prev["Close"].iloc[-1])
        on, pre = g[g.session == "on"], g[g.session == "pre"]
        row = {"trade_date": str(td.date()), "ticker": sym, "prev_close": pc,
               "on_n": len(on), "on_last": float(on["Close"].iloc[-1]) if len(on) else np.nan,
               "on_vol": float(on["Volume"].sum()) if len(on) and "Volume" in on else np.nan,
               "pre_n": len(pre), "pre_last": float(pre["Close"].iloc[-1]) if len(pre) else np.nan,
               "rth_n": len(r), "rth_open": float(r["Open"].iloc[0]), "rth_close": float(r["Close"].iloc[-1]),
               "rth_hi": float(r["High"].max()), "rth_lo": float(r["Low"].min())}
        row["on_ret"] = row["on_last"] / pc - 1 if pc > 0 else np.nan
        row["pre_ret"] = row["pre_last"] / pc - 1 if pc > 0 else np.nan
        row["rth_ret"] = row["rth_close"] / row["rth_open"] - 1
        if td in d.index:
            dd = d.loc[td]
            row.update({"d_open": float(dd["Open"]), "d_high": float(dd["High"]), "d_low": float(dd["Low"]), "d_close": float(dd["Close"])})
            row["d_open_gap_bp"] = (row["d_open"] / row["rth_open"] - 1) * 1e4
            row["d_close_gap_bp"] = (row["d_close"] / row["rth_close"] - 1) * 1e4
            row["d_hi_out"] = bool(row["d_high"] > row["rth_hi"] * (1 + OUT_TOL))
            row["d_lo_out"] = bool(row["d_low"] < row["rth_lo"] * (1 - OUT_TOL))
        rows.append(row)
    return rows


def append_rows(path, rows):
    new = pd.DataFrame(rows).reindex(columns=COLS)
    if os.path.exists(path):
        try:
            old = pd.read_csv(path)
            new = pd.concat([old, new], ignore_index=True)
        except Exception as e:
            print(f"⚠️ {path} 읽기 실패({e}) — 새로 씀")
    new = new.drop_duplicates(["trade_date", "ticker"], keep="last").sort_values(["trade_date", "ticker"])
    new.reindex(columns=COLS).to_csv(path, index=False)
    return new


def audit_text(df):
    if df is None or len(df) == 0:
        return "🌙 23x5 세션 섀도: 아직 기록 없음"
    L = [f"🌙 23x5 세션 섀도 기록 {df['trade_date'].min()}~{df['trade_date'].max()} · {len(df)}행 (모델 입력 아님)"]
    post = df[df["trade_date"] >= "2026-12-07"]
    if len(post):
        has_on = (post["on_n"] > 0).mean() * 100
        L.append(f"- 야간봉이 실제로 잡힌 비율 {has_on:.0f}% (0%면 데이터 벤더가 야간 세션을 아직 안 줌)")
        for c, name in (("d_hi_out", "일봉 고가"), ("d_lo_out", "일봉 저가")):
            if c in post and post[c].notna().any():
                L.append(f"- {name}가 정규장 범위 밖: {post[c].fillna(False).astype(bool).mean() * 100:.0f}% → 높으면 High/Low 피처 오염 의심")
        if post["d_close_gap_bp"].notna().any():
            L.append(f"- 일봉 종가 vs 정규장 마지막 30분봉 종가 |차이| 중간값 {post['d_close_gap_bp'].abs().median():.1f}bp")
    for c, name in (("on_ret", "야간"), ("pre_ret", "프리")):
        s = df[[c, "rth_ret"]].dropna()
        s = s[(s[c] != 0) & (s["rth_ret"] != 0)]
        n = len(s)
        if n:
            hit = (np.sign(s[c]) == np.sign(s["rth_ret"])).mean() * 100
            tag = " ⚠️ 표본 20건 미만 — 못 믿음" if n < MIN_TRUST else ""
            L.append(f"- {name} 수익률 부호 → 정규장(시가→종가) 같은 방향 {hit:.0f}% (n={n}){tag}")
    return "\n".join(L)


def run(log_dir="logs", report_dir="reports", tickers=None, fetch=None, now_et=None):
    fetch = fetch or default_fetch
    now_et = now_et or pd.Timestamp.now(tz=ET)
    tickers = tickers or BASE
    try:
        import json
        st = json.load(open(os.path.join("paper", "state.json"), encoding="utf-8"))
        tickers = list(dict.fromkeys(list(tickers) + list(st.get("positions", {}))))
    except Exception:
        pass
    rows = []
    stamp = str(pd.Timestamp.now(tz="UTC").tz_localize(None))
    for t in tickers:
        try:
            rows += [dict(r, run_at=stamp) for r in summarize(t, fetch(t, "30m"), fetch(t, "1d"), now_et)]
        except Exception as e:
            print(f"⚠️ [{t}] 세션 섀도 실패({e}) — 건너뜀")
    os.makedirs(log_dir, exist_ok=True)
    path = os.path.join(log_dir, "session_shadow.csv")
    df = append_rows(path, rows) if rows else (pd.read_csv(path) if os.path.exists(path) else None)
    txt = audit_text(df)
    os.makedirs(report_dir, exist_ok=True)
    with open(os.path.join(report_dir, "session_audit.txt"), "w", encoding="utf-8") as f:
        f.write(txt + "\n")
    print(txt)
    return df, txt


if __name__ == "__main__":
    a = sys.argv
    if len(a) > 1 and a[1] == "daily":
        run(a[2] if len(a) > 2 else "logs", a[3] if len(a) > 3 else "reports")
    else:
        print(__doc__)
