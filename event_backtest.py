"""
event_backtest.py — 이벤트를 알면 다음날을 더 잘 맞히나? (v48, 읽기 전용: 예측 로그를 건드리지 않음)

질문 두 개를 따로 잰다 (기준일 T 종가 뒤, 매일 실행되는 시각에 이미 아는 정보만 사용)
  A. 크기: 다음날(T+1) 흔들림 예측에 이벤트 정보를 더하면 나아지나?
  B. 방향: 이벤트 전날에 산 다음날 수익률이 평소와 다른가? (방향 모델에 피처로 넣을 가치가 있는지의 1차 검사)

이벤트 (결과를 보기 전에 고정)
  FOMC / CPI / NFP : T+1 이 공식 발표일 (일정은 미리 공개됨)
  EARN             : 반도체 대형주(EARN_NAMES)의 실적 8-K(항목 2.02)가 T 16:00~17:40(동부)에 접수됨 → 매일 실행 시각에 이미 공개
  FILING           : 같은 종목의 그 밖의 8-K 가 T 의 실행 시각 전 24시간 안에 접수됨
크기 비교 방법
  기준 예측 = 기존 변동성 후보(ewma, gjr)에 '지금까지의 평균 과소/과대 비율'만 곱해 보정한 값
  후보 예측 = 같은 방식이되 이벤트 있는 날/없는 날의 비율을 따로 구해 곱한 값. 비율은 T 이전 자료로만 계산하고 표본이 적으면 1쪽으로 당긴다(SHRINK).
  점수 = QLIKE(낮을수록 좋음). 차이의 95% 구간은 20일 블록 부트스트랩.
채택 규칙 (사전 고정): SOXL 과 SMH 모두, ewma·gjr 두 기준 모두에서 95% 구간이 0보다 크면 '그림자 후보'로 실전 기록을 시작한다. 하나라도 아니면 채택하지 않는다.
한계: EARN_NAMES 는 지금의 대형주 목록이라 과거로 갈수록 선택 편향이 있다. 백테스트이며 실전 성적이 아니다.

실행: python event_backtest.py [출력폴더=reports] [시작=2021-01-01]
"""
import json
import os
import sys
import time
from datetime import timedelta

import numpy as np
import pandas as pd

import risk_model as rm
import source_events as se
from backtest_vol import block_boot_mean, qlike

EARN_NAMES = ["NVDA", "AMD", "AVGO", "MU", "INTC", "QCOM", "TXN", "AMAT", "LRCX", "KLAC"]
EVENTS = ["FOMC", "CPI", "NFP", "EARN", "FILING"]
TICKERS = ["SOXL", "SMH"]
SHRINK, WARMUP, MIN_EVENTS, BLOCK = 20, 250, 10, 20
RUN_ET = (17, 40)


def vol_path(close, kind):
    """각 T 에서 다음날 일변동성 예측(그날까지의 종가만 사용)."""
    out = pd.Series(np.nan, index=close.index)
    for i in range(130, len(close)):
        c = close.iloc[max(0, i - 760):i + 1]
        v = rm.ewma_vol(c) if kind == "ewma" else rm.gjr_vol(c, 1)
        if v:
            out.iloc[i] = v / np.sqrt(rm.TD)
    return out


def event_flags(index, cal_dates, filings):
    """index(거래일) 별 이벤트 여부. cal_dates: {종류:[날짜]}, filings: [{published(UTC), items, form}]"""
    idx = pd.DatetimeIndex(index).normalize()
    f = pd.DataFrame(False, index=index, columns=EVENTS)
    nxt = pd.Series(list(idx[1:]) + [pd.NaT], index=index)
    for k in ("FOMC", "CPI", "NFP"):
        f[k] = nxt.isin(set(pd.to_datetime(cal_dates.get(k, [])))).values
    pos = {d: i for i, d in enumerate(idx)}
    ei, fi = f.columns.get_loc("EARN"), f.columns.get_loc("FILING")
    for x in filings:
        if x["form"] != "8-K":
            continue
        et = x["published"].astimezone(se.NY)
        run = et.replace(hour=RUN_ET[0], minute=RUN_ET[1], second=0, microsecond=0)
        day = pd.Timestamp(et.date())
        if "2.02" in x["items"]:
            if day in pos and et.hour >= 16 and et <= run:
                f.iat[pos[day], ei] = True
        else:
            d = day if et <= run else day + pd.Timedelta(days=1)
            if d in pos:                      # 휴일·주말 접수분은 세지 않는다
                f.iat[pos[d], fi] = True
    return f


def compare(ret_next, sigma, flag, warmup=WARMUP, shrink=SHRINK):
    """기준 보정 vs 이벤트별 보정의 QLIKE. 전부 과거 자료로만 비율을 계산한다. DataFrame[flag, base, cand, gain]"""
    d = pd.DataFrame({"r": ret_next, "s": sigma, "f": flag}).dropna()
    d = d[(d["s"] > 0) & (d["r"].abs() > 1e-6) & (d["r"].abs() < rm.SPLIT_SUSPECT)]
    z2 = (d["r"] / d["s"]).values ** 2
    f = d["f"].astype(bool).values
    # T 시점에는 T→T+1 수익률을 모른다 → 비율은 바로 앞 행(T-1→T)까지만 사용
    cum = np.concatenate([[0.0], np.cumsum(z2)])
    n = np.arange(len(z2) + 1)
    ce, ne = np.concatenate([[0.0], np.cumsum(z2 * f)]), np.concatenate([[0], np.cumsum(f)])
    rows = []
    for i in range(warmup, len(z2)):
        k = cum[i] / n[i]
        s_, c_ = (ce[i], ne[i]) if f[i] else (cum[i] - ce[i], n[i] - ne[i])
        m = (s_ + shrink * k) / (c_ + shrink)
        r, s = abs(d["r"].iloc[i]), d["s"].iloc[i]
        b, c = float(qlike(r, s * np.sqrt(k))), float(qlike(r, s * np.sqrt(m)))
        rows.append((d.index[i], f[i], b, c, b - c))
    return pd.DataFrame(rows, columns=["date", "flag", "base", "cand", "gain"])


def direction(ret_next, flag, seed=0, nb=2000):
    """이벤트 전날과 평소의 다음날 평균 수익률 차이와 95% 구간."""
    d = pd.DataFrame({"r": ret_next, "f": flag}).dropna()
    a, b = d.loc[d["f"].astype(bool), "r"].values, d.loc[~d["f"].astype(bool), "r"].values
    if len(a) < MIN_EVENTS or len(b) < MIN_EVENTS:
        return None
    rng = np.random.default_rng(seed)
    bs = rng.choice(a, (nb, len(a))).mean(1) - np.array([rng.choice(b, len(b)).mean() for _ in range(nb)])
    return {"n": len(a), "diff": float(a.mean() - b.mean()), "lo": float(np.percentile(bs, 2.5)), "hi": float(np.percentile(bs, 97.5)),
            "up": float((a > 0).mean()), "up_other": float((b > 0).mean()), "absr": float(np.median(np.abs(a)) / np.median(np.abs(b)))}


def run(closes, cal_dates, filings, out_dir=None, notes=()):
    lines = ["이벤트가 다음날 예측에 도움이 되나 (백테스트, 실전 성적 아님)"] + [f"※ {n}" for n in notes]
    res = {"size": {}, "direction": {}, "adopt": {}}
    ok = {e: [] for e in EVENTS + ["ANY"]}
    for t, c in closes.items():
        c = rm._clean_close(c)
        ret = np.log(c).diff().shift(-1)
        F = event_flags(c.index, cal_dates, filings)
        F["ANY"] = F[["FOMC", "CPI", "NFP", "EARN"]].any(axis=1)
        lines.append(f"\n[{t}] {c.index[0].date()}~{c.index[-1].date()} {len(c)}거래일")
        sig = {k: vol_path(c, k) for k in ("ewma", "gjr")}
        for e in EVENTS + ["ANY"]:
            dr = direction(ret, F[e])
            if dr is None:
                lines.append(f"  {e:6s} 이벤트 {int(F[e].sum())}건 — 표본 부족, 생략")
                ok[e].append(False)
                continue
            res["direction"][f"{t}|{e}"] = dr
            sizes = []
            for k, s in sig.items():
                g = compare(ret, s, F[e])
                m, lo, hi = block_boot_mean(g["gain"].values, BLOCK)
                res["size"][f"{t}|{e}|{k}"] = {"gain": m, "lo": lo, "hi": hi, "n": len(g), "n_event": int(g["flag"].sum()), "base": float(g["base"].mean())}
                ok[e].append(bool(lo > 0))
                sizes.append(f"{k} {m:+.4f} [{lo:+.4f},{hi:+.4f}]")
            sg = "0과 구분됨" if dr["lo"] > 0 or dr["hi"] < 0 else "0과 구분 안 됨"
            lines.append(f"  {e:6s} n={dr['n']:3d} | 크기: 평소의 {dr['absr']:.2f}배, QLIKE 개선 {' · '.join(sizes)}"
                         f" | 방향: 평균 차이 {dr['diff'] * 100:+.2f}%p [{dr['lo'] * 100:+.2f},{dr['hi'] * 100:+.2f}] {sg}, 상승비율 {dr['up'] * 100:.0f}% vs {dr['up_other'] * 100:.0f}%")
    lines.append("\n채택 판정(사전 규칙: 두 종목 × 두 기준 모두 95% 구간 > 0)")
    for e, v in ok.items():
        res["adopt"][e] = bool(len(v) == 2 * len(closes) and all(v))
        lines.append(f"  {e:6s} {'통과 → 그림자 후보' if res['adopt'][e] else '미통과'} ({sum(v)}/{2 * len(closes)})")
    lines.append(f"※ 방향 비교는 {len(res['direction'])}개를 동시에 본 것이라 우연히 하나쯤 '구분됨'이 나올 수 있음")
    text = "\n".join(lines) + "\n"
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "event_backtest.txt"), "w", encoding="utf-8") as f:
            f.write(text)
        with open(os.path.join(out_dir, "event_backtest.json"), "w", encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False, indent=1)
    return text, res


def filing_history(symbols, start):
    """종목별 과거 8-K 전체(오래된 분할 파일 포함). (filings, 문제 목록)"""
    out, notes = [], []
    since = pd.Timestamp(start, tz="UTC").to_pydatetime() - timedelta(days=5)
    for s in symbols:
        try:
            d = json.loads(se._sec_get(se.SEC_URL.format(se.SEC_CIK[s])))
            rows = se.parse_submissions(d, s, {"8-K"})
            if not rows:
                notes.append(f"{s} 공시 없음/종목 불일치")
                continue
            for p in d["filings"].get("files") or []:
                if str(p.get("filingTo", "")) < str(since.date()):
                    continue
                time.sleep(0.2)
                rows += se.parse_filings(json.loads(se._sec_get("https://data.sec.gov/submissions/" + p["name"])), s, int(d["cik"]), {"8-K"})
            rows = [r for r in rows if r["published"] >= since]
            out += rows
            if not rows or min(r["published"] for r in rows) > since + timedelta(days=200):
                notes.append(f"{s} 공시 이력이 시작일까지 없음")
        except Exception as e:
            notes.append(f"{s} 공시 조회 실패 {type(e).__name__} {getattr(e, 'code', '')}")
        time.sleep(0.2)
    return out, notes


def main(argv):
    import common as cm
    out_dir = argv[1] if len(argv) > 1 else "reports"
    start = argv[2] if len(argv) > 2 else "2021-01-01"
    closes = {}
    for t in TICKERS:
        d = cm.fetch_ticker_data(t, start_date=start)
        if d is not None and len(d):
            closes[t] = d["Close"].ffill().dropna()
    if len(closes) < len(TICKERS):
        print("시세를 받지 못해 중단")
        return 1
    filings, notes = filing_history(EARN_NAMES, start)
    notes.append(f"8-K {len(filings)}건({len({f['symbol'] for f in filings})}/{len(EARN_NAMES)}종목), 실적 항목 {sum('2.02' in f['items'] for f in filings)}건")
    print(run(closes, se.load_calendar()["dates"], filings, out_dir, notes)[0])
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
