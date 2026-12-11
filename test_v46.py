"""test_v46.py — 23x5 대응 + 모의투자 규칙 검증: 합성 데이터, 네트워크 없음."""
import json, os, tempfile
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

import common as cm
import paper_trade as pt
import session_shadow as ss

ET = ZoneInfo("America/New_York")
fails = []
def ck(name, cond):
    print(("PASS " if cond else "FAIL ") + name)
    if not cond:
        fails.append(name)

# ---- 1) 일봉 가드: 23x5 야간(21:00 ET~)에 생기는 '내일 날짜' 봉 제거
df = pd.DataFrame({"Close": [1.0, 2.0, 3.0]}, index=pd.to_datetime(["2026-12-09", "2026-12-10", "2026-12-11"]))
ck("목 22:00 ET: 금(12/11) 봉은 미래 → 제거", len(cm.drop_partial_us_bar(df, datetime(2026, 12, 10, 22, 0, tzinfo=ET))) == 2)
ck("금 10:00 ET: 오늘 장중 봉 제거(기존 동작)", len(cm.drop_partial_us_bar(df, datetime(2026, 12, 11, 10, 0, tzinfo=ET))) == 2)
ck("금 17:00 ET: 모두 유지", len(cm.drop_partial_us_bar(df, datetime(2026, 12, 11, 17, 0, tzinfo=ET))) == 3)
ck("목 19:17 ET(평소 실행 시각): 금 봉 제거", cm.drop_partial_us_bar(df, datetime(2026, 12, 10, 19, 17, tzinfo=ET)).index[-1] == pd.Timestamp("2026-12-10"))
dtz = df.copy(); dtz.index = dtz.index.tz_localize("America/New_York")
ck("시간대 붙은 인덱스도 처리", len(cm.drop_partial_us_bar(dtz, datetime(2026, 12, 10, 22, 0, tzinfo=ET))) == 2)
ck("None/빈 표 그대로", cm.drop_partial_us_bar(None) is None and len(cm.drop_partial_us_bar(pd.DataFrame({"Close": []}))) == 0)

# ---- 2) 세션 분류
ix = pd.DatetimeIndex(["2026-12-06 21:00", "2026-12-07 03:30", "2026-12-07 04:00", "2026-12-07 09:30",
                       "2026-12-07 15:30", "2026-12-07 16:00", "2026-12-07 21:00", "2026-12-11 21:00"]).tz_localize(ET)
lb = ss.label_sessions(pd.DataFrame({"Close": 1.0}, index=ix))
ck("일 21:00 → 월 거래일·야간", lb["trade_date"].iloc[0] == pd.Timestamp("2026-12-07") and lb["session"].iloc[0] == "on")
ck("03:30 야간 · 04:00 프리 · 09:30 정규 · 16:00 애프터",
   list(lb["session"].iloc[1:6]) == ["on", "pre", "rth", "rth", "post"])
ck("월 21:00 → 화 거래일", lb["trade_date"].iloc[6] == pd.Timestamp("2026-12-08"))
ck("금 21:00 → 다음 월 거래일", lb["trade_date"].iloc[7] == pd.Timestamp("2026-12-14"))

# ---- 3) 합성 30분봉 → 요약
def synth(day, prev_close, on_px, pre_px, rth_o, rth_c, hi_extra=0.0):
    d = pd.Timestamp(day)
    prev = d - pd.offsets.BDay(1)
    t = list(pd.date_range(prev + pd.Timedelta(hours=21), d + pd.Timedelta(hours=3, minutes=30), freq="30min")) + \
        list(pd.date_range(d + pd.Timedelta(hours=4), d + pd.Timedelta(hours=9), freq="30min")) + \
        list(pd.date_range(d + pd.Timedelta(hours=9, minutes=30), d + pd.Timedelta(hours=15, minutes=30), freq="30min"))
    px = []
    for x in t:
        m = x.hour * 60 + x.minute
        px.append(on_px if (m >= 1200 or m < 240) else pre_px if m < 570 else None)
    rth = [p for p in px if p is None]
    k = len(rth)
    path = iter(np.linspace(rth_o, rth_c, k))
    px = [next(path) if p is None else p for p in px]
    b = pd.DataFrame({"Open": px, "High": px, "Low": px, "Close": px, "Volume": 100.0}, index=pd.DatetimeIndex(t).tz_localize(ET))
    daily = pd.DataFrame({"Open": [prev_close, rth_o], "High": [prev_close, max(rth_o, rth_c) * (1 + hi_extra)],
                          "Low": [prev_close, min(rth_o, rth_c)], "Close": [prev_close, rth_c]}, index=[prev, d])
    return b, daily
b, dl = synth("2026-12-08", 100, 102, 103, 104, 101)
rows = ss.summarize("TST", b, dl, datetime(2026, 12, 8, 18, 0, tzinfo=ET))
ck("요약 1행", len(rows) == 1)
r = rows[0]
ck("야간 수익률 +2% · 프리 +3%", abs(r["on_ret"] - 0.02) < 1e-9 and abs(r["pre_ret"] - 0.03) < 1e-9)
ck("정규장 시가 104 → 종가 101", r["rth_open"] == 104 and abs(r["rth_close"] - 101) < 1e-9 and r["rth_ret"] < 0)
ck("일봉=정규장이면 오염 표시 없음", r["d_hi_out"] is False and r["d_lo_out"] is False and abs(r["d_open_gap_bp"]) < 1e-6)
b2, dl2 = synth("2026-12-08", 100, 102, 103, 104, 101, hi_extra=0.02)
ck("일봉 고가가 정규장 밖이면 오염 표시", ss.summarize("TST", b2, dl2, datetime(2026, 12, 8, 18, 0, tzinfo=ET))[0]["d_hi_out"] is True)
ck("정규장 마감 전이면 기록 안 함", ss.summarize("TST", b, dl, datetime(2026, 12, 8, 15, 0, tzinfo=ET)) == [])
ck("빈 데이터/열 부족 → 조용히 빈 목록", ss.summarize("X", None, dl, datetime.now(ET)) == [] and
   ss.summarize("X", pd.DataFrame({"Close": [1.0]}), dl, datetime.now(ET)) == [])

with tempfile.TemporaryDirectory() as td:
    p = os.path.join(td, "s.csv")
    ss.append_rows(p, rows); out = ss.append_rows(p, rows)
    ck("재실행 중복 없음", len(out) == 1 and list(pd.read_csv(p).columns) == ss.COLS)
    def bad_fetch(sym, iv):
        raise RuntimeError("api down")
    df_, txt = ss.run(os.path.join(td, "logs"), os.path.join(td, "rep"), tickers=["A"], fetch=bad_fetch, now_et=datetime(2026, 12, 8, 18, 0, tzinfo=ET))
    ck("API 실패 → 예외 없이 '기록 없음'", df_ is None and "아직 기록 없음" in txt)
    many = [dict(rows[0], trade_date=str(d.date())) for d in pd.bdate_range("2026-12-07", periods=5)]
    ck("20건 미만 경고", "못 믿음" in ss.audit_text(pd.DataFrame(many)))

# ---- 4) 모의투자 규칙
R = json.load(open("paper/rules.json", encoding="utf-8"))
ok = {"SPY": 0.30, "QQQ": 0.10, "TSM": 0.08, "AVGO": 0.08, "AMD": 0.05, "MU": 0.03, "SMH": 0.06}
ck("v46 목표안 통과", pt.check_order(ok, R) == [])
ck("Day11 주문(반도체 43%)은 위반", any("semis" in x for x in pt.check_order({"TSM": .1, "AVGO": .1, "AMD": .08, "MU": .05, "SMH": .1, "SPY": .1}, R)))
ck("단일 종목 12% 위반", any("NVDA" in x for x in pt.check_order({"NVDA": .12, "SPY": .5}, R)))
ck("현금 50% 위반(투자 50% < 60%)", any("하한" in x for x in pt.check_order({"SPY": .4, "AAPL": .08}, R)))
ck("낙폭 -9%면 투자 70% 위반, 50% 통과",
   any("상한" in x for x in pt.check_order({"SPY": .4, "QQQ": .3}, R, drawdown=-0.09)) and pt.check_order({"SPY": .4, "QQQ": .1}, R, drawdown=-0.09) == [])
ck("규칙 파일 없으면 검사 안 함", pt.check_order({"NVDA": 0.9}, {}) == [])

idx = pd.bdate_range("2026-12-01", "2026-12-18")
P = {"SPY": 100.0, "QQQ": 200.0, "SMH": 300.0, "AAA": 10.0}
def fetch(sym, start):
    return pd.Series(P[sym], index=idx) if sym in P else None
with tempfile.TemporaryDirectory() as td:
    pdir, rdir = os.path.join(td, "paper"), os.path.join(td, "rep")
    os.makedirs(pdir)
    json.dump(R, open(os.path.join(pdir, "rules.json"), "w"))
    json.dump([{"decided_at": "2026-12-10T15:00:00Z", "targets": {"AAA": 0.5}, "note": "시행 전"},
               {"decided_at": "2026-12-11T15:00:00Z", "targets": {"AAA": 0.5}, "note": "위반"}],
              open(os.path.join(pdir, "orders_pending.json"), "w"))
    st, row, txt = pt.run(pdir, rdir, fetch=fetch)
    rej = json.load(open(os.path.join(pdir, "orders_rejected.json")))
    ck("시행일 전 주문은 예외로 체결", "AAA" in st["positions"])
    ck("시행일 이후 위반 주문은 보관·미체결", len(rej) == 1 and rej[0]["note"] == "위반" and json.load(open(os.path.join(pdir, "orders_pending.json"))) == [])
    ck("상태 문구에 현금 반영 기준·위반 알림", "SPY50" in txt and "규칙 위반" in txt)

print("\n" + ("✅ test_v46 전부 통과" if not fails else f"❌ 실패 {len(fails)}건: {fails}"))
raise SystemExit(1 if fails else 0)
