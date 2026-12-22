"""v48 합성 테스트: 원출처 이벤트(source_events) · 실적일 보완(common.next_earnings_date) · 리포트 순서 · 이벤트 백테스트. 네트워크 없음."""
import json
import os
import tempfile
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

import common
import easy_report as er
import event_backtest as eb
import push_logs
import report_layout as rl
import source_events as se

FAIL = []


def ck(name, cond):
    print(("OK   " if cond else "FAIL ") + name)
    if not cond:
        FAIL.append(name)


def boom(*a, **k):
    raise OSError("network down")


KST, UTC = se.KST, timezone.utc
now = datetime(2026, 12, 22, 7, 43, tzinfo=KST)

# ---- 1. 공식 일정
cal = se.load_calendar()
ck("일정 파일: 날짜가 모두 유효한 평일, 중복 없음", all(len(v) == len(set(v)) and all(pd.Timestamp(d).weekday() < 5 for d in v) for v in cal["dates"].values()))
ck("일정 파일: 2027년 FOMC 8회·CPI/고용/PPI/PCE/GDP/JOLTS 각 12회", all(sum(d.startswith("2027") for d in cal["dates"][k]) == n for k, n in
   dict(FOMC=8, CPI=12, NFP=12, PPI=12, PCE=12, GDP=12, JOLTS=12).items()))
ev = se.scheduled_events(cal, now)
ck("12/23 PCE·GDP 가 한국시간 22:30 으로 잡힘", {e["type"] for e in ev if e["when_kst"].strftime("%m-%d %H:%M") == "12-23 22:30"} == {"PCE", "GDP"})
ck("서머타임: 7월 CPI 21:30 / 1월 22:30, FOMC 는 다음날 새벽", se.release_time("2027-07-14", "08:30").hour == 21 and se.release_time("2027-01-13", "08:30").hour == 22
   and se.release_time("2027-01-27", "14:00").strftime("%m-%d %H") == "01-28 04")
ck("이미 지난 발표는 빠짐", not any(e["type"] == "PCE" for e in se.scheduled_events(cal, datetime(2026, 12, 23, 23, 0, tzinfo=KST), days=5)))
man = [{"date": pd.Timestamp("2026-12-23"), "days_left": 1, "desc": "미국 11월 PCE 물가"}, {"date": pd.Timestamp("2026-12-24"), "days_left": 2, "desc": "조기 폐장"}]
m = se.merge_events(man, ev, now)
ck("수동 일정과 합치기: 같은 지표 중복 제거, 다른 일정은 유지, 날짜순", sum("PCE" in r["desc"] for r in m) == 1 and any("조기 폐장" in r["desc"] for r in m) and [r["date"] for r in m] == sorted(r["date"] for r in m))
ck("다음 큰 일정 한 줄", "내일 12/23 22:30" in (se.next_line(ev, now) or ""))
ck("일정이 바닥나기 전 경고, 여유 있으면 없음", se.calendar_warning(cal, "2026-12-22") is None and "FOMC" in (se.calendar_warning(cal, "2027-11-20") or ""))
ck("깨진 일정 파일에도 예외 없음", se.load_calendar("/nonexistent") == {} and se.scheduled_events({}, now) == [] and "읽지 못함" in se.calendar_warning({}, now.date()))

# ---- 2. SEC
def sub(sym, rows, cik=1):
    k = ["form", "acceptanceDateTime", "items", "accessionNumber"]
    return json.dumps({"cik": str(cik), "tickers": [sym], "filings": {"recent": {x: [r[i] for r in rows] for i, x in enumerate(k)}, "files": []}})


utc_rows = [("8-K", "2026-12-21T21:20:05.000Z", "2.02,9.01", "0001-26-1"), ("4", "2026-12-22T01:30:00.000Z", "", "0001-26-2"), ("8-K", "2026-12-21T14:00:00.000Z", "5.02", "0001-26-3")]
et_rows = [("8-K", "2026-12-21T16:20:05.000Z", "2.02,9.01", "0001-26-1"), ("4", "2026-12-21T20:30:00.000Z", "", "0001-26-2")]
a, b = se.parse_submissions(sub("MU", utc_rows), "MU"), se.parse_submissions(sub("MU", et_rows), "MU")
ck("접수시각: UTC·동부 표기를 데이터로 판별해 같은 시각으로 통일", a[0]["published"] == b[0]["published"] == datetime(2026, 12, 21, 21, 20, 5, tzinfo=UTC))
ck("내부자 보고(4) 같은 대상 외 양식은 제외", [x["form"] for x in a] == ["8-K", "8-K"])
ck("회사번호가 틀려 다른 종목이 오면 통째로 버림", se.parse_submissions(sub("ZZZ", utc_rows), "MU") == [])
ck("빈 응답·깨진 JSON 에도 예외 없음", se.parse_submissions(b"", "MU") == [] and se.parse_submissions("{}", "MU") == [])
ck("공시 이름: 실적이 첨부보다 앞, 제출 지연 구분", se.filing_label("8-K", ["9.01", "2.02"])[0] == "earnings" and se.filing_label("NT 10-Q", [])[0] == "late" and se.filing_label("6-K", [])[0] == "other")
calls = []
def sec_fail(u):
    calls.append(u); raise OSError("403")
ck("SEC 가 막히면 3번에서 멈추고 빈 결과", se.fetch_filings(list(se.SEC_CIK), now, sec_fail, lambda s: None) == [] and len(calls) == 3)

# ---- 3. 뉴스
def rss(items):
    return ("<rss><channel>" + "".join(f"<item><title>{t}</title><link>{l}</link>{f'<pubDate>{d}</pubDate>' if d else ''}</item>" for t, l, d in items) + "</channel></rss>").encode()


D = "Mon, 21 Dec 2026 20:00:00 GMT"
ck("RSS: 시각 없는 항목 제외, 깨진 XML 은 []", len(se.parse_rss(rss([("a", "http://x/1", D), ("b", "http://x/2", None)]))) == 1 and se.parse_rss(b"<rss") == [])
for t, want in [("House passes AI chip export controls bill", "policy"), ("Fed officials signal another rate hike", "rates"), ("Micron tops earnings estimates", "earnings"),
                ("Analyst upgrades AMD to overweight", "rating"), ("Murata says capacitor orders exceed capacity", "supply"), ("Cute dog wins show", "other")]:
    ck(f"분류 {want}: {t[:32]}", se.classify(t)[0] == want)
ck("소문 표시", se.classify("OpenAI is reportedly in talks to raise debt")[1] and not se.classify("Micron reports record revenue")[1])
ck("종목 찾기: 단어 일부는 무시(Micron≠Microns, Intel≠Intelligence)", se.match_symbols("Nvidia and Micron rise") == ["NVDA", "MU"] and se.match_symbols("Artificial Intelligence in microns") == [])


def news_get(u):
    if "s=MU" in u:
        return rss([("Micron tops earnings estimates", "http://y/mu?src=rss", D), ("Best dividend stocks", "http://y/div", D)])
    if "federalreserve" in u:
        return rss([("Federal Reserve issues FOMC statement", "http://fed/1", D), ("Board announces approval of application", "http://fed/2", D)])
    if "cnbc" in u:
        return rss([("House passes AI chip export controls bill", "http://c/1", D), ("Micron tops earnings estimates", "http://c/dup", D), ("Old Fed news", "http://c/old", "Mon, 07 Dec 2026 20:00:00 GMT")])
    raise OSError("blocked")


drv = {"indexes": {"SOXX": {"weights": {"MU": .07, "AMD": .09, "NVDA": .06}, "attr": {"asof": pd.Timestamp("2026-12-21"), 1: {"est": -.012, "contrib": {"MU": -.0045, "AMD": .002, "NVDA": -.001}}}}}}
g = {s: pd.DataFrame({"up": [1, 0], "down": [0, 1]}, index=pd.to_datetime(["2026-12-20", "2026-11-01"])) for s in ("MU", "AMD", "NVDA")}
with tempfile.TemporaryDirectory() as d:
    kw = dict(price_date="2026-12-21", log_dir=d, getter=news_get, sec_getter=lambda u: sub("MU", utc_rows, 723125) if "0000723125" in u else b"{}", grades_fetch=lambda s: g, sleeper=lambda s: None)
    r = se.collect(drv, now, **kw)
    kinds = [(e["symbol"], e["kind"], e["category"]) for e in r["events"]]
    ck("수집: 공시 2·연준 1·뉴스 2(중복 제목·무관 기사·오래된 기사 제외)", sorted(kinds) == sorted([("MU", "filing", "earnings"), ("MU", "filing", "people"), ("_MARKET", "fed", "rates"), ("_MARKET", "news", "policy"), ("MU", "news", "earnings")]))
    p = os.path.join(d, se.EVENT_LOG)
    df = pd.read_csv(p)
    ck("기록: 열 구성, 처음 본 시각 있음, 언론 제목은 저장 안 함", list(df.columns) == se.EVENT_COLUMNS and df["first_seen_utc"].notna().all() and "tops earnings" not in open(p, encoding="utf-8").read())
    before = open(p, encoding="utf-8").read()
    r2 = se.collect(drv, now + timedelta(hours=3), **kw)
    ck("같은 이벤트를 다시 봐도 추가·수정 없음", r2["logged"] == 0 and open(p, encoding="utf-8").read() == before)
    ck("push 충돌 합치기: 같은 날 같은 종목 이벤트가 하나로 줄지 않음", len(push_logs.merge_log_frames(df.iloc[:3], df)) == len(df))
    dead = se.collect(drv, now, price_date="2026-12-21", log_dir=d, getter=boom, sec_getter=boom, grades_fetch=boom, sleeper=lambda s: None)
    ck("전 출처가 죽어도 예외 없이 빈 결과", dead["events"] == [] and dead["grades"] is None)
    ck("drivers 가 없어도 동작", isinstance(se.collect(None, now, **kw)["events"], list))
    open(p, "w").write("\x00 broken")
    ck("깨진 기록 파일은 치우고 새로 씀", se.append_events(r["events"], "2026-12-21", now.astimezone(UTC), d) == 5 and any("corrupt" in x for x in os.listdir(d)))

w = se.why_section(r, drv, translate=lambda ts: [f"번역:{t}" for t in ts])
ck("무슨 일 섹션: 가장 크게 움직인 종목부터, 공시가 뉴스보다 먼저, 번역·링크·단정 금지 문구", w.index("MU") < w.index("AMD") and "공시" in w.split("AMD")[0] and "번역:House" in w and "<a href=" in w and "원인으로 확정된 것 아님" in w)
ck("의견: 최근 7일만 집계", "상향 3건" in w and "하향 0건" in w)
ck("소식이 없으면 섹션 생략, 깨진 입력에도 None", se.why_section({"events": []}, drv) is None and se.why_section("x", 3) is None)
evil = [{**r["events"][0], "kind": "news", "title": "<b>x</b> & y", "ref": 'http://a/"><script>'}]
ck("외부 제목·링크의 HTML 은 무력화", "<script>" not in se.why_section({"events": evil}, drv) and "&lt;b&gt;" in se.why_section({"events": evil}, drv))

# ---- 4. 실적일 보완
with tempfile.TemporaryDirectory() as d:
    json.dump({"earnings": {"dates": {"AAPL": "2027-02-04", "NVDA": None}}}, open(os.path.join(d, "drivers_state.json"), "w"))
    f = lambda t, r: common.next_earnings_date(t, r, d)
    ck("수동 실적일이 안 지났으면 그대로", f("AAPL", "2026-10-20") == "2026-10-29")
    ck("지났으면 캘린더 값, 캘린더에도 없으면 수동값 유지", f("AAPL", "2026-12-22") == "2027-02-04" and f("NVDA", "2026-12-22") == "2026-11-17" and f("QQQ", "2026-12-22") is None)
    ck("상태 파일이 없어도 예외 없음", common.next_earnings_date("AAPL", "2026-12-22", "/nonexistent") == "2026-10-29")
ck("기존 실적 임박 경고 동작 유지", "D-0" in common.earnings_proximity_warning("NVDA", 5, "2026-11-17") and common.earnings_proximity_warning("QQQ", 5, "2026-11-17") is None)

# ---- 5. 리포트 순서
it = {"ticker": "SOXL", "direction": 1, "benchmark": "SMH", "price": 58.3, "price_date": "2026-12-21", "ret5": .1, "drawdown": -.3, "vol": 1.0, "up_prob": 55., "edge": 1., "signal": {"status": "insufficient"}}
S = {"scalp": {"horizon_days": 1, "items": [it]}}
evs = se.merge_events([], ev, now)
risk = {"_drivers": drv, "_events": r, "_next_event": se.next_line(ev, now)}
base = er.build_sections(S, [], [], None, evs, None, ["Stocks rise"], now, risk=risk)
en = lambda u: json.dumps([[["x", ""]]])
out = rl.restyle(base, S, risk, now, headlines=["Stocks rise"], translate_getter=en)
pos = lambda k: next((i for i, s in enumerate(out) if k in s), 99)
ck("순서: 한눈 요약 → 무슨 일 → 일정 → 상세", pos("한눈 요약") == 0 < pos("무슨 일이 있었나") < pos("앞으로 14일 일정") < pos("내 위험 상황판") < 99)
ck("일정은 접지 않고 다음 큰 일정이 요약에 들어감", "<blockquote" not in out[pos("앞으로 14일 일정")] and "다음 큰 일정" in out[0])
ck("뉴스가 '무슨 일'에 있으면 헤드라인 섹션은 생략", pos("헤드라인") == 99)
old = rl.restyle(base, S, {"_drivers": drv}, now, headlines=["Stocks rise"], translate_getter=en)
ck("이벤트를 못 받은 날은 기존 헤드라인 섹션이 남음", any("헤드라인" in s for s in old) and not any("무슨 일이 있었나" in s for s in old))
nums = [int(s.split("<b>")[1].split(".")[0]) for s in out if s.split("<b>")[1:2] and s.split("<b>")[1].split(".")[0].isdigit()]
ck("섹션 번호가 1부터 이어짐", nums == list(range(1, len(nums) + 1)))

# ---- 6. 이벤트 백테스트: 심어 둔 효과는 찾고, 없는 효과는 채택하지 않는다
rng = np.random.default_rng(7)
idx = pd.bdate_range("2021-01-01", periods=1500)
dates = {"FOMC": [str(x.date()) for x in idx[30::31]], "CPI": [str(x.date()) for x in idx[10::21]], "NFP": [str(x.date()) for x in idx[17::21]]}
ret = rng.standard_normal(1500) * .02
fd = idx.isin(pd.to_datetime(dates["FOMC"]))
ret[fd] *= 2.5
px = {t: pd.Series(100 * np.exp(np.cumsum(ret * k)), index=idx) for t, k in (("SOXL", 1.5), ("SMH", 1.0))}
F = eb.event_flags(idx, dates, [])
ck("이벤트 표시는 발표 전날 행에 붙음", bool(F["FOMC"].iloc[29]) and not F["FOMC"].iloc[30])
mk = lambda s, items: {"published": datetime.fromisoformat(s).replace(tzinfo=se.NY).astimezone(UTC), "items": items, "form": "8-K"}
F2 = eb.event_flags(pd.bdate_range("2026-12-14", periods=5), {}, [mk("2026-12-16T16:05:00", ["2.02"]), mk("2026-12-17T18:30:00", ["2.02"]), mk("2026-12-17T19:00:00", ["5.02"])])
ck("실적 공시: 실행 시각(17:40) 전에 나온 것만, 그 뒤 공시는 다음 거래일로", list(F2["EARN"]) == [False, False, True, False, False] and list(F2["FILING"]) == [False, False, False, False, True])
txt, res = eb.run(px, dates, [])
ck("심어 둔 FOMC 크기 효과를 찾아냄", res["adopt"]["FOMC"])
ck("효과가 없는 CPI·NFP 는 채택 안 함", not res["adopt"]["CPI"] and not res["adopt"]["NFP"])
ck("이벤트 0건이면 조용히 생략", "표본 부족" in txt and not res["adopt"]["EARN"])
s1 = pd.Series(.02, index=idx)
rr = pd.Series(ret, index=idx).shift(-1)
g1 = eb.compare(rr, s1, F["FOMC"])
cut = rr.copy(); cut.iloc[1000:] *= 3
g2 = eb.compare(cut, s1, F["FOMC"])
ck("미래 수익률을 바꿔도 이전 예측 점수는 그대로(룩어헤드 없음)", np.allclose(g1["cand"].iloc[:700], g2["cand"].iloc[:700]))

print("\n전체 통과" if not FAIL else f"\n실패 {len(FAIL)}: {FAIL}")
raise SystemExit(1 if FAIL else 0)
