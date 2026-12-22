"""
source_events.py — 원출처 이벤트 수집 (v48): 공식 경제 일정 · SEC 공시 · 뉴스 제목 · 애널리스트 의견 변경

왜: SAVE 같은 서비스가 보여 주는 정보(일정·속보·공시·종목 연결)를 그 서비스에서 긁지 않고 원출처에서 직접 받는다.
원칙 (검증 시계 영향 없음)
- 방향 모델의 입력이 아니다. 피처·임계값·학습·예측 로그(predictions_*.csv)는 건드리지 않는다. 용도는 표시와 기록뿐이다.
- 모든 외부 호출은 실패·빈 응답·형식 변경에서 조용히 빈 결과를 돌려준다. 계산 함수는 순수 함수라 합성 데이터로 검증한다.
- 기록에는 '우리가 처음 본 시각(first_seen_utc)'을 남기고 뒤에서 고치지 않는다 → 나중에 미래정보 없이 검증할 수 있다.
- 저장소가 공개이므로 언론사 뉴스는 제목을 저장하지 않는다(링크·분류만). 제목은 텔레그램 표시에만 쓴다.
- 같은 날 나온 소식을 가격 옆에 보여 줄 뿐, '그 소식 때문에 움직였다'고 단정하지 않는다.

출처
- 일정: market_calendar.json (연준·BLS·BEA 공식 연간 일정)
- 공시: https://data.sec.gov/submissions/CIK##########.json (키 불필요, 초당 10회 이하)
- 뉴스: 야후 종목별 RSS, CNBC·WSJ RSS / 연준 보도자료 RSS
"""
import csv
import hashlib
import html
import json
import os
import re
import time
import urllib.request
import xml.etree.ElementTree as ET
from collections import Counter
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from zoneinfo import ZoneInfo

import pandas as pd

NY, KST, UTC = ZoneInfo("America/New_York"), ZoneInfo("Asia/Seoul"), timezone.utc
CALENDAR_FILE = "market_calendar.json"
EVENT_LOG = "source_events.csv"
# run_date·ticker·horizon_days·price_date 는 push_logs 의 행 단위 합치기와 맞추기 위한 열이다.
# ticker 에는 이벤트 고유번호를 넣고(같은 날 같은 종목의 여러 이벤트가 하나로 합쳐지지 않게), 실제 종목은 symbol 에 둔다.
EVENT_COLUMNS = ["run_date", "ticker", "horizon_days", "price_date", "symbol", "kind", "category", "official", "rumor",
                 "published_utc", "first_seen_utc", "ref"]

# SEC 고유번호(CIK). 응답의 tickers 에 해당 종목이 없으면 그 응답은 버린다(번호가 틀려도 엉뚱한 회사 공시가 섞이지 않음).
SEC_CIK = {
    "NVDA": 1045810, "AMD": 2488, "AVGO": 1730168, "MU": 723125, "INTC": 50863, "QCOM": 804328, "TXN": 97476,
    "AMAT": 6951, "LRCX": 707549, "KLAC": 319201, "MRVL": 1835632, "ADI": 6281, "NXPI": 1413447, "MPWR": 1280452,
    "TSM": 1046179, "ASML": 937966, "AAPL": 320193, "MSFT": 789019, "GOOGL": 1652044, "AMZN": 1018724,
    "META": 1326801, "TSLA": 1318605,
}
SEC_URL = "https://data.sec.gov/submissions/CIK{:010d}.json"
SEC_FORMS = {"8-K", "8-K/A", "6-K", "10-Q", "10-K", "NT 10-Q", "NT 10-K"}
SEC_ITEMS = {      # 앞에 있을수록 먼저 표시
    "4.02": ("restate", "과거 재무제표 신뢰 불가"), "1.03": ("distress", "파산·법정관리"), "1.05": ("cyber", "사이버 사고"),
    "2.02": ("earnings", "실적 발표"), "5.02": ("people", "임원·이사 변경"), "2.05": ("restructure", "구조조정"),
    "2.06": ("restructure", "자산 손상"), "2.01": ("deal", "인수·매각 완료"), "1.01": ("deal", "주요 계약 체결"),
    "1.02": ("deal", "주요 계약 종료"), "2.03": ("funding", "신규 차입"), "3.02": ("funding", "신주 발행"),
    "7.01": ("disclosure", "투자자 공개자료"), "8.01": ("disclosure", "기타 중요 사항"),
}
NEWS_FEEDS = [("CNBC", "https://search.cnbc.com/rs/search/combinedcms/view.xml?partnerId=wrss01&id=19854910"),
              ("CNBC", "https://search.cnbc.com/rs/search/combinedcms/view.xml?partnerId=wrss01&id=10000664"),
              ("WSJ", "https://feeds.content.dowjones.io/public/rss/RSSMarketsMain")]
FED_FEED = "https://www.federalreserve.gov/feeds/press_all.xml"
YAHOO_FEED = "https://feeds.finance.yahoo.com/rss/2.0/headline?s={}&region=US&lang=en-US"

NAMES = {
    "NVDA": r"nvidia", "AMD": r"\bamd\b|advanced micro", "AVGO": r"broadcom", "MU": r"\bmicron\b", "INTC": r"\bintel\b",
    "QCOM": r"qualcomm", "TXN": r"texas instruments", "AMAT": r"applied materials", "LRCX": r"\blam research", "KLAC": r"\bkla\b",
    "MRVL": r"marvell", "ADI": r"analog devices", "NXPI": r"\bnxp\b", "MPWR": r"monolithic power", "TSM": r"\btsmc\b|taiwan semi",
    "ASML": r"\basml\b", "AAPL": r"\bapple\b", "MSFT": r"microsoft", "GOOGL": r"alphabet|google", "AMZN": r"\bamazon\b",
    "META": r"\bmeta\b(?! ?analysis)", "TSLA": r"\btesla\b",
}
CATEGORY_RULES = [      # 위에서부터 처음 맞는 분류 하나
    ("policy", r"export (control|curb|ban|restriction|rule)|tariff|sanction|antitrust|senate|house (passes|vote|bill)|congress|white house|commerce department|lawsuit|probe|investigat|regulat"),
    ("rates", r"\bfed\b|fomc|federal reserve|rate (hike|cut)|interest rate|treasury yield|10-year|inflation|\bcpi\b|\bpce\b|\bppi\b|jobs report|payroll"),
    ("earnings", r"earnings|results|revenue|guidance|outlook|forecast|profit|quarter|eps\b"),
    ("rating", r"upgrade|downgrade|price target|initiat\w+ coverage|overweight|underweight|analyst"),
    ("supply", r"capacity|shortage|supply|fab\b|foundry|\bhbm\b|\bdram\b|data ?cent(er|re)|orders?\b|chip demand|capex|capital spending"),
    ("funding", r"\bipo\b|offering|bond sale|debt|loan|financing|raises \$|buyback|dividend"),
    ("deal", r"acqui|merger|takeover|stake|partnership|deal\b"),
    ("people", r"\bceo\b|\bcfo\b|resign|steps down|appoint"),
]
CATEGORY_KO = {"policy": "규제·정책", "rates": "금리·물가", "earnings": "실적", "rating": "투자의견", "supply": "수요·공급",
               "funding": "자금조달", "deal": "인수·계약", "people": "인사", "restate": "재무제표", "distress": "부실", "cyber": "사이버",
               "restructure": "구조조정", "disclosure": "공시자료", "report": "정기보고서", "late": "보고서 지연", "other": "기타"}
RUMOR_RE = re.compile(r"\breportedly\b|sources? sa(y|id)|people familiar|\brumou?r|\bsaid to\b|in talks|considering|\bmay\b|\bcould\b", re.I)
_E = lambda x: html.escape(str(x), quote=False)


# ------------------------------------------------------------------ 공통
def _get(url, timeout=12, ua=None):
    """본문 bytes. 실패하면 예외(호출부에서 처리)."""
    req = urllib.request.Request(url, headers={"User-Agent": ua or "Mozilla/5.0 (compatible; battery-predictor)", "Accept": "*/*"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def _sec_get(url):
    # SEC 는 자동화 도구가 User-Agent 로 자신을 밝히길 권한다. 개인 연락처를 코드에 넣지 않으려고 환경변수(선택)로만 받는다.
    return _get(url, ua=os.environ.get("SEC_USER_AGENT") or "battery-predictor research script")


def _utc(ts):
    try:
        t = pd.Timestamp(ts)
        if pd.isna(t):
            return None
        return (t.tz_localize(UTC) if t.tzinfo is None else t.tz_convert(UTC)).to_pydatetime()
    except Exception:
        return None


def _iso(dt):
    return dt.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ") if dt else ""


def classify(title):
    """제목 → (분류, 소문 여부). 규칙 기반이라 같은 제목이면 언제나 같은 답이 나온다(검증 가능)."""
    t = str(title or "")
    cat = next((c for c, pat in CATEGORY_RULES if re.search(pat, t, re.I)), "other")
    return cat, bool(RUMOR_RE.search(t))


def match_symbols(title):
    t = str(title or "")
    return [s for s, pat in NAMES.items() if re.search(pat, t, re.I)]


# ------------------------------------------------------------------ 1) 공식 일정
def load_calendar(path=CALENDAR_FILE):
    try:
        with open(path, encoding="utf-8") as f:
            c = json.load(f)
        return c if isinstance(c, dict) and isinstance(c.get("dates"), dict) else {}
    except Exception:
        return {}


def release_time(date, time_et):
    """미국 동부 날짜·시각 → KST datetime (서머타임 자동 반영)."""
    hh, mm = (int(x) for x in str(time_et).split(":"))
    d = pd.Timestamp(date)
    return datetime(d.year, d.month, d.day, hh, mm, tzinfo=NY).astimezone(KST)


def scheduled_events(cal, now_kst, days=14, min_stars=2):
    """지금부터 days 일 안의 공식 발표. 이미 지난 시각은 뺀다. [{type,name,when_kst,date_et,stars,sep}] 시간순."""
    out = []
    try:
        end = now_kst + timedelta(days=days)
        for typ, ds in (cal.get("dates") or {}).items():
            meta = (cal.get("types") or {}).get(typ) or {}
            if int(meta.get("stars", 1)) < min_stars:
                continue
            for d in ds:
                try:
                    w = release_time(d, meta.get("time_et", "08:30"))
                except Exception:
                    continue
                if now_kst <= w <= end:
                    out.append({"type": typ, "name": meta.get("name", typ), "when_kst": w, "date_et": str(d),
                                "stars": int(meta.get("stars", 1)), "sep": d in (cal.get("sep_meetings") or [])})
    except Exception:
        return []
    return sorted(out, key=lambda e: (e["when_kst"], -e["stars"]))


def calendar_warning(cal, today, horizon=45):
    """일정 파일이 곧 바닥나면 안내 문구, 아니면 None."""
    try:
        td = pd.Timestamp(today).normalize()
        short = [t for t in ("FOMC", "CPI", "NFP") if not any(pd.Timestamp(d) >= td + pd.Timedelta(days=horizon) for d in cal["dates"].get(t, []))]
        return f"공식 일정({', '.join(short)})이 {horizon}일 안에 바닥남 — market_calendar.json 에 다음 해 일정 추가 필요" if short else None
    except Exception:
        return "공식 일정 파일(market_calendar.json)을 읽지 못함"


def merge_events(manual, cal_events, now_kst, max_items=9):
    """기존 수동 일정(easy_report.upcoming_events 결과)과 공식 일정을 합친다. 같은 날 같은 지표가 수동에 있으면 공식 쪽만 남긴다."""
    key = {"FOMC": "FOMC", "CPI": "CPI", "NFP": "고용지표", "PCE": "PCE", "PPI": "PPI", "GDP": "GDP", "JOLTS": "JOLTS"}
    today = pd.Timestamp(now_kst.date())
    rows, official = [], set()
    grouped = {}
    for e in cal_events:
        grouped.setdefault(e["when_kst"], []).append(e)
    for w, es in grouped.items():
        names = " · ".join(e["name"] + ("(점도표)" if e["sep"] else "") for e in es)
        d = pd.Timestamp(w.date())
        rows.append({"date": d, "days_left": int((d - today).days), "desc": f"{'★' * max(e['stars'] for e in es)} {names} — 한국시간 {w.strftime('%H:%M')}", "_t": w.strftime("%H:%M")})
        for e in es:
            official.add((pd.Timestamp(e["date_et"]), key.get(e["type"], e["type"])))
    for m in manual or []:
        if any(pd.Timestamp(m["date"]) == d and k in m.get("desc", "") for d, k in official):
            continue
        rows.append({**m, "_t": "99"})
    rows.sort(key=lambda r: (r["date"], r["_t"]))
    return [{k: v for k, v in r.items() if k != "_t"} for r in rows[:max_items]]


# ------------------------------------------------------------------ 2) SEC 공시
def infer_accept_tz(stamps):
    """
    SEC 접수시각은 'Z'가 붙어 있어도 실제로는 동부시간인 경우가 있어 데이터로 판별한다.
    접수는 동부 06:00~22:00 에만 된다 → UTC 라면 00~02시(동부 저녁)가 섞이고, 동부시간이라면 00~05시가 전혀 없다.
    """
    hours = [int(str(s)[11:13]) for s in stamps if re.match(r"\d{4}-\d\d-\d\dT\d\d", str(s))]
    return "UTC" if any(h < 6 for h in hours) else "ET"


def parse_submissions(payload, symbol, forms=SEC_FORMS):
    """submissions JSON → [{symbol, form, items, published(UTC), ref}] 최신순. 종목이 맞지 않거나 형식이 다르면 []."""
    try:
        d = json.loads(payload) if isinstance(payload, (str, bytes)) else payload
        if symbol not in [str(t).upper() for t in (d.get("tickers") or [])]:
            return []
        return parse_filings(d["filings"]["recent"], symbol, int(d["cik"]), forms)
    except Exception:
        return []


def parse_filings(r, symbol, cik, forms=SEC_FORMS):
    out = []
    acc = r.get("acceptanceDateTime") or []
    tz = infer_accept_tz(acc)
    for i, form in enumerate(r.get("form") or []):
        if form not in forms:
            continue
        try:
            naive = datetime.strptime(str(acc[i])[:19], "%Y-%m-%dT%H:%M:%S")
            t = naive.replace(tzinfo=UTC if tz == "UTC" else NY).astimezone(UTC)
            items = [x.strip() for x in str(r["items"][i] or "").split(",") if x.strip()]
            no = str(r["accessionNumber"][i])
            out.append({"symbol": symbol, "form": form, "items": items, "published": t,
                        "ref": f"https://www.sec.gov/Archives/edgar/data/{cik}/{no.replace('-', '')}/{no}-index.htm"})
        except Exception:
            continue
    return out


def filing_label(form, items):
    """(분류, 한국어 설명). 여러 항목이면 중요한 것부터 두 개."""
    if form.startswith("NT "):
        return "late", f"{form[3:]} 제출 지연 통보"
    if form in ("10-Q", "10-K"):
        return "report", "분기보고서" if form == "10-Q" else "연간보고서"
    known = [SEC_ITEMS[k] for k in SEC_ITEMS if k in items]
    if not known:
        return "other", "해외기업 수시공시" if form == "6-K" else "수시공시"
    return known[0][0], " · ".join(k[1] for k in known[:2])


def fetch_filings(symbols, since, getter=None, sleeper=time.sleep):
    out = []
    getter = getter or _sec_get
    fails = 0
    for s in symbols:
        if s not in SEC_CIK:
            continue
        try:
            rows = parse_submissions(getter(SEC_URL.format(SEC_CIK[s])), s)
            fails = 0
        except Exception as e:
            fails += 1
            print(f"⚠️ [{s}] SEC 공시 조회 실패(무시): {type(e).__name__} {getattr(e, 'code', '')}")
            if fails >= 3:
                break                # 막혔으면 더 두드리지 않는다
            continue
        for f in rows:
            if f["published"] >= since:
                cat, label = filing_label(f["form"], f["items"])
                out.append({"symbol": s, "kind": "filing", "category": cat, "official": 1, "rumor": 0, "published": f["published"],
                            "ref": f["ref"], "title": f"{f['form']} {label}", "source": "SEC"})
        sleeper(0.2)
    return out


# ------------------------------------------------------------------ 3) 뉴스 제목
def parse_rss(payload):
    """RSS → [{title, link, published(UTC)}]. 시각이 없는 항목은 버린다(언제 알려졌는지 모르면 검증에 쓸 수 없다)."""
    out = []
    try:
        for it in ET.fromstring(payload).iter("item"):
            title, link = (it.findtext("title") or "").strip(), (it.findtext("link") or "").strip()
            try:
                t = parsedate_to_datetime((it.findtext("pubDate") or "").strip())
                t = (t.replace(tzinfo=UTC) if t.tzinfo is None else t).astimezone(UTC)
            except Exception:
                continue
            if title and link:
                out.append({"title": html.unescape(title), "link": link, "published": t})
    except Exception:
        return []
    return out


def fetch_news(symbols, since, now_utc, getter=None, sleeper=time.sleep):
    getter = getter or _get
    jobs = [("연준", FED_FEED, None, 1)] + [(n, u, None, 0) for n, u in NEWS_FEEDS] + [("Yahoo", YAHOO_FEED.format(s), s, 0) for s in symbols]
    out, seen, dead = [], set(), Counter()
    for src, url, sym, official in jobs:
        if dead[src] >= 2:
            continue
        try:
            items = parse_rss(getter(url))
        except Exception as e:
            dead[src] += 1
            print(f"⚠️ [{src}{' ' + sym if sym else ''}] 뉴스 조회 실패(무시): {type(e).__name__} {getattr(e, 'code', '')}")
            continue
        for it in items:
            if not (since <= it["published"] <= now_utc + timedelta(minutes=10)):
                continue
            key = re.sub(r"\W+", "", it["title"].lower())[:80]
            if key in seen:
                continue
            syms = match_symbols(it["title"])
            if sym and sym not in syms:        # 야후 종목 RSS 에는 다른 회사 기사도 섞인다 → 제목에 회사명이 있을 때만 그 종목 소식으로 본다
                continue
            cat, rumor = classify(it["title"])
            if not syms and not official and cat not in ("policy", "rates", "supply"):
                continue                       # 종목도 없고 시장 공통 주제도 아닌 기사는 버린다
            if official and cat == "other":
                continue                       # 연준의 일반 행정 공지
            seen.add(key)
            out.append({"symbol": syms[0] if syms else "_MARKET", "kind": "fed" if official else "news", "category": cat, "official": official,
                        "rumor": int(rumor and not official), "published": it["published"], "ref": it["link"], "title": it["title"], "source": src})
        sleeper(0.15)
    return out


# ------------------------------------------------------------------ 4) 의견 변경(양쪽 의견)
def summarize_grades(grades_by_symbol, today, days=7):
    """{종목: DataFrame(index=날짜, up/down 0·1)} → {'up':n,'down':n,'up_names':[..],'down_names':[..],'covered':n} 또는 None."""
    try:
        cut = pd.Timestamp(today).normalize() - pd.Timedelta(days=days)
        up, dn, n = Counter(), Counter(), 0
        for s, g in (grades_by_symbol or {}).items():
            if g is None or not len(g):
                continue
            n += 1
            r = g[g.index >= cut]
            up[s] += int(r["up"].sum())
            dn[s] += int(r["down"].sum())
        if n < 3:
            return None
        return {"up": sum(up.values()), "down": sum(dn.values()), "covered": n, "days": days,
                "up_names": [k for k, v in up.most_common(3) if v], "down_names": [k for k, v in dn.most_common(3) if v]}
    except Exception:
        return None


def fetch_grades(symbols):
    out = {}
    try:
        import yfinance as yf
    except Exception:
        return out
    for s in symbols:
        try:
            g = yf.Ticker(s).upgrades_downgrades
            if g is None or not len(g):
                continue
            act = g["Action"].astype(str).str.lower()
            idx = pd.to_datetime(g.index)
            idx = (idx.tz_localize(None) if idx.tz is not None else idx).normalize()
            out[s] = pd.DataFrame({"up": (act == "up").astype(int).values, "down": (act == "down").astype(int).values}, index=idx)
        except Exception:
            continue
    return out


# ------------------------------------------------------------------ 5) 기록
def event_id(e):
    return f"{e['symbol']}|{e['kind']}|{hashlib.sha1(str(e['ref']).encode()).hexdigest()[:12]}"


def append_events(events, price_date, now_utc, log_dir="logs"):
    """처음 보는 이벤트만 덧붙인다(기존 행은 절대 고치지 않음). 추가 건수."""
    path = os.path.join(log_dir, EVENT_LOG)
    known = set()
    if os.path.exists(path):
        try:
            known = set(pd.read_csv(path, usecols=["ticker"])["ticker"].astype(str))
        except Exception:
            os.replace(path, f"{path}.corrupt_{now_utc.strftime('%Y%m%d%H%M%S')}")
    pdate = str(pd.Timestamp(price_date).date())
    rows = []
    for e in sorted(events, key=lambda x: x["published"]):
        i = event_id(e)
        if i in known:
            continue
        known.add(i)
        rows.append({"run_date": pdate, "ticker": i, "horizon_days": 0, "price_date": pdate, "symbol": e["symbol"], "kind": e["kind"],
                     "category": e["category"], "official": int(e["official"]), "rumor": int(e["rumor"]),
                     "published_utc": _iso(e["published"]), "first_seen_utc": _iso(now_utc), "ref": str(e["ref"]).split("?")[0]})
    if rows:
        os.makedirs(log_dir, exist_ok=True)
        new = not os.path.exists(path)
        with open(path, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=EVENT_COLUMNS)
            if new:
                w.writeheader()
            w.writerows(rows)
    return len(rows)


# ------------------------------------------------------------------ 6) 모으기 · 표시
def collect(drivers, now_kst, price_date=None, log_dir="logs", getter=None, sec_getter=None, grades_fetch=None, sleeper=time.sleep, top=10):
    """요약 리포트용 dict. 어떤 단계가 실패해도 나머지는 채우며 예외를 밖으로 내지 않는다."""
    res = {"events": [], "grades": None, "logged": 0}
    try:
        now_utc = now_kst.astimezone(UTC)
        w = (((drivers or {}).get("indexes") or {}).get("SOXX") or {}).get("weights") or {}
        syms = [s for s, _ in sorted(w.items(), key=lambda kv: -kv[1]) if s in SEC_CIK][:top] or list(SEC_CIK)[:top]
        extra = [s for s in ("NVDA", "TSM", "ASML", "AAPL", "MSFT", "GOOGL", "AMZN", "META", "TSLA") if s not in syms]
        # 직전 미국 종가 전날 저녁부터(월요일이면 금요일 저녁부터) 본다
        pdt = pd.Timestamp(price_date) if price_date is not None else pd.Timestamp(now_kst.astimezone(NY).date())
        prev = pdt - pd.offsets.BDay(1)
        since = datetime(prev.year, prev.month, prev.day, 16, 0, tzinfo=NY).astimezone(UTC)
        try:
            res["events"] += fetch_filings(syms + extra, since, sec_getter, sleeper)
        except Exception as e:
            print(f"⚠️ 공시 단계 실패(무시): {type(e).__name__}")
        try:
            res["events"] += fetch_news(syms, since, now_utc, getter, sleeper)
        except Exception as e:
            print(f"⚠️ 뉴스 단계 실패(무시): {type(e).__name__}")
        try:
            res["grades"] = summarize_grades((grades_fetch or fetch_grades)(syms), pdt)
        except Exception:
            pass
        try:
            res["logged"] = append_events(res["events"], pdt, now_utc, log_dir)
        except Exception as e:
            print(f"⚠️ 이벤트 기록 실패(무시): {type(e).__name__}: {e}")
    except Exception as e:
        print(f"⚠️ 원출처 이벤트 수집 실패(무시): {type(e).__name__}: {e}")
    return res


_CAT_RANK = {c: i for i, c in enumerate(["restate", "distress", "late", "earnings", "policy", "people", "cyber", "deal", "supply", "restructure",
                                         "rates", "funding", "rating", "report", "disclosure", "other"])}


def rank_events(events):
    """공식 자료 → 확인된 보도 → 소문 순, 같은 급이면 중요한 분류·최신 순."""
    return sorted(events or [], key=lambda e: (-int(e["official"]), int(e["rumor"]), _CAT_RANK.get(e["category"], 99), -e["published"].timestamp()))


def why_section(res, drivers, translate=None, max_movers=4, max_market=3):
    """'무슨 일이 있었나' 섹션(HTML) 또는 None. 지수를 가장 많이 움직인 종목 옆에 같은 기간의 공시·뉴스를 붙인다."""
    try:
        ev = rank_events((res or {}).get("events"))
        sx = ((drivers or {}).get("indexes") or {}).get("SOXX") or {}
        a = (sx.get("attr") or {}).get(1)
        picks, used = [], set()
        if a:
            for s, c in sorted(a["contrib"].items(), key=lambda kv: -abs(kv[1]))[:max_movers]:
                mine = [e for e in ev if e["symbol"] == s][:2]
                used.add(s)
                picks.append((s, c, mine))
        market = [e for e in ev if e["symbol"] not in used and (e["symbol"] == "_MARKET" or e["official"])][:max_market]
        shown = [e for _, _, m in picks for e in m] + market
        if not shown:
            return None
        en = [e["title"] for e in shown if e["kind"] != "filing"]
        ko = dict(zip(en, translate(en))) if translate and en else {}

        def line(e):
            t = str(ko.get(e["title"], e["title"]))
            t = t if len(t) <= 110 else t[:107].rstrip() + "…"
            mark = "소문·전망" if e["rumor"] else ("공시" if e["kind"] == "filing" else e["source"])
            return f"[{_E(mark)}] <a href=\"{html.escape(e['ref'], quote=True)}\">{_E(t)}</a>"
        out = ["🔎 <b>3. 무슨 일이 있었나</b> (같은 기간에 나온 소식 · 원인으로 확정된 것 아님)"]
        for s, c, m in picks:
            out.append(f"<b>{_E(s)}</b> 반도체지수 기여 {c * 100:+.2f}%p" + ("" if m else " — 찾은 소식 없음"))
            out += [f"  └ {line(e)}" for e in m]
        if market:
            out.append("<b>시장 공통·그 밖의 공시</b>")
            out += [f"  • {'' if e['symbol'] == '_MARKET' else _E(e['symbol']) + ' '}{line(e)}" for e in market]
        g = (res or {}).get("grades")
        if g and (g["up"] or g["down"]):
            out.append(f"<b>엇갈린 의견</b> 반도체 상위 {g['covered']}종목, 최근 {g['days']}일: 상향 {g['up']}건"
                       + (f"({_E('·'.join(g['up_names']))})" if g["up_names"] else "") + f" / 하향 {g['down']}건"
                       + (f"({_E('·'.join(g['down_names']))})" if g["down_names"] else ""))
        return "\n".join(out)
    except Exception:
        return None


def next_line(cal_events, now_kst):
    """한눈 요약용 '다음 큰 일정' 한 줄(별 3개, 7일 안) 또는 None."""
    try:
        big = [e for e in cal_events if e["stars"] >= 3 and e["when_kst"] <= now_kst + timedelta(days=7)]
        if not big:
            return None
        w = big[0]["when_kst"]
        names = "·".join(e["name"] for e in big if e["when_kst"] == w)
        n = (w.date() - now_kst.date()).days
        return f"📅 <b>다음 큰 일정</b>  {_E(names)} — {'오늘' if n == 0 else '내일' if n == 1 else f'{n}일 뒤'} {w.month}/{w.day} {w.strftime('%H:%M')} (한국시간)"
    except Exception:
        return None


# ------------------------------------------------------------------ 7) 접속 점검 (도구용)
def check(report_dir="reports"):
    """각 출처가 실제로 응답하는지 확인해 reports/source_check.txt 에 쓴다. 로그는 건드리지 않는다."""
    now = datetime.now(UTC)
    lines = [f"원출처 접속 점검 {_iso(now)}"]
    since = now - timedelta(days=30)
    for s in SEC_CIK:
        try:
            raw = json.loads(_sec_get(SEC_URL.format(SEC_CIK[s])))
            rows = parse_submissions(raw, s)
            tz = infer_accept_tz(raw["filings"]["recent"]["acceptanceDateTime"])
            last = f"{rows[0]['form']} {','.join(rows[0]['items'])} {_iso(rows[0]['published'])}" if rows else "없음"
            lines.append(f"SEC {s}: 이름 {raw.get('name')} · 일치 {s in (raw.get('tickers') or [])} · 시각표기 {tz} · 공시 {len(rows)}건 · 최근 {last}")
        except Exception as e:
            lines.append(f"SEC {s}: 실패 {type(e).__name__} {getattr(e, 'code', '')}")
        time.sleep(0.2)
    for n, u in [("연준", FED_FEED)] + NEWS_FEEDS + [("Yahoo NVDA", YAHOO_FEED.format("NVDA")), ("Yahoo MU", YAHOO_FEED.format("MU"))]:
        try:
            items = parse_rss(_get(u))
            lines.append(f"{n}: {len(items)}건 · 최신 {_iso(max(i['published'] for i in items)) if items else '-'} · 분류 {dict(Counter(classify(i['title'])[0] for i in items))}")
        except Exception as e:
            lines.append(f"{n}: 실패 {type(e).__name__} {getattr(e, 'code', '')}")
    ev = fetch_filings(["NVDA", "MU", "AVGO"], since) + fetch_news(["NVDA", "MU", "AVGO"], now - timedelta(days=3), now)
    lines.append("종류별: " + str(dict(Counter((e["kind"], e["category"]) for e in ev))))
    lines += [f"  공시 {e['symbol']} {_iso(e['published'])} {e['category']} · {e['title']} · {e['ref']}" for e in ev if e["kind"] == "filing"]
    os.makedirs(report_dir, exist_ok=True)
    text = "\n".join(lines) + "\n"
    with open(os.path.join(report_dir, "source_check.txt"), "w", encoding="utf-8") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    import sys
    check(sys.argv[1] if len(sys.argv) > 1 else "reports")
