"""
v47 실행 가드 — 예약 실행을 '장 마감 후 여러 슬롯'으로 돌리면서 같은 종가를 두 번 처리하지 않게 한다.

배경(2026-12 실측): GitHub 예약 실행이 6~21시간 늦거나(12/2 21:38 UTC), 아예 빠졌다(12/3).
또 미국 20:09 ET 실행(12/4 01:09 UTC)에서는 야후 일봉의 그날 행이 아직 NaN이라
전날 종가로 예측 → 중복으로 버려져 12/1·12/3 종가 기준 예측이 로그에 없다.

판단 순서
  1) FORCE_RUN=true (수동 실행) → 무조건 실행
  2) 기대 기준일 = 지금(ET) 시점에 16:00 마감이 지난 가장 최근 NYSE 거래일
  3) logs/predictions_scalp.csv 에 그 기준일(price_date) 행이 이미 있으면 → 건너뜀(이미 처리)
  4) 벤치마크(QQQ·SMH·SPY) 시세의 마지막 유효 종가 날짜가 기대 기준일 이상이면 → 실행
  5) 아직 데이터가 안 올라왔으면: 마지막 슬롯(LAST_SLOT=true)만 실행, 나머지는 건너뜀
  어느 단계든 예외가 나면 '실행'으로 기운다(가드 때문에 하루를 통째로 놓치지 않게).

모델·피처·임계값과 무관 → 검증 시계 리셋 없음. 로그 스키마 변경 없음.
출력: GITHUB_OUTPUT 에 run=true|false, expected=YYYY-MM-DD, reason=...
"""
import os
import sys
from datetime import datetime, time as dtime, date, timedelta

import pandas as pd

try:
    from zoneinfo import ZoneInfo
    ET = ZoneInfo("America/New_York")
except Exception:  # pragma: no cover
    ET = None

# NYSE 전일 휴장일(조기 폐장은 16:00 전에 끝나므로 '마감 지남' 판정이 오히려 안전 쪽)
NYSE_HOLIDAYS = {
    # 2026
    "2026-01-01", "2026-01-19", "2026-02-16", "2026-04-03", "2026-05-25", "2026-06-19",
    "2026-07-03", "2026-09-07", "2026-11-26", "2026-12-25",
    # 2027
    "2027-01-01", "2027-01-18", "2027-02-15", "2027-03-26", "2027-05-31", "2027-06-18",
    "2027-07-05", "2027-09-06", "2027-11-25", "2027-12-24",
}
BENCHMARKS = ("QQQ", "SMH", "SPY")


def is_trading_day(d):
    return d.weekday() < 5 and d.isoformat() not in NYSE_HOLIDAYS


def expected_price_date(now_et):
    """now_et 시점에 정규장 마감(16:00 ET)이 끝난 가장 최근 거래일."""
    d = now_et.date()
    if is_trading_day(d) and now_et.time() >= dtime(16, 0):
        return d
    d -= timedelta(days=1)
    while not is_trading_day(d):
        d -= timedelta(days=1)
    return d


def logged_price_dates(path="logs/predictions_scalp.csv"):
    if not os.path.exists(path):
        return set()
    try:
        df = pd.read_csv(path, usecols=lambda c: c == "price_date")
    except Exception:
        return set()
    if "price_date" not in df.columns:
        return set()
    pdv = pd.to_datetime(df["price_date"], errors="coerce").dropna()
    return set(pdv.dt.date)


def latest_bar_date(fetch=None):
    """벤치마크 중 '가장 늦게 올라온' 쪽 기준 마지막 유효 종가 날짜. 하나라도 실패하면 None."""
    if fetch is None:
        from common import fetch_ticker_data as fetch
    start = (datetime.utcnow() - timedelta(days=15)).strftime("%Y-%m-%d")
    dates = []
    for t in BENCHMARKS:
        try:
            df = fetch(t, start_date=start)
        except Exception as e:
            print(f"⚠️ [guard] {t} 시세 조회 실패: {e}")
            return None
        if df is None or len(df) == 0 or "Close" not in df:
            return None
        s = pd.to_numeric(df["Close"], errors="coerce").dropna()
        s = s[s > 0]
        if s.empty:
            return None
        idx = pd.DatetimeIndex(s.index)
        if idx.tz is not None:
            idx = idx.tz_localize(None)
        dates.append(idx.max().date())
    return min(dates) if dates else None


def decide(now_et, force=False, last_slot=False, logged=None, bar_date_fn=None):
    """(run: bool, expected: date, reason: str)"""
    exp = expected_price_date(now_et)
    if force:
        return True, exp, "수동 실행(FORCE_RUN)"
    logged = logged_price_dates() if logged is None else logged
    if exp in logged:
        return False, exp, f"{exp} 종가 기준 예측이 이미 로그에 있음"
    try:
        bar = (bar_date_fn or latest_bar_date)()
    except Exception as e:
        return True, exp, f"시세 확인 중 예외({e}) → 안전하게 실행"
    if bar is not None and bar >= exp:
        return True, exp, f"{exp} 종가 확인됨(마지막 봉 {bar})"
    if last_slot:
        return True, exp, f"마지막 슬롯 — 데이터 미확인(마지막 봉 {bar})이지만 실행"
    return False, exp, f"{exp} 종가가 아직 시세에 없음(마지막 봉 {bar}) → 다음 슬롯에서 재시도"


def _emit(run, exp, reason):
    print(f"🛂 실행 가드: run={str(run).lower()} · 기대 기준일 {exp} · {reason}")
    out = os.environ.get("GITHUB_OUTPUT")
    if out:
        with open(out, "a", encoding="utf-8") as f:
            f.write(f"run={'true' if run else 'false'}\n")
            f.write(f"expected={exp}\n")
            f.write(f"reason={reason.replace(chr(10), ' ')}\n")


def main():
    force = os.environ.get("FORCE_RUN", "").lower() == "true"
    last = os.environ.get("LAST_SLOT", "").lower() == "true"
    now_et = datetime.now(ET) if ET else datetime.utcnow() - timedelta(hours=5)
    try:
        run, exp, reason = decide(now_et, force=force, last_slot=last)
    except Exception as e:  # 가드 자체 오류 → 실행 쪽으로
        run, exp, reason = True, now_et.date(), f"가드 오류({e}) → 안전하게 실행"
    _emit(run, exp, reason)
    return 0


if __name__ == "__main__":
    sys.exit(main())
