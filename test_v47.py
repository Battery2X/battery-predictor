"""v47 합성 테스트: 실행 가드(run_guard.py) + 중복 판정 '종가 기준일' 통일(common.append_predictions).
네트워크 없이 돈다(시세 조회는 가짜 함수로 대체)."""
import os
import shutil
import sys
import tempfile
from datetime import datetime, date

import pandas as pd

REPO = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, REPO)
import run_guard as g  # noqa: E402
import common  # noqa: E402

ET = g.ET
FAIL = []


def check(cond, msg):
    print(("OK   " if cond else "FAIL ") + msg)
    if not cond:
        FAIL.append(msg)


def et(y, m, d, hh, mm=0):
    return datetime(y, m, d, hh, mm, tzinfo=ET)


# ---- 1. 기대 기준일 ----
check(g.expected_price_date(et(2026, 12, 11, 17, 30)) == date(2026, 12, 11), "금 17:30 ET → 금 종가")
check(g.expected_price_date(et(2026, 12, 11, 15, 59)) == date(2026, 12, 10), "금 15:59 ET(장중) → 목 종가")
check(g.expected_price_date(et(2026, 12, 12, 3, 0)) == date(2026, 12, 11), "토 새벽 → 금 종가")
check(g.expected_price_date(et(2026, 12, 14, 9, 0)) == date(2026, 12, 11), "월 장전 → 금 종가")
check(g.expected_price_date(et(2026, 11, 27, 9, 0)) == date(2026, 11, 25), "추수감사절 다음날 장전 → 수 종가(목 휴장)")
check(g.expected_price_date(et(2026, 12, 25, 20, 0)) == date(2026, 12, 24), "성탄절 밤 → 12/24 종가")
check(g.expected_price_date(et(2026, 12, 6, 22, 0)) == date(2026, 12, 4), "일 21시 이후(23x5 야간 시작) → 금 종가")

# ---- 2. 실행 판단 ----
now = et(2026, 12, 11, 20, 23)    # 금 20:23 ET
exp = date(2026, 12, 11)
r = g.decide(now, logged={exp}, bar_date_fn=lambda: exp)
check(r[0] is False, "이미 로그에 있으면 건너뜀")
r = g.decide(now, logged=set(), bar_date_fn=lambda: exp)
check(r[0] is True, "종가가 올라왔으면 실행")
r = g.decide(now, logged=set(), bar_date_fn=lambda: date(2026, 12, 10))
check(r[0] is False, "종가 미반영 + 중간 슬롯이면 건너뜀(다음 슬롯 재시도)")
r = g.decide(now, logged=set(), last_slot=True, bar_date_fn=lambda: date(2026, 12, 10))
check(r[0] is True, "종가 미반영이어도 마지막 슬롯은 실행")
r = g.decide(now, logged=set(), bar_date_fn=lambda: None)
check(r[0] is False, "시세 조회 실패(None) + 중간 슬롯 → 건너뜀")


def boom():
    raise RuntimeError("API down")


r = g.decide(now, logged=set(), bar_date_fn=boom)
check(r[0] is True, "시세 확인 예외 → 안전하게 실행")
r = g.decide(now, force=True, logged={exp}, bar_date_fn=boom)
check(r[0] is True, "수동 실행(FORCE)은 무조건 실행")

# latest_bar_date: 가짜 fetch — NaN 종가 행(12/4 실측 사례)은 무시
idx = pd.to_datetime(["2026-12-01", "2026-12-02", "2026-12-03"])
fake = pd.DataFrame({"Close": [1.0, 2.0, float("nan")]}, index=idx)
check(g.latest_bar_date(fetch=lambda t, start_date=None: fake) == date(2026, 12, 2), "NaN 종가 행은 '아직 안 올라옴'으로 판단")
check(g.latest_bar_date(fetch=lambda t, start_date=None: None) is None, "빈 응답 → None")
check(g.latest_bar_date(fetch=lambda t, start_date=None: pd.DataFrame()) is None, "빈 표 → None")

# logged_price_dates: 파일 없음·열 없음
check(g.logged_price_dates("/nonexistent.csv") == set(), "로그 파일 없음 → 빈 집합")

# GITHUB_OUTPUT 기록
tmpd = tempfile.mkdtemp()
outp = os.path.join(tmpd, "out.txt")
os.environ["GITHUB_OUTPUT"] = outp
g._emit(False, exp, "테스트")
txt = open(outp, encoding="utf-8").read()
check("run=false" in txt and "expected=2026-12-11" in txt, "GITHUB_OUTPUT 에 run/expected 기록")
del os.environ["GITHUB_OUTPUT"]

# ---- 3. 중복 판정: 종가 기준일 통일 ----
cwd = os.getcwd()
tmp = tempfile.mkdtemp()
os.chdir(tmp)
os.makedirs("logs", exist_ok=True)
try:
    def row(run_date, price_date, tk="TQQQ", p=55.0):
        return {"run_date": run_date, "benchmark": "QQQ", "ticker": tk, "horizon_days": 1,
                "predicted_label": 1, "predicted_up_prob": p, "raw_up_prob": p,
                "price_at_prediction": 100.0, "target_date": "2026-12-20", "near_earnings": 0,
                "price_date": price_date}

    common.append_predictions("t47", [row("2026-12-08 01:30:00", "2026-12-07")])
    # 같은 UTC 날짜에 다른 종가(마지막 슬롯이 아주 늦게 돌아 그날 종가를 잡은 경우) → 둘 다 보존돼야 함
    common.append_predictions("t47", [row("2026-12-08 22:30:00", "2026-12-08")])
    df = common.load_log("t47")
    check(len(df) == 2, "같은 UTC 날짜·다른 종가 기준 → 2건 모두 보존(구 규칙은 1건 버림)")
    # 같은 종가 기준, 다른 실행일(백업 슬롯) → 스킵
    common.append_predictions("t47", [row("2026-12-09 04:30:00", "2026-12-08", p=60.0)])
    df = common.load_log("t47")
    check(len(df) == 2, "같은 종가 기준 재실행 → 스킵")
    check(float(df.loc[pd.to_datetime(df.price_date).dt.date == date(2026, 12, 8), "predicted_up_prob"].iloc[0]) == 55.0,
          "먼저 기록된 예측이 유지됨")
    # 한 배치 안 같은 종가 2건 → 1건
    common.append_predictions("t47", [row("2026-12-10 01:30:00", "2026-12-09"), row("2026-12-10 02:30:00", "2026-12-09")])
    check(len(common.load_log("t47")) == 3, "한 배치 안 같은 종가 2건 → 1건만")
    # 다른 종목은 독립
    common.append_predictions("t47", [row("2026-12-10 03:00:00", "2026-12-09", tk="SQQQ")])
    check(len(common.load_log("t47")) == 4, "다른 종목은 같은 종가여도 기록")
    # price_date 없는 새 행 → 실행일 직전 영업일로 폴백해 비교
    common.append_predictions("t47", [row("2026-12-10 05:00:00", None)])
    check(len(common.load_log("t47")) == 4, "price_date 없는 행은 폴백 기준일(12/9)로 중복 판정")
finally:
    os.chdir(cwd)

# ---- 4. 실제 로그: 과거 '같은 종가 여러 실행' 행을 지우지 않는지 ----
tmp2 = tempfile.mkdtemp()
shutil.copytree(os.path.join(REPO, "logs"), os.path.join(tmp2, "logs"))
os.chdir(tmp2)
try:
    for name in ["scalp", "stock_scalp"]:
        before = common.load_log(name)
        last_pd = pd.to_datetime(before["price_date"], errors="coerce").max()
        nxt = (last_pd + pd.offsets.BDay(1)).strftime("%Y-%m-%d")
        tks = before["ticker"].astype(str).unique()[:2]
        rows = []
        for tk in tks:
            r0 = before[before["ticker"] == tk].iloc[-1].to_dict()
            r0.update(run_date=f"{nxt} 23:00:00", price_date=nxt, actual_price=None, actual_return=None,
                      actual_label=None, correct=None)
            rows.append(r0)
        common.append_predictions(name, rows)
        after = common.load_log(name)
        check(len(after) == len(before) + len(rows), f"[{name}] 실제 로그 {len(before)}행 전부 보존 + 새 {len(rows)}행")
        done_b = before[before["correct"].notna()]
        done_a = after[after["correct"].notna()]
        check(len(done_a) == len(done_b), f"[{name}] 정산 완료 행 수 불변({len(done_b)})")
finally:
    os.chdir(cwd)

# ---- 5. health_check: 빠진 거래일·종가 기준 중복 감시(시행일 이후만) ----
import health_check as hc  # noqa: E402
tmp3 = tempfile.mkdtemp()


def mk(rows):
    pd.DataFrame(rows, columns=["run_date", "ticker", "horizon_days", "price_date", "target_date", "actual_label"]).to_csv(
        os.path.join(tmp3, "predictions_x.csv"), index=False)


# 12/14(월)·12/15(화)·12/17(목): 12/16 누락
mk([[f"2026-12-{d+1} 01:30", "AAA", 1, f"2026-12-{d}", "2026-12-30", None] for d in (14, 15, 17)])
iss = hc.check_health(tmp3, today="2026-12-18", expected={"x": 1})
check(any("빠진 거래일" in i and "2026-12-16" in i for i in iss), "health: 12/16 누락을 잡음")
# 같은 UTC 날짜·다른 종가 → 중복 아님
mk([["2026-12-15 01:30", "AAA", 1, "2026-12-14", "2026-12-30", None],
    ["2026-12-15 22:30", "AAA", 1, "2026-12-15", "2026-12-30", None]])
iss = hc.check_health(tmp3, today="2026-12-16", expected={"x": 1})
check(not any("중복" in i for i in iss), "health: 같은 UTC 날짜·다른 종가는 중복 아님")
# 같은 종가 2행 → 중복
mk([["2026-12-15 01:30", "AAA", 1, "2026-12-14", "2026-12-30", None],
    ["2026-12-15 04:30", "AAA", 1, "2026-12-14", "2026-12-30", None]])
iss = hc.check_health(tmp3, today="2026-12-16", expected={"x": 1})
check(any("중복" in i for i in iss), "health: 같은 종가 2행은 중복으로 잡음")
# 성탄절(휴장)은 누락 아님
mk([[f"2026-12-{d+1} 01:30", "AAA", 1, f"2026-12-{d}", "2027-01-30", None] for d in (23, 24, 28)])
iss = hc.check_health(tmp3, today="2026-12-29", expected={"x": 1})
check(not any("빠진 거래일" in i for i in iss), "health: 휴장일(12/25)은 누락으로 보지 않음")
# 실제 로그: 시행일 이전 누락(12/1·12/3)엔 소급 경보 없음
iss = hc.check_health(os.path.join(REPO, "logs"), today="2026-12-11")
check(not any("빠진 거래일" in i or "중복" in i for i in iss), "health: 실제 로그에 소급 경보 없음")

print()
if FAIL:
    print(f"❌ test_v47 실패 {len(FAIL)}건")
    sys.exit(1)
print("✅ test_v47 전부 통과")
