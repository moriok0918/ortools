"""OR-Tools CP-SAT demo: fictional tax-accountant office task assignment.

Assigns 10 fictional tasks to 4 staff members over Mon-Fri, respecting
skill eligibility, deadlines, and a 5h/day capacity per person, while
minimizing total assignment cost (lower = better fit / preference).
All names and data are fictional.
"""

import json
import time
from pathlib import Path

from ortools.sat.python import cp_model

DAYS = ["月", "火", "水", "木", "金"]
DAILY_CAPACITY_H = 5

STAFF = [
    {"name": "A（税務・上級）", "skills": {"tax", "accounting"}},
    {"name": "B（会計）", "skills": {"accounting", "assistant"}},
    {"name": "C（給与）", "skills": {"payroll", "accounting"}},
    {"name": "D（補助）", "skills": {"assistant"}},
]

# deadline: last allowed day index (0=Mon .. 4=Fri)
TASKS = [
    {"name": "月次チェック（甲社）", "hours": 4, "skills": {"accounting", "tax"}, "deadline": 2},
    {"name": "証憑整理（乙社）", "hours": 3, "skills": {"assistant", "accounting"}, "deadline": 1},
    {"name": "給与計算（丙社）", "hours": 3, "skills": {"payroll"}, "deadline": 3},
    {"name": "申告書下書き（丁社）", "hours": 5, "skills": {"tax"}, "deadline": 4},
    {"name": "資料依頼文の作成（戊社）", "hours": 2, "skills": {"assistant", "tax"}, "deadline": 0},
    {"name": "売上集計（己社）", "hours": 4, "skills": {"accounting"}, "deadline": 3},
    {"name": "年末調整の確認（庚社）", "hours": 4, "skills": {"payroll", "tax"}, "deadline": 4},
    {"name": "残高突き合わせ（辛社）", "hours": 3, "skills": {"accounting", "tax"}, "deadline": 2},
    {"name": "顧問先面談の準備（壬社）", "hours": 3, "skills": {"tax", "accounting"}, "deadline": 0},
    {"name": "経費精算チェック（癸社）", "hours": 3, "skills": {"accounting", "assistant"}, "deadline": 1},
]

# Assignment cost per (task, staff); lower is a better fit.
# Only eligible pairs (skill overlap) get a variable at all.
COST = {
    (0, 0): 2, (0, 1): 1, (0, 2): 4,
    (1, 0): 6, (1, 1): 3, (1, 2): 5, (1, 3): 1,
    (2, 2): 1,
    (3, 0): 1,
    (4, 0): 4, (4, 1): 3, (4, 3): 1,
    (5, 0): 3, (5, 1): 1, (5, 2): 3,
    (6, 0): 3, (6, 2): 1,
    (7, 0): 2, (7, 1): 2, (7, 2): 4,
    (8, 0): 1, (8, 1): 3, (8, 2): 5,
    (9, 0): 5, (9, 1): 1, (9, 2): 4, (9, 3): 2,
}


def eligible(task_idx: int, staff_idx: int) -> bool:
    return bool(TASKS[task_idx]["skills"] & STAFF[staff_idx]["skills"])


def solve() -> dict:
    model = cp_model.CpModel()
    # x[t, s, d] = 1 if task t is done by staff s on day d
    x = {}
    for t, task in enumerate(TASKS):
        for s in range(len(STAFF)):
            if not eligible(t, s):
                continue
            for d in range(task["deadline"] + 1):
                x[t, s, d] = model.new_bool_var(f"x_{t}_{s}_{d}")

    # Each task assigned exactly once.
    for t in range(len(TASKS)):
        model.add_exactly_one(v for (tt, _, _), v in x.items() if tt == t)

    # Daily capacity per staff member.
    for s in range(len(STAFF)):
        for d in range(len(DAYS)):
            model.add(
                sum(TASKS[t]["hours"] * v for (t, ss, dd), v in x.items() if ss == s and dd == d)
                <= DAILY_CAPACITY_H
            )

    # Minimize total assignment cost; tiny penalty for later days breaks ties
    # toward finishing earlier.
    model.minimize(
        sum((COST[t, s] * 10 + d) * v for (t, s, d), v in x.items())
    )

    solver = cp_model.CpSolver()
    start = time.perf_counter()
    status = solver.solve(model)
    elapsed = time.perf_counter() - start

    result = {
        "status": solver.status_name(status),
        "solve_seconds": round(elapsed, 4),
        "assignments": [],
        "total_cost": None,
    }
    if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        total = 0
        for (t, s, d), v in sorted(x.items()):
            if solver.value(v):
                total += COST[t, s]
                result["assignments"].append(
                    {
                        "task": TASKS[t]["name"],
                        "hours": TASKS[t]["hours"],
                        "staff": STAFF[s]["name"],
                        "day": DAYS[d],
                        "deadline": DAYS[TASKS[t]["deadline"]],
                        "cost": COST[t, s],
                    }
                )
        result["assignments"].sort(key=lambda a: (DAYS.index(a["day"]), a["staff"]))
        result["total_cost"] = total
    return result


if __name__ == "__main__":
    result = solve()
    print(json.dumps(result, ensure_ascii=False, indent=2))
    out = Path(__file__).with_name("result.json")
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
