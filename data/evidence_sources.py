"""
充电桩数据 + 用户报修工单 (补全 S4 多源分歧证据源)
"""
import sqlite3
import random
import os
import sys
from datetime import datetime, timedelta, timezone

# 确保项目根在 path 中
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.init_db import SCENARIO_BATTERY_MAP

DB_PATH = os.environ.get("DB_PATH", "data/volmate.db")
CST = timezone(timedelta(hours=8))


def get_db():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def create_tables(conn):
    conn.executescript("""
    CREATE TABLE IF NOT EXISTS charge_pile_logs (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        battery_id TEXT NOT NULL,
        ts TEXT NOT NULL,
        current_a REAL,
        charge_duration_min INTEGER,
        pile_temp_c REAL,
        anomaly_type TEXT,
        source_type TEXT NOT NULL DEFAULT 'SIMULATED',
        UNIQUE(battery_id, ts)
    );

    CREATE TABLE IF NOT EXISTS user_reports (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        battery_id TEXT NOT NULL,
        ts TEXT NOT NULL,
        report_text TEXT,
        risk_signal TEXT,
        source_type TEXT NOT NULL DEFAULT 'SIMULATED',
        UNIQUE(battery_id, ts)
    );
    """)
    conn.commit()


def generate_charge_pile_data(battery_id=None, scenario="S4_conflict"):
    """生成充电桩日志数据"""
    if battery_id is None:
        battery_id = SCENARIO_BATTERY_MAP.get(scenario, "SZ-20261220-004")
    """生成充电桩日志数据"""
    random.seed(99)
    base_time = datetime(2026, 12, 14, 0, 0, 0)
    points = []
    n_points = 7 * 48

    for i in range(n_points):
        ts = base_time + timedelta(minutes=30 * i)
        hour = ts.hour
        charging = 22 <= hour or hour < 6

        if not charging:
            continue

        current = 2.0 + random.gauss(0, 0.1)
        pile_temp = 25 + abs(current) * 2 + random.gauss(0, 0.5)

        anomaly = None
        # S4: 电流尖峰
        if scenario == "S4_conflict" and 200 < i < 212:
            current = 6.8 + random.gauss(0, 0.2)
            pile_temp = 42 + random.gauss(0, 0.5)
            anomaly = "current_spike"
        # S3: 高温快充
        elif scenario == "S3_heat" and i > 100:
            current = 3.0 + random.gauss(0, 0.15)
            pile_temp = 38 + random.gauss(0, 0.5)
            anomaly = "high_temp_fast_charge"

        points.append({
            "battery_id": battery_id,
            "ts": ts.isoformat(),
            "current_a": round(current, 3),
            "charge_duration_min": 30 * (i % 8 + 1),
            "pile_temp_c": round(pile_temp, 2),
            "anomaly_type": anomaly,
            "source_type": "SIMULATED",
        })

    return points


def generate_user_reports(battery_id=None, scenario="S4_conflict"):
    """生成用户报修工单"""
    if battery_id is None:
        battery_id = SCENARIO_BATTERY_MAP.get(scenario, "SZ-20261220-004")
    """生成用户报修工单"""
    reports = []
    if scenario == "S4_conflict":
        reports.append({
            "battery_id": battery_id,
            "ts": "2026-12-17T22:30:00+08:00",
            "report_text": "充电口发烫，拔掉后温度还是很高",
            "risk_signal": "overheat",
            "source_type": "SIMULATED",
        })
        reports.append({
            "battery_id": battery_id,
            "ts": "2026-12-18T23:15:00+08:00",
            "report_text": "充电时闻到焦糊味",
            "risk_signal": "smell",
            "source_type": "SIMULATED",
        })
    elif scenario == "S3_heat":
        reports.append({
            "battery_id": battery_id,
            "ts": "2026-12-16T01:00:00+08:00",
            "report_text": "充电速度比平时快很多，电池很热",
            "risk_signal": "fast_charge_heat",
            "source_type": "SIMULATED",
        })
    elif scenario == "S2_drift":
        reports.append({
            "battery_id": battery_id,
            "ts": "2026-12-18T06:30:00+08:00",
            "report_text": "续航明显下降，充电时间变长",
            "risk_signal": "capacity_loss",
            "source_type": "SIMULATED",
        })
    return reports


def init_evidence_sources():
    """初始化充电桩和报修数据"""
    conn = get_db()
    create_tables(conn)

    # 检查是否已有数据
    cp_count = conn.execute("SELECT COUNT(*) FROM charge_pile_logs").fetchone()[0]
    ur_count = conn.execute("SELECT COUNT(*) FROM user_reports").fetchone()[0]

    if cp_count == 0:
        scenarios = ["S1_steady", "S2_drift", "S3_heat", "S4_conflict", "S5_degraded"]
        for sc in scenarios:
            bid = SCENARIO_BATTERY_MAP.get(sc, f"BAT-{sc[:2]}")
            pts = generate_charge_pile_data(bid, sc)
            conn.executemany(
                """INSERT OR REPLACE INTO charge_pile_logs
                (battery_id, ts, current_a, charge_duration_min, pile_temp_c, anomaly_type, source_type)
                VALUES (:battery_id, :ts, :current_a, :charge_duration_min, :pile_temp_c, :anomaly_type, :source_type)""",
                pts
            )
        print(f"已生成充电桩数据")
    else:
        print(f"充电桩数据已有 {cp_count} 条")

    if ur_count == 0:
        for sc in ["S2_drift", "S3_heat", "S4_conflict"]:
            bid = SCENARIO_BATTERY_MAP.get(sc, f"BAT-{sc[:2]}")
            reports = generate_user_reports(bid, sc)
            conn.executemany(
                """INSERT OR REPLACE INTO user_reports
                (battery_id, ts, report_text, risk_signal, source_type)
                VALUES (:battery_id, :ts, :report_text, :risk_signal, :source_type)""",
                reports
            )
        print(f"已生成用户报修数据")
    else:
        print(f"用户报修数据已有 {ur_count} 条")

    conn.commit()
    conn.close()


if __name__ == "__main__":
    init_evidence_sources()
