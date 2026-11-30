"""
VoltMate 数据初始化与模拟器
B02: SQLite 持久化 + 7 天电池数据模拟器 (336 点, 30 分钟/点)
"""
import sqlite3
import math
import random
import os
from datetime import datetime, timedelta

DB_PATH = os.environ.get("DB_PATH", "data/volmate.db")


def get_db():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def create_tables(conn):
    conn.executescript("""
    CREATE TABLE IF NOT EXISTS battery_samples (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        battery_id TEXT NOT NULL,
        ts TEXT NOT NULL,
        voltage_v REAL,
        current_a REAL,
        temp_c REAL,
        internal_resistance_mohm REAL,
        soc_pct REAL,
        ambient_temp_c REAL,
        charge_state TEXT,
        source_type TEXT NOT NULL DEFAULT 'SIMULATED',
        sim_scenario TEXT,
        UNIQUE(battery_id, ts)
    );

    CREATE TABLE IF NOT EXISTS evidence_records (
        evidence_id TEXT PRIMARY KEY,
        run_id TEXT NOT NULL,
        type TEXT NOT NULL,
        source TEXT,
        observed_at TEXT,
        direction TEXT,
        weight REAL,
        reliability REAL,
        status TEXT,
        payload_json TEXT,
        citation TEXT
    );

    CREATE TABLE IF NOT EXISTS judgments (
        run_id TEXT PRIMARY KEY,
        battery_id TEXT,
        analysis_time TEXT,
        risk_level TEXT,
        score REAL,
        confidence TEXT,
        judgment_json TEXT,
        app_version TEXT,
        model_version TEXT
    );

    CREATE TABLE IF NOT EXISTS tool_calls (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        run_id TEXT,
        seq INTEGER,
        tool_name TEXT,
        arguments TEXT,
        result_status TEXT,
        result_data TEXT,
        error TEXT,
        called_at TEXT
    );
    """)
    conn.commit()


def simulate_battery_data(battery_id="BAT-017", scenario="S2_drift", days=7):
    """
    生成 7 天连续电池数据 (336 点, 30 分钟/点)
    scenario 控制扰动类型:
      S1_steady:  稳态基线, 正常充放电
      S2_drift:   内阻渐进漂移 + 温升
      S3_heat:    高温快充外部扰动
      S4_conflict: 多源分歧 (BMS正常但充电桩异常)
      S5_degraded: 数据缺失 (BMS掉线)
    """
    random.seed(42)
    base_time = datetime(2026, 12, 14, 0, 0, 0)
    points = []
    n_points = days * 48  # 48 points per day (30 min interval)

    # 基础参数
    base_temp = 28.0
    base_voltage = 48.2
    base_current = 0.0
    base_ir = 40.0
    base_soc = 50.0

    # S2 drift: 内阻从 42 升到 68, 温度从 38 升到 44
    ir_slope = 0.045 if scenario == "S2_drift" else 0.0
    temp_slope = 0.008 if scenario == "S2_drift" else 0.0

    # S3 heat: 高温快充
    heat_peak = 0.0
    fast_charge = False

    # S5 degraded: 数据缺失
    missing_ratio = 0.0
    if scenario == "S5_degraded":
        missing_ratio = 0.35  # 35% 的点缺失

    for i in range(n_points):
        ts = base_time + timedelta(minutes=30 * i)
        hour = ts.hour

        # 昼夜温度变化
        ambient = 22 + 8 * math.sin((hour - 6) * math.pi / 12) + random.gauss(0, 0.5)

        # 充电时段 (22:00-06:00)
        charging = 22 <= hour or hour < 6
        if charging:
            current = 2.0 + random.gauss(0, 0.1)
            soc = min(100, base_soc + i * 0.08)
        else:
            current = -0.3 + random.gauss(0, 0.05)
            soc = max(0, base_soc - i * 0.02)

        # S3: 高温快充扰动
        if scenario == "S3_heat" and 22 <= hour or (scenario == "S3_heat" and hour < 6):
            if i > 100:  # 后半段高温
                ambient = 38 + random.gauss(0, 0.5)
                current = 3.0 + random.gauss(0, 0.15)
                fast_charge = True

        # 电压随 SOC 变化
        voltage = 42 + soc * 0.06 + random.gauss(0, 0.03)

        # 温度 = 环境 + 充电发热
        temp = ambient + abs(current) * 3.5 + random.gauss(0, 0.3)
        if scenario == "S2_drift":
            temp += ir_slope * i * 0.5
        if scenario == "S3_heat" and fast_charge:
            temp += 2.0

        # 内阻漂移
        ir = base_ir + ir_slope * i + random.gauss(0, 0.3)
        if scenario == "S3_heat":
            ir += 0.02 * i

        # S4: 充电桩电流尖峰 (模拟)
        if scenario == "S4_conflict" and i > 200 and i < 210:
            current = 6.8 + random.gauss(0, 0.2)

        # S5: 随机缺失
        if scenario == "S5_degraded" and random.random() < missing_ratio:
            continue

        charge_state = "charging" if current > 0.5 else ("idle" if abs(current) < 0.1 else "discharging")

        points.append({
            "battery_id": battery_id,
            "ts": ts.isoformat(),
            "voltage_v": round(voltage, 3),
            "current_a": round(current, 3),
            "temp_c": round(temp, 2),
            "internal_resistance_mohm": round(ir, 2),
            "soc_pct": round(soc, 1),
            "ambient_temp_c": round(ambient, 2),
            "charge_state": charge_state,
            "source_type": "SIMULATED",
            "sim_scenario": scenario,
        })

    return points


def insert_data(conn, points):
    conn.executemany("""
        INSERT OR REPLACE INTO battery_samples
        (battery_id, ts, voltage_v, current_a, temp_c, internal_resistance_mohm,
         soc_pct, ambient_temp_c, charge_state, source_type, sim_scenario)
        VALUES (:battery_id, :ts, :voltage_v, :current_a, :temp_c,
                 :internal_resistance_mohm, :soc_pct, :ambient_temp_c,
                 :charge_state, :source_type, :sim_scenario)
    """, points)
    conn.commit()
    return len(points)


def init_database():
    """初始化数据库并生成模拟数据"""
    conn = get_db()
    create_tables(conn)
    count = conn.execute("SELECT COUNT(*) FROM battery_samples").fetchone()[0]
    if count == 0:
        # 为每个场景生成一块电池的数据
        scenarios = ["S1_steady", "S2_drift", "S3_heat", "S4_conflict", "S5_degraded"]
        total = 0
        for sc in scenarios:
            pts = simulate_battery_data(battery_id=f"BAT-{sc[:2]}", scenario=sc)
            total += insert_data(conn, pts)
        print(f"已生成 {total} 条模拟电池数据 (5 个场景)")
    else:
        print(f"数据库已有 {count} 条数据, 跳过生成")
    conn.close()


if __name__ == "__main__":
    init_database()
