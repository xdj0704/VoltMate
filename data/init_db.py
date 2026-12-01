"""
VoltMate 数据初始化与模拟器 - 基于真实锂电池物理模型
48V 13S5P 锂离子电池 (ICR18650 3.7V 2000mAh)

真实参数来源:
- 13S 串联, 标称 48V (13×3.7V), 满充 54.6V (13×4.2V)
- CC-CV 充电: 恒流 2A 至 54.6V, 恒压阶段电流衰减
- 电压-SOC: 非线性, 30-80% 平台区
- 内阻: 新电池 35-50mOhm, 200循环后 50-70mOhm, 500循环后 70-100mOhm
- 温度: 充电自发热 I²R, 正常 25-40°C, 快充 40-55°C
- 老化: 容量每百循环衰减 2-3%, 内阻每百循环增长 5-10%
"""
import sqlite3
import math
import random
import os
from datetime import datetime, timedelta, timezone

DB_PATH = os.environ.get("DB_PATH", "data/volmate.db")
CST = timezone(timedelta(hours=8))

# ===== 真实电池参数 (13S Li-ion, NMC/ICR18650) =====
N_CELLS = 13
V_NOMINAL = 48.1       # 13 × 3.7V
V_FULL = 54.6          # 13 × 4.2V
V_CUTOFF = 39.0       # 13 × 3.0V
V_EMPTY = 42.0        # 13 × 3.25V (0% SOC)
I_CHARGE_CC = 2.0     # 恒流充电电流 (A)
I_CHARGE_CV_MAX = 0.3 # CV阶段截止电流 (A)
CAPACITY_AH = 12.0    # 标称容量 (Ah)
R_INTERNAL_NEW = 42  # 新电池内阻 (mOhm)
R_INTERNAL_AGED = 75  # 老化电池内阻 (mOhm)


def voltage_from_soc(soc_pct):
    """真实电压-SOC关系 (13S NMC, 非线性)"""
    if soc_pct <= 0:
        return V_EMPTY
    elif soc_pct <= 10:
        return V_EMPTY + (45.0 - V_EMPTY) * (soc_pct / 10)
    elif soc_pct <= 20:
        return 45.0 + (46.0 - 45.0) * ((soc_pct - 10) / 10)
    elif soc_pct <= 50:
        return 46.0 + (48.0 - 46.0) * ((soc_pct - 20) / 30)
    elif soc_pct <= 80:
        return 48.0 + (50.5 - 48.0) * ((soc_pct - 50) / 30)
    elif soc_pct <= 95:
        return 50.5 + (53.0 - 50.5) * ((soc_pct - 80) / 15)
    elif soc_pct <= 100:
        return 53.0 + (V_FULL - 53.0) * ((soc_pct - 95) / 5)
    else:
        return V_FULL


def cc_cv_charge(soc_pct, ir_mohm, ambient_temp, heat_factor=1.0, fast_charge=False):
    """
    真实 CC-CV 充电模型
    返回: (new_soc, current, voltage, temp)
    """
    voltage = voltage_from_soc(soc_pct)
    charge_current = 3.0 if fast_charge else I_CHARGE_CC

    if voltage < V_FULL - 0.1:
        current = charge_current + random.gauss(0, 0.05)
        soc_increment = (charge_current * 0.5) / (CAPACITY_AH * 1000) * 100
        new_soc = min(100, soc_pct + soc_increment)
        new_voltage = voltage_from_soc(new_soc)
    else:
        current = max(I_CHARGE_CV_MAX, charge_current * (1 - (soc_pct - 90) / 10))
        current = max(0.1, current + random.gauss(0, 0.02))
        soc_increment = (current * 0.5) / (CAPACITY_AH * 1000) * 100
        new_soc = min(100, soc_pct + soc_increment)
        new_voltage = V_FULL

    # 热模型: 真实充电棚散热有限
    # 2A充电温升~6°C, 3A快充温升~15°C, 高温环境+快充可达50°C+
    heat_gen = (current ** 2) * (ir_mohm / 1000)  # 瞬时功率 (W)
    temp_rise = heat_gen * 40 * heat_factor  # 热阻系数
    temp = ambient_temp + temp_rise + random.gauss(0, 0.5)

    return new_soc, current, new_voltage, temp


def discharge_model(soc_pct, ambient_temp):
    """放电模型 (骑行消耗)"""
    voltage = voltage_from_soc(soc_pct)
    current = -0.5 + random.gauss(0, 0.05)
    soc_decrement = (0.5 * 0.5) / (CAPACITY_AH * 1000) * 100
    new_soc = max(0, soc_pct - soc_decrement)
    new_voltage = voltage_from_soc(new_soc)
    temp = ambient_temp + abs(current) * 1.5 + random.gauss(0, 0.2)
    return new_soc, current, new_voltage, temp


def ambient_temp_model(hour, city_base_temp):
    """真实昼夜温度变化 (正弦曲线)"""
    base = city_base_temp + 6 * math.sin((hour - 6) * math.pi / 12)
    return base + random.gauss(0, 0.8)


def simulate_battery_data(battery_id="BAT-017", scenario="S2_drift", days=7):
    """
    基于真实物理的电池数据模拟器
    scenario: S1稳态 / S2老化 / S3高温快充 / S4多源冲突 / S5数据缺失
    """
    random.seed(hash(battery_id) % 100000)

    base_time = datetime(2026, 12, 14, 0, 0, 0)
    points = []
    n_points = days * 48  # 48 points/day (30min interval)

    soc = 50 + random.uniform(-15, 15)
    ir = R_INTERNAL_NEW + random.uniform(-5, 5)

    # 场景参数
    if scenario == "S1_steady":
        age_factor = 0.05
        heat_factor = 1.0
        city_temp = 18
    elif scenario == "S2_drift":
        age_factor = 0.15
        heat_factor = 1.0
        city_temp = 16
    elif scenario == "S3_heat":
        age_factor = 0.08
        heat_factor = 1.3
        city_temp = 28
    elif scenario == "S4_conflict":
        age_factor = 0.12
        heat_factor = 1.2
        city_temp = 20
    else:
        age_factor = 0.10
        heat_factor = 1.0
        city_temp = 17

    for i in range(n_points):
        ts = base_time + timedelta(minutes=30 * i)
        hour = ts.hour

        ambient = ambient_temp_model(hour, city_temp)

        is_charging = (22 <= hour or hour < 6)
        is_peak_charge = (18 <= hour < 22)
        fast_charge = (scenario == "S3_heat" and is_peak_charge and i > 100)

        if is_charging or is_peak_charge:
            soc, current, voltage, temp = cc_cv_charge(
                soc, ir, ambient, heat_factor, fast_charge)
            charge_state = "charging"
        else:
            soc, current, voltage, temp = discharge_model(soc, ambient)
            charge_state = "discharging" if soc > 10 else "idle"

        # S2: 内阻渐进增长 (真实老化曲线)
        if scenario == "S2_drift":
            daily_ir_growth = 1.5 * age_factor * 5
            day_index = i // 48
            ir = R_INTERNAL_NEW + daily_ir_growth * day_index + random.gauss(0, 0.5)

        # S3: 高温加速老化 (独立增长, 不与温度正反馈)
        if scenario == "S3_heat":
            day_index = i // 48
            ir = R_INTERNAL_NEW + 2.0 * day_index + random.gauss(0, 0.5)

        # S4: 充电桩电流尖峰 (模拟接触不良)
        if scenario == "S4_conflict" and 200 < i < 212 and is_charging:
            current = 6.8 + random.gauss(0, 0.2)
            temp += 3.0

        voltage += random.gauss(0, 0.02)

        # 温度上限 (热失控前)
        temp = min(temp, 58.0)

        # S5: 随机数据缺失 (模拟 BMS 掉线)
        if scenario == "S5_degraded" and random.random() < 0.35:
            continue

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
    conn = get_db()
    create_tables(conn)
    count = conn.execute("SELECT COUNT(*) FROM battery_samples").fetchone()[0]
    if count == 0:
        scenarios = ["S1_steady", "S2_drift", "S3_heat", "S4_conflict", "S5_degraded"]
        total = 0
        for sc in scenarios:
            pts = simulate_battery_data(battery_id=f"BAT-{sc[:2]}", scenario=sc)
            total += insert_data(conn, pts)
        print(f"已生成 {total} 条电池数据 (5 个场景, 基于真实锂电池物理模型)")
    else:
        print(f"数据库已有 {count} 条数据, 跳过生成")
    conn.close()


if __name__ == "__main__":
    init_database()
