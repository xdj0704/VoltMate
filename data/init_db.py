"""
VoltMate 数据初始化与模拟器 - 基于真实锂电池物理模型
48V 13S5P 锂离子电池 (ICR18650 3.7V 2000mAh)

真实参数来源:
- 13S 串联, 标称 48V (13×3.7V), 满充 54.6V (13×4.2V)
- CC-CV 充电: 恒流 2A 至 54.6V, 恒压阶段电流衰减
- 电压-SOC: 非线性, 30-80% 平台区
- 内阻: 新电池 37-42mOhm (力神18650实测), 200循环后 50-60mOhm, 500循环后 70-90mOhm
  老化曲线为 sqrt 型: 初期慢, 中后期加速
- 温度: 充电自发热 I²R, 正常 25-40°C, 快充 40-55ﾰC
- 故障注入: BMS掉线/传感器漂移/充电桩接触不良
- 电池编号: 城市码+日期+序号 (如 NJ-20261214-003)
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
R_INTERNAL_NEW = 38   # 新电池内阻 (mOhm) — 力神18650实测 37-39mOhm

# 场景 → 电池编号映射 (城市码+日期+序号)
SCENARIO_BATTERY_MAP = {
    "S1_steady":   "NJ-20261201-001",  # 南京
    "S2_drift":   "NJ-20261208-002",  # 南京 (同城不同日)
    "S3_heat":    "SH-20261215-003",  # 上海
    "S4_conflict": "SZ-20261220-004", # 苏州
    "S5_degraded": "HZ-20261225-005", # 杭州
}

# 场景 → 城市基础温度
SCENARIO_CITY_TEMP = {
    "S1_steady":   ("南京", 18),
    "S2_drift":   ("南京", 16),
    "S3_heat":    ("上海", 28),
    "S4_conflict": ("苏州", 20),
    "S5_degraded": ("杭州", 17),
}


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


def realistic_ir_growth(cycle_count, scenario):
    """
    真实内阻老化曲线 (sqrt 型, 基于论文数据)
    新电池 38mOhm, 200循环 ~55mOhm, 500循环 ~80mOhm
    高温场景加速老化
    """
    if scenario == "S1_steady":
        k = 0.8   # 轻微老化
    elif scenario == "S2_drift":
        k = 2.5   # 中度老化 (主要演示场景)
    elif scenario == "S3_heat":
        k = 3.0   # 高温加速
    elif scenario == "S4_conflict":
        k = 2.0
    else:
        k = 1.5

    # sqrt 曲线: 初期增长慢, 中后期加速
    ir = R_INTERNAL_NEW + k * math.sqrt(max(cycle_count, 0))
    return ir


def cc_cv_charge(soc_pct, ir_mohm, ambient_temp, heat_factor=1.0, fast_charge=False):
    """真实 CC-CV 充电模型"""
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

    heat_gen = (current ** 2) * (ir_mohm / 1000)
    temp_rise = heat_gen * 40 * heat_factor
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


def inject_faults(i, scenario, voltage, current, temp, ir):
    """
    故障注入:
    - BMS 偶发掉线 (所有场景 2% 概率, S5 35%)
    - 传感器漂移 (电压读数缓慢偏移)
    - 充电桩接触不良 (电流间歇尖峰)
    """
    # S5: 高概率掉线
    if scenario == "S5_degraded":
        if random.random() < 0.35:
            return None  # 掉线, 不记录

    # 其他场景: 偶发掉线 (2%)
    if random.random() < 0.02:
        return None

    # 传感器漂移: 电压读数随时间缓慢偏移 (模拟探头老化)
    drift = random.gauss(0, 0.003) * (i / 100)  # 越往后漂移越大
    voltage += drift

    # 充电桩接触不良: 偶发电流尖峰 (S4 更高概率)
    spike_prob = 0.03 if scenario == "S4_conflict" else 0.008
    if random.random() < spike_prob and current > 1.5:
        current = current * random.uniform(1.8, 2.5)  # 电流尖峰
        temp += random.uniform(2, 5)  # 温度突升

    return voltage, current, temp, ir


def simulate_battery_data(battery_id=None, scenario="S2_drift", days=7):
    """基于真实物理的电池数据模拟器"""
    if battery_id is None:
        battery_id = SCENARIO_BATTERY_MAP.get(scenario, f"BAT-{scenario[:2]}")

    random.seed(hash(battery_id) % 100000)

    base_time = datetime(2026, 12, 14, 0, 0, 0)
    points = []
    n_points = days * 48

    soc = 50 + random.uniform(-15, 15)
    cycle_count = 0  # 累计循环数 (用于老化曲线)

    city_name, city_temp = SCENARIO_CITY_TEMP.get(scenario, ("南京", 18))

    # 场景参数
    if scenario == "S1_steady":
        heat_factor = 1.0
    elif scenario == "S2_drift":
        heat_factor = 1.0
    elif scenario == "S3_heat":
        heat_factor = 1.3
    elif scenario == "S4_conflict":
        heat_factor = 1.2
    else:
        heat_factor = 1.0

    for i in range(n_points):
        ts = base_time + timedelta(minutes=30 * i)
        hour = ts.hour

        ambient = ambient_temp_model(hour, city_temp)

        is_charging = (22 <= hour or hour < 6)
        is_peak_charge = (18 <= hour < 22)
        fast_charge = (scenario == "S3_heat" and is_peak_charge and i > 100)

        if is_charging or is_peak_charge:
            ir = realistic_ir_growth(cycle_count, scenario)
            soc, current, voltage, temp = cc_cv_charge(
                soc, ir, ambient, heat_factor, fast_charge)
            charge_state = "charging"
            cycle_count += 0.5
        else:
            soc, current, voltage, temp = discharge_model(soc, ambient)
            charge_state = "discharging" if soc > 10 else "idle"

        # S4: 充电桩电流尖峰 (确定性, 模拟接触不良)
        if scenario == "S4_conflict" and 200 < i < 212 and is_charging:
            current = 6.8 + random.gauss(0, 0.2)
            temp += 3.0

        # 故障注入
        result = inject_faults(i, scenario, voltage, current, temp, ir)
        if result is None:
            continue  # BMS 掉线, 跳过此点
        voltage, current, temp, ir = result

        voltage += random.gauss(0, 0.02)

        # 温度上限 (热失控前)
        temp = min(temp, 58.0)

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
            pts = simulate_battery_data(scenario=sc)
            total += insert_data(conn, pts)
        print(f"已生成 {total} 条电池数据 (5 个场景, 真实物理模型+故障注入)")
    else:
        print(f"数据库已有 {count} 条数据, 跳过生成")
    conn.close()


if __name__ == "__main__":
    init_database()
