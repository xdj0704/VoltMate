"""
B06: 传统机器学习闭环
数据集 → 特征/标签 → 训练/测试 → 基线 → 评估 → 保存/重载 → 推理
"""
import os
import json
import joblib
import math
import numpy as np
import pandas as pd
from datetime import datetime, timedelta, timezone
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from data.init_db import get_db

CST = timezone(timedelta(hours=8))
MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
MODEL_VERSION = "risk-clf-v1.0"

FEATURES = [
    "temp_current", "temp_mean_6h", "temp_rise", "temp_slope",
    "voltage_mean", "voltage_std", "current_mean",
    "ir_current", "ir_delta", "soc", "ambient_temp"
]


def _load_samples():
    """从 SQLite 加载全部电池样本"""
    conn = get_db()
    rows = conn.execute("SELECT * FROM battery_samples ORDER BY battery_id, ts").fetchall()
    conn.close()
    return [dict(r) for r in rows]


def _window_features(samples, window_size=6):
    """将连续样本切为窗口特征"""
    windows = []
    for i in range(len(samples) - window_size):
        win = samples[i:i + window_size + 4]  # 6 输入 + 4 预测
        inp = win[:window_size]
        fut = win[window_size:window_size + 4]

        feats = {}
        temps = [s["temp_c"] for s in inp]
        volts = [s["voltage_v"] for s in inp]
        currents = [s["current_a"] for s in inp]
        irs = [s["internal_resistance_mohm"] for s in inp]

        feats["temp_current"] = inp[-1]["temp_c"]
        feats["temp_mean_6h"] = sum(temps) / len(temps)
        feats["temp_rise"] = temps[-1] - temps[0]
        feats["temp_slope"] = (temps[-1] - temps[0]) / max(len(temps) - 1, 1) * 10  # per 10min
        feats["voltage_mean"] = sum(volts) / len(volts)
        feats["voltage_std"] = _std(volts)
        feats["current_mean"] = sum(currents) / len(currents)
        feats["ir_current"] = inp[-1]["internal_resistance_mohm"]
        feats["ir_delta"] = irs[-1] - irs[0]
        feats["soc"] = inp[-1]["soc_pct"]
        feats["ambient_temp"] = inp[-1]["ambient_temp_c"]

        # 标签: 未来 2-4 点的透明规则
        fut_temps = [s["temp_c"] for s in fut]
        fut_max_temp = max(fut_temps) if fut_temps else 0
        ir_start = inp[0]["internal_resistance_mohm"]
        ir_end = inp[-1]["internal_resistance_mohm"]
        ir_rise_pct = ((ir_end - ir_start) / ir_start * 100) if ir_start > 0 else 0
        temp_rise_10min = (fut_max_temp - inp[-1]["temp_c"]) * 2.5  # approx per 10min

        label = 1 if (fut_max_temp >= 45 or temp_rise_10min >= 3 or ir_rise_pct >= 10) else 0

        windows.append({**feats, "label": label, "battery_id": inp[0]["battery_id"],
                        "ts_start": inp[0]["ts"], "ts_end": inp[-1]["ts"]})
    return windows


def _std(vals):
    if not vals:
        return 0
    m = sum(vals) / len(vals)
    return math.sqrt(sum((v - m) ** 2 for v in vals) / len(vals))


def build_dataset():
    """构建训练/测试数据集 (按时间切分: 前5天训练, 后2天测试)"""
    samples = _load_samples()
    # 按电池分组
    by_battery = {}
    for s in samples:
        bid = s["battery_id"]
        by_battery.setdefault(bid, []).append(s)

    all_windows = []
    for bid, bat_samples in by_battery.items():
        bat_samples.sort(key=lambda x: x["ts"])
        all_windows.extend(_window_features(bat_samples))

    df = pd.DataFrame(all_windows)
    # 按时间排序后切分 (前 5/7 训练, 后 2/7 测试)
    df = df.sort_values("ts_start").reset_index(drop=True)
    split_idx = int(len(df) * 5 / 7)
    train_df = df.iloc[:split_idx]
    test_df = df.iloc[split_idx:]

    X_train = train_df[FEATURES].values
    y_train = train_df["label"].values
    X_test = test_df[FEATURES].values
    y_test = test_df["label"].values

    return X_train, y_train, X_test, y_test, train_df, test_df


def train_and_evaluate():
    """训练模型 + 评估 + 保存"""
    X_train, y_train, X_test, y_test, train_df, test_df = build_dataset()

    # 朴素基线: 多数类
    majority = 1 if sum(y_train) > len(y_train) / 2 else 0
    baseline_pred = np.full(len(y_test), majority)
    baseline_acc = (baseline_pred == y_test).mean()

    # ML 模型
    model = RandomForestClassifier(n_estimators=50, max_depth=5, random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    report = classification_report(y_test, y_pred, target_names=["NORMAL", "WATCH"], output_dict=True)
    cm = confusion_matrix(y_test, y_pred)

    # 保存
    os.makedirs(MODEL_DIR, exist_ok=True)
    model_path = os.path.join(MODEL_DIR, f"{MODEL_VERSION}.joblib")
    joblib.dump(model, model_path)

    meta = {
        "model_version": MODEL_VERSION,
        "features": FEATURES,
        "window_size": 6,
        "train_size": len(X_train),
        "test_size": len(X_test),
        "baseline_accuracy": round(float(baseline_acc), 4),
        "ml_accuracy": round(float(report["accuracy"]), 4),
        "ml_f1": round(float(report["macro avg"]["f1-score"]), 4),
        "ml_recall_watch": round(float(report["WATCH"]["recall"]), 4),
        "confusion_matrix": cm.tolist(),
        "trained_at": datetime.now(CST).isoformat(),
    }
    meta_path = os.path.join(MODEL_DIR, f"{MODEL_VERSION}.meta.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    return meta, model


def predict_next_window_risk(battery_id="BAT-017"):
    """对最新窗口推理"""
    model_path = os.path.join(MODEL_DIR, f"{MODEL_VERSION}.joblib")
    if not os.path.exists(model_path):
        train_and_evaluate()

    model = joblib.load(model_path)
    samples = [s for s in _load_samples() if s["battery_id"] == battery_id]
    samples.sort(key=lambda x: x["ts"])
    if len(samples) < 10:
        return {"status": "error", "prediction": None, "model_version": MODEL_VERSION,
                "error": "样本不足"}
    win = samples[-10:]
    inp = win[:6]
    feats = {}
    temps = [s["temp_c"] for s in inp]
    volts = [s["voltage_v"] for s in inp]
    currents = [s["current_a"] for s in inp]
    irs = [s["internal_resistance_mohm"] for s in inp]
    feats["temp_current"] = inp[-1]["temp_c"]
    feats["temp_mean_6h"] = sum(temps) / len(temps)
    feats["temp_rise"] = temps[-1] - temps[0]
    feats["temp_slope"] = (temps[-1] - temps[0]) / max(len(temps) - 1, 1) * 10
    feats["voltage_mean"] = sum(volts) / len(volts)
    feats["voltage_std"] = _std(volts)
    feats["current_mean"] = sum(currents) / len(currents)
    feats["ir_current"] = inp[-1]["internal_resistance_mohm"]
    feats["ir_delta"] = irs[-1] - irs[0]
    feats["soc"] = inp[-1]["soc_pct"]
    feats["ambient_temp"] = inp[-1]["ambient_temp_c"]

    X = np.array([[feats[f] for f in FEATURES]])
    prob = model.predict_proba(X)[0]
    pred = model.predict(X)[0]
    risk_level = "WATCH" if pred == 1 else "NORMAL"

    return {
        "status": "ok",
        "prediction": risk_level,
        "probability_watch": round(float(prob[1]), 4),
        "model_version": MODEL_VERSION,
        "features_used": feats,
        "flag": "MODEL_OUTPUT",
    }


if __name__ == "__main__":
    meta, model = train_and_evaluate()
    print(f"模型版本: {meta['model_version']}")
    print(f"训练集: {meta['train_size']}  测试集: {meta['test_size']}")
    print(f"基线准确率: {meta['baseline_accuracy']}")
    print(f"ML准确率: {meta['ml_accuracy']}  F1: {meta['ml_f1']}")
    print(f"WATCH召回率: {meta['ml_recall_watch']}")
    print(f"混淆矩阵: {meta['confusion_matrix']}")
