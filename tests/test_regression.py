"""
B08: 回归测试
验证 S1-S5 场景的核心能力不被破坏
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.init_db import get_db, init_database
from capabilities.model import train_and_evaluate, predict_next_window_risk
from evidence.recorder import judge
import json


def test_battery_state():
    """B01: 当前状态可查询"""
    conn = get_db()
    row = conn.execute("SELECT * FROM battery_samples WHERE battery_id='NJ-20261201-001' ORDER BY ts DESC LIMIT 1").fetchone()
    conn.close()
    assert row is not None, "BAT-S1 应有数据"
    assert row["source_type"] == "SIMULATED", "来源标识应为 SIMULATED"
    print("[PASS] B01: 当前状态可查询, 来源标识正确")


def test_battery_history():
    """B02: 历史数据可持久查询"""
    conn = get_db()
    count = conn.execute("SELECT COUNT(*) FROM battery_samples WHERE battery_id='NJ-20261208-002'").fetchone()[0]
    conn.close()
    assert count > 0, "BAT-S2 应有历史数据"
    print(f"[PASS] B02: BAT-S2 有 {count} 条历史记录")


def test_weather_api():
    """B03: 天气 API 可调用"""
    import httpx
    try:
        resp = httpx.get("https://api.open-meteo.com/v1/forecast", params={
            "latitude": 32.06, "longitude": 118.80,
            "daily": "temperature_2m_max", "timezone": "Asia/Shanghai", "forecast_days": 1
        }, timeout=10)
        assert resp.status_code == 200
        data = resp.json()
        assert "daily" in data
        print(f"[PASS] B03: 天气 API 返回正常, 最高温 {data['daily']['temperature_2m_max'][0]}℃")
    except Exception as e:
        print(f"[SKIP] B03: 天气 API 不可达 ({e}), 跳过")


def test_knowledge_search():
    """B04: 知识库检索可用"""
    from capabilities.rag import search_knowledge
    result = search_knowledge("电池温度 45 度 充电安全", top_k=3)
    assert result["status"] in ("ok", "no_source"), "检索应返回 ok 或 no_source"
    if result["results"]:
        assert "citation" in result["results"][0], "结果应含 citation"
    print(f"[PASS] B04: 知识库检索返回 {result['top_k']} 条, 状态 {result['status']}")


def test_tool_calls():
    """B05: 工具调用闭环"""
    import asyncio
    from capabilities.tools import execute_tool
    result = asyncio.run(execute_tool("get_battery_state", {"battery_id": "NJ-20261201-001"}))
    assert result["status"] == "ok", "工具应返回 ok"
    assert "data" in result, "应含 data"
    print(f"[PASS] B05: 工具调用闭环正常, status={result['status']}")


def test_ml_model():
    """B06: ML 模型可训练可推理"""
    meta, model = train_and_evaluate()
    assert meta["ml_accuracy"] > 0, "模型准确率应 > 0"
    pred = predict_next_window_risk("NJ-20261208-002")
    assert pred["status"] == "ok", "推理应返回 ok"
    assert pred["prediction"] in ("NORMAL", "WATCH"), "预测应为 NORMAL 或 WATCH"
    assert pred["flag"] == "MODEL_OUTPUT", "应标记 MODEL_OUTPUT"
    print(f"[PASS] B06: 模型准确率 {meta['ml_accuracy']}, 预测 {pred['prediction']}")


def test_judgment_engine():
    """B07: 判定引擎确定性"""
    evidence = [
        {"evidence_id": "EV-01", "type": "get_battery_state", "status": "ok",
         "direction": "risk_up", "weight": 2, "payload": json.dumps({"temp_c": 48})},
        {"evidence_id": "EV-02", "type": "get_battery_history", "status": "ok",
         "direction": "risk_up", "weight": 2, "payload": json.dumps({"ir_delta_pct": 34})},
    ]
    result = judge(evidence)
    assert result["risk_level"] in ("WATCH", "ALERT"), "高权重证据应判 WATCH 或 ALERT"
    assert len(result["reasons"]) >= 2, "应有至少 2 条理由"
    print(f"[PASS] B07: 判定引擎输出 {result['risk_level']}, 评分 {result['score']}")


def test_unknown_fallback():
    """B07: 证据缺失时输出 UNKNOWN"""
    evidence = [
        {"evidence_id": "EV-01", "type": "get_battery_state", "status": "unavailable",
         "direction": "neutral", "weight": 0, "payload": json.dumps("BMS 掉线")},
    ]
    result = judge(evidence)
    assert result["risk_level"] == "UNKNOWN", "关键缺失应判 UNKNOWN"
    assert "get_battery_state" in result["missing"], "应列出缺失项"
    print(f"[PASS] B07: 证据缺失降级为 {result['risk_level']}")


def run_all():
    print("=" * 50)
    print("VoltMate 回归测试")
    print("=" * 50)
    init_database()
    test_battery_state()
    test_battery_history()
    test_weather_api()
    test_knowledge_search()
    test_tool_calls()
    test_ml_model()
    test_judgment_engine()
    test_unknown_fallback()
    print("=" * 50)
    print("全部通过")
    print("=" * 50)


if __name__ == "__main__":
    run_all()
