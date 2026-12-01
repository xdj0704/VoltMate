"""
VoltMate 演示脚本
5 分钟现场演示: 一条主线讲完
"""
import sys
import os
import asyncio
import json

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.init_db import init_database
from capabilities.tools import execute_tool
from capabilities.model import train_and_evaluate, predict_next_window_risk
from evidence.recorder import EvidenceRecorder, judge, explain_with_llm


async def demo():
    print("=" * 60)
    print("VoltMate 电池安全官 - 现场演示脚本")
    print("=" * 60)

    # 初始化
    print("\n[0:00] 初始化数据库...")
    init_database()

    # 训练模型
    print("[0:10] 训练 ML 模型...")
    meta, _ = train_and_evaluate()
    print(f"  模型版本: {meta['model_version']}")
    print(f"  训练集: {meta['train_size']}  测试集: {meta['test_size']}")
    print(f"  基线准确率: {meta['baseline_accuracy']}")
    print(f"  ML准确率: {meta['ml_accuracy']}  F1: {meta['ml_f1']}")
    print(f"  WATCH召回率: {meta['ml_recall_watch']}")
    print(f"  混淆矩阵: {meta['confusion_matrix']}")

    # S2 漂移场景
    print("\n[0:40] S2 渐进漂移场景 - BAT-S2")
    recorder = EvidenceRecorder("DEMO-S2")
    r1 = await execute_tool("get_battery_state", {"battery_id": "NJ-20261208-002"})
    await recorder.record_tool_call("get_battery_state", {"battery_id": "NJ-20261208-002"}, r1)
    print(f"  Tool 1: get_battery_state → {r1['status']}")
    if r1.get("data"):
        print(f"    温度: {r1['data'].get('temp_c')}℃  内阻: {r1['data'].get('internal_resistance_mohm')} mΩ")

    r2 = await execute_tool("get_battery_history", {"battery_id": "NJ-20261208-002", "hours": 24})
    await recorder.record_tool_call("get_battery_history", {"battery_id": "NJ-20261208-002", "hours": 24}, r2)
    print(f"  Tool 2: get_battery_history → {r2['status']}")
    if r2.get("data"):
        print(f"    内阻变化: {r2['data'].get('ir_delta_pct')}%  最高温: {r2['data'].get('temp_max')}℃")

    r3 = await execute_tool("get_weather_forecast", {"location": "南京"})
    await recorder.record_tool_call("get_weather_forecast", {"location": "南京"}, r3)
    print(f"  Tool 3: get_weather_forecast → {r3['status']}")

    r4 = await execute_tool("search_battery_knowledge", {"query": "电池温度异常 充电安全", "top_k": 3})
    await recorder.record_tool_call("search_battery_knowledge", {"query": "电池温度异常", "top_k": 3}, r4)
    print(f"  Tool 4: search_battery_knowledge → {r4['status']}")

    r5 = predict_next_window_risk("NJ-20261208-002")
    print(f"  Tool 5: predict_next_window_risk → {r5['status']}  预测: {r5.get('prediction')}")

    # 判定
    judgment = judge(recorder.evidence, r5 if r5.get("status") == "ok" else None)
    print(f"\n[1:20] 判定结果:")
    print(f"  风险等级: {judgment['risk_level']}")
    print(f"  评分: {judgment['score']}")
    print(f"  置信度: {judgment['confidence']}")
    print(f"  理由: {len(judgment['reasons'])} 条")
    for r in judgment["reasons"]:
        print(f"    - {r['text']}")
    if judgment["conflicts"]:
        print(f"  冲突: {len(judgment['conflicts'])} 处")
    if judgment["missing"]:
        print(f"  缺失: {judgment['missing']}")

    # LLM 解释
    explanation = await explain_with_llm(judgment, recorder.evidence)
    print(f"\n[2:00] LLM 解释:")
    print(f"  {explanation}")

    # S4 冲突场景
    print("\n[2:40] S4 多源分歧场景 - BAT-S4")
    recorder4 = EvidenceRecorder("DEMO-S4")
    r1 = await execute_tool("get_battery_state", {"battery_id": "SZ-20261220-004"})
    await recorder4.record_tool_call("get_battery_state", {"battery_id": "SZ-20261220-004"}, r1)
    r2 = await execute_tool("get_battery_history", {"battery_id": "SZ-20261220-004", "hours": 24})
    await recorder4.record_tool_call("get_battery_history", {"battery_id": "SZ-20261220-004", "hours": 24}, r2)
    j4 = judge(recorder4.evidence)
    print(f"  判定: {j4['risk_level']}  冲突: {len(j4['conflicts'])} 处")
    if j4["conflicts"]:
        print(f"    冲突说明: {j4['conflicts'][0]['note']}")

    # S5 降级场景
    print("\n[3:20] S5 证据退化场景 - BAT-S5")
    recorder5 = EvidenceRecorder("DEMO-S5")
    # 模拟 BMS 掉线
    r = await execute_tool("get_battery_state", {"battery_id": "BAT-NONEXIST"})
    await recorder5.record_tool_call("get_battery_state", {"battery_id": "BAT-NONEXIST"}, r)
    j5 = judge(recorder5.evidence)
    print(f"  判定: {j5['risk_level']}  缺失: {j5['missing']}")
    print(f"  行动: {j5['actions'][0] if j5['actions'] else '无'}")

    print("\n" + "=" * 60)
    print("演示结束")
    print("=" * 60)


if __name__ == "__main__":
    asyncio.run(demo())
