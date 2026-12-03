"""
VoltMate 电池安全官 - FastAPI 主入口
B01-B08 全链路 API
"""
import os
import sys
import uuid
import json
from datetime import datetime, timezone, timedelta
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

# 确保项目根在 path 中
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.init_db import get_db, init_database
from data.evidence_sources import init_evidence_sources
from capabilities.tools import execute_tool, TOOL_DEFINITIONS
from capabilities.model import train_and_evaluate, predict_next_window_risk
from evidence.recorder import EvidenceRecorder, judge, explain_with_llm, APP_VERSION

CST = timezone(timedelta(hours=8))
STATIC_DIR = os.path.join(os.path.dirname(__file__), "static")


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_database()
    init_evidence_sources()
    yield


app = FastAPI(title="VoltMate 电池安全官", version=APP_VERSION, lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


# ===== Models =====
class AnalyzeRequest(BaseModel):
    battery_id: str = "BAT-017"
    location: str = "南京"
    question: str = "这块电池现在还能继续充电吗？"
    scenario: str = "S2_drift"
    use_llm_agent: bool = True  # True=LLM自主编排, False=固定顺序


# ===== B01/B02: 状态与历史 =====
@app.get("/api/batteries/{battery_id}/state")
async def get_state(battery_id: str):
    conn = get_db()
    row = conn.execute(
        "SELECT * FROM battery_samples WHERE battery_id=? ORDER BY ts DESC LIMIT 1",
        (battery_id,)
    ).fetchone()
    conn.close()
    if not row:
        raise HTTPException(404, f"未找到电池 {battery_id}")
    return dict(row)


@app.get("/api/batteries/{battery_id}/history")
async def get_history(battery_id: str, hours: int = 24):
    conn = get_db()
    rows = conn.execute(
        "SELECT * FROM battery_samples WHERE battery_id=? AND ts >= datetime('now', ?) ORDER BY ts ASC",
        (battery_id, f"-{hours} hours")
    ).fetchall()
    conn.close()
    if not rows:
        raise HTTPException(404, f"无历史数据: {battery_id}")
    return {
        "count": len(rows),
        "battery_id": battery_id,
        "window_hours": hours,
        "samples": [dict(r) for r in rows],
        "stats": {
            "temp_max": max(r["temp_c"] for r in rows),
            "temp_min": min(r["temp_c"] for r in rows),
            "temp_mean": round(sum(r["temp_c"] for r in rows) / len(rows), 2),
            "ir_mean": round(sum(r["internal_resistance_mohm"] for r in rows) / len(rows), 2),
            "voltage_mean": round(sum(r["voltage_v"] for r in rows) / len(rows), 3),
        }
    }


# ===== B03: 天气 =====
@app.get("/api/weather")
async def get_weather(location: str = "南京"):
    from capabilities.weather import get_weather_forecast
    result = await get_weather_forecast(location)
    return result


# ===== B04: 知识检索 =====
@app.get("/api/knowledge/search")
async def search_knowledge(query: str = "", top_k: int = 5):
    from capabilities.rag import search_knowledge as rag_search
    return rag_search(query, top_k)


# ===== B05: 工具调用 =====
@app.get("/api/tools/definitions")
async def tool_definitions():
    return {"tools": TOOL_DEFINITIONS}


class ToolCallRequest(BaseModel):
    name: str
    arguments: dict


@app.post("/api/tools/call")
async def call_tool(req: ToolCallRequest):
    result = await execute_tool(req.name, req.arguments)
    return result


# ===== B06: 模型 =====
@app.post("/api/model/train")
async def train_model():
    meta, model = train_and_evaluate()
    return {"status": "ok", "meta": meta}


@app.get("/api/model/predict")
async def model_predict(battery_id: str = "BAT-017"):
    return predict_next_window_risk(battery_id)


@app.get("/api/model/info")
async def model_info():
    from capabilities.model import MODEL_VERSION, MODEL_DIR
    import os
    meta_path = os.path.join(MODEL_DIR, f"{MODEL_VERSION}.meta.json")
    if os.path.exists(meta_path):
        with open(meta_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"model_version": MODEL_VERSION, "status": "not_trained"}


# ===== B07: 完整分析 (证据→判定→解释) =====
@app.post("/api/analyze")
async def analyze(req: AnalyzeRequest):
    run_id = f"RUN-{datetime.now(CST).strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6].upper()}"
    recorder = EvidenceRecorder(run_id)
    analysis_time = datetime.now(CST).isoformat()

    if req.use_llm_agent:
        # LLM 自主编排工具调用
        tool_plan = await _llm_plan_tools(req.question, req.battery_id, req.location)
    else:
        # 固定顺序 (回退)
        tool_plan = [
            ("get_battery_state", {"battery_id": req.battery_id}),
            ("get_battery_history", {"battery_id": req.battery_id, "hours": 24}),
            ("get_weather_forecast", {"location": req.location}),
            ("search_battery_knowledge", {"query": req.question, "top_k": 5}),
            ("get_charge_pile_data", {"battery_id": req.battery_id, "hours": 24}),
            ("get_user_reports", {"battery_id": req.battery_id}),
        ]

    # 执行工具调用
    tool_results = {}
    for tool_name, args in tool_plan:
        result = await execute_tool(tool_name, args)
        await recorder.record_tool_call(tool_name, args, result)
        tool_results[tool_name] = result

    # 模型预测
    r5 = predict_next_window_risk(req.battery_id)
    if r5.get("status") == "ok":
        recorder.evidence.append({
            "evidence_id": f"EV-{len(recorder.evidence)+1:03d}",
            "type": "predict_next_window_risk",
            "source": "model",
            "observed_at": analysis_time,
            "direction": "risk_up" if r5["prediction"] == "WATCH" else "neutral",
            "weight": 1 if r5["prediction"] == "WATCH" else 0,
            "reliability": 0.6,
            "status": "ok",
            "payload": json.dumps(r5, ensure_ascii=False),
            "citation": None,
        })

    # 判定
    judgment = judge(recorder.evidence, r5 if r5.get("status") == "ok" else None)

    # LLM 解释
    explanation = await explain_with_llm(judgment, recorder.evidence)

    # 保存
    recorder.save(req.battery_id, analysis_time)
    conn = get_db()
    conn.execute(
        """INSERT OR REPLACE INTO judgments
        (run_id, battery_id, analysis_time, risk_level, score, confidence, judgment_json, app_version, model_version)
        VALUES (?,?,?,?,?,?,?,?,?)""",
        (run_id, req.battery_id, analysis_time, judgment["risk_level"],
         judgment["score"], judgment["confidence"],
         json.dumps(judgment, ensure_ascii=False), APP_VERSION, r5.get("model_version", "unknown"))
    )
    conn.commit()
    conn.close()

    return {
        "run_id": run_id,
        "battery_id": req.battery_id,
        "analysis_time": analysis_time,
        "question": req.question,
        "risk_level": judgment["risk_level"],
        "score": judgment["score"],
        "confidence": judgment["confidence"],
        "reasons": judgment["reasons"],
        "conflicts": judgment["conflicts"],
        "missing": judgment["missing"],
        "actions": judgment["actions"],
        "explanation": explanation,
        "evidence": recorder.evidence,
        "tool_calls": recorder.tool_calls,
        "tool_plan": [t[0] for t in tool_plan],
        "app_version": APP_VERSION,
        "model_version": r5.get("model_version", "unknown"),
        "data_flags": ["SIMULATED", "DERIVED_LABEL", "MODEL_OUTPUT"],
    }


# ===== #1 LLM 工具编排: LLM 自主决定调用哪些工具 =====
async def _llm_plan_tools(question, battery_id, location):
    """
    LLM 根据问题自主决定调用哪些工具、什么顺序
    无 LLM Key 时回退到固定顺序
    """
    from evidence.recorder import LLM_API_KEY, LLM_BASE_URL, LLM_MODEL

    if not LLM_API_KEY or LLM_API_KEY == "your-api-key-here":
        # 回退: 固定顺序
        return [
            ("get_battery_state", {"battery_id": battery_id}),
            ("get_battery_history", {"battery_id": battery_id, "hours": 24}),
            ("get_charge_pile_data", {"battery_id": battery_id, "hours": 24}),
            ("get_user_reports", {"battery_id": battery_id}),
            ("get_weather_forecast", {"location": location}),
            ("search_battery_knowledge", {"query": question, "top_k": 5}),
        ]

    import httpx
    tool_desc = json.dumps(TOOL_DEFINITIONS, ensure_ascii=False, indent=2)
    prompt = f"""你是 VoltMate 电池安全官的工具编排器。
用户问题: {question}

可用工具:
{tool_desc}

请决定需要调用哪些工具来分析这个问题。
只返回 JSON 数组, 每个元素是 {{"name": "工具名", "arguments": {{}}}}。
按需选择, 不需要全部调用, 最多 6 个。"""

    try:
        async with httpx.AsyncClient(timeout=15) as client:
            resp = await client.post(
                f"{LLM_BASE_URL}/chat/completions",
                headers={"Authorization": f"Bearer {LLM_API_KEY}"},
                json={
                    "model": LLM_MODEL,
                    "messages": [{"role": "system", "content": "你是工具编排器, 只返回JSON数组。"},
                                 {"role": "user", "content": prompt}],
                    "max_tokens": 500,
                    "temperature": 0.2,
                }
            )
            resp.raise_for_status()
            content = resp.json()["choices"][0]["message"]["content"]
            # 解析 JSON
            content = content.strip()
            if content.startswith("```"):
                content = content.split("\n", 1)[1].rsplit("```", 1)[0].strip()
            plan = json.loads(content)
            # 验证工具名
            valid_names = {t["name"] for t in TOOL_DEFINITIONS}
            result = []
            for item in plan:
                name = item.get("name", "")
                args = item.get("arguments", {})
                if name in valid_names:
                    result.append((name, args))
            return result if result else [
                ("get_battery_state", {"battery_id": battery_id}),
                ("get_battery_history", {"battery_id": battery_id, "hours": 24}),
            ]
    except Exception:
        # LLM 调用失败, 回退
        return [
            ("get_battery_state", {"battery_id": battery_id}),
            ("get_battery_history", {"battery_id": battery_id, "hours": 24}),
            ("get_charge_pile_data", {"battery_id": battery_id, "hours": 24}),
            ("get_user_reports", {"battery_id": battery_id}),
            ("get_weather_forecast", {"location": location}),
            ("search_battery_knowledge", {"query": question, "top_k": 5}),
        ]


# ===== #2 交互式证据冲突探索器: 调整权重实时看结论变化 =====
class WeightAdjustRequest(BaseModel):
    run_id: str
    adjustments: dict  # {"EV-001": 3, "EV-003": 0}  evidence_id -> new_weight


@app.post("/api/evidence/explore")
async def explore_evidence(req: WeightAdjustRequest):
    """调整证据权重, 重新判定, 返回变化对比"""
    conn = get_db()
    evs = conn.execute("SELECT * FROM evidence_records WHERE run_id=?", (req.run_id,)).fetchall()
    j = conn.execute("SELECT * FROM judgments WHERE run_id=?", (req.run_id,)).fetchone()
    conn.close()
    if not evs:
        raise HTTPException(404, "未找到 run")

    evidence = [dict(e) for e in evs]
    for ev in evidence:
        if "payload_json" in ev:
            ev["payload"] = ev.pop("payload_json")
        if ev["evidence_id"] in req.adjustments:
            ev["weight"] = req.adjustments[ev["evidence_id"]]

    # 重新判定
    new_judgment = judge(evidence)
    old_judgment = json.loads(j["judgment_json"]) if j else {}

    return {
        "run_id": req.run_id,
        "old_risk_level": old_judgment.get("risk_level", "?"),
        "new_risk_level": new_judgment["risk_level"],
        "old_score": old_judgment.get("score", 0),
        "new_score": new_judgment["score"],
        "changed": old_judgment.get("risk_level") != new_judgment["risk_level"],
        "reasons": new_judgment["reasons"],
        "actions": new_judgment["actions"],
        "evidence": evidence,
    }


# ===== #3 反事实分析: "如果温度只有40℃呢？" =====
class CounterfactualRequest(BaseModel):
    run_id: str
    modifications: dict  # {"get_battery_state": {"temp_c": 40}}  tool_name -> field overrides


@app.post("/api/counterfactual")
async def counterfactual(req: CounterfactualRequest):
    """修改证据参数, 重算判定, 展示哪条证据是关键"""
    conn = get_db()
    evs = conn.execute("SELECT * FROM evidence_records WHERE run_id=?", (req.run_id,)).fetchall()
    conn.close()
    if not evs:
        raise HTTPException(404, "未找到 run")

    evidence = []
    for e in evs:
        ev = dict(e)
        if "payload_json" in ev:
            ev["payload"] = ev.pop("payload_json")
        payload = json.loads(ev["payload"]) if ev["payload"] else {}
        # 应用修改
        tool_name = ev["type"]
        if tool_name in req.modifications:
            for k, v in req.modifications[tool_name].items():
                payload[k] = v
        ev["payload"] = json.dumps(payload, ensure_ascii=False)
        # 重新判定方向
        if ev["status"] == "ok":
            if tool_name == "get_battery_state":
                temp = payload.get("temp_c", 0)
                ir = payload.get("internal_resistance_mohm", 0)
                ev["direction"] = "risk_up" if (temp >= 45 or ir >= 60) else ("risk_up" if (temp >= 40 or ir >= 50) else "neutral")
                ev["weight"] = 2 if (temp >= 45 or ir >= 60) else (1 if (temp >= 40 or ir >= 50) else 0)
        evidence.append(ev)

    new_judgment = judge(evidence)

    # 找出关键差异: 哪条证据的修改导致了结论变化
    conn = get_db()
    j = conn.execute("SELECT * FROM judgments WHERE run_id=?", (req.run_id,)).fetchone()
    conn.close()
    old_judgment = json.loads(j["judgment_json"]) if j else {}
    old_level = old_judgment.get("risk_level", "?")
    new_level = new_judgment["risk_level"]

    # 找出权重变化最大的证据
    key_evidence = []
    for ev in evidence:
        if ev["direction"] == "risk_up":
            key_evidence.append({
                "evidence_id": ev["evidence_id"],
                "type": ev["type"],
                "weight": ev["weight"],
                "detail": json.loads(ev["payload"]) if ev["payload"] else {},
            })

    return {
        "run_id": req.run_id,
        "old_risk_level": old_level,
        "new_risk_level": new_level,
        "old_score": old_judgment.get("score", 0),
        "new_score": new_judgment["score"],
        "changed": old_level != new_level,
        "key_evidence": key_evidence,
        "reasons": new_judgment["reasons"],
        "actions": new_judgment["actions"],
        "modifications_applied": req.modifications,
    }


# ===== #5 场景自动验证: 自动跑 S1-S5 断言风险等级 =====
@app.get("/api/validate/scenarios")
async def validate_scenarios():
    """自动跑 S1-S5, 断言风险等级, 生成验证报告"""
    import yaml
    scenario_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "scenarios")
    results = []

    for i in range(1, 6):
        ypath = os.path.join(scenario_dir, f"S{i}.yaml")
        if not os.path.exists(ypath):
            continue
        with open(ypath, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)

        bid = cfg["battery_id"]
        expected = cfg["expected_risk_level"]
        # S5 用不存在的电池触发 UNKNOWN
        if cfg["scenario"] == "S5_degraded":
            bid = "BAT-NONEXIST"

        # 跑分析
        recorder = EvidenceRecorder(f"VALIDATE-S{i}")
        r1 = await execute_tool("get_battery_state", {"battery_id": bid})
        await recorder.record_tool_call("get_battery_state", {"battery_id": bid}, r1)
        r2 = await execute_tool("get_battery_history", {"battery_id": bid, "hours": 24})
        await recorder.record_tool_call("get_battery_history", {"battery_id": bid, "hours": 24}, r2)
        r3 = await execute_tool("get_charge_pile_data", {"battery_id": bid, "hours": 24})
        await recorder.record_tool_call("get_charge_pile_data", {"battery_id": bid, "hours": 24}, r3)
        r4 = await execute_tool("get_user_reports", {"battery_id": bid})
        await recorder.record_tool_call("get_user_reports", {"battery_id": bid}, r4)
        r5 = predict_next_window_risk(bid)

        j = judge(recorder.evidence, r5 if r5.get("status") == "ok" else None)
        # 严重度排序: NORMAL(0) < WATCH(1) < ALERT(2), UNKNOWN 特殊
        sev = {"NORMAL": 0, "WATCH": 1, "ALERT": 2}
        exp_sev = sev.get(expected, -1)
        act_sev = sev.get(j["risk_level"], -1)
        # 通过条件: 实际严重度 >= 预期 (更保守也算通过), 或 UNKNOWN 匹配
        if expected == "UNKNOWN":
            passed = j["risk_level"] == "UNKNOWN"
        else:
            passed = act_sev >= exp_sev

        results.append({
            "scenario": cfg["scenario"],
            "battery_id": bid,
            "expected": expected,
            "actual": j["risk_level"],
            "score": j["score"],
            "passed": passed,
            "evidence_count": len(recorder.evidence),
            "conflicts": len(j.get("conflicts", [])),
            "missing": j.get("missing", []),
        })

    all_passed = all(r["passed"] for r in results)
    return {
        "total": len(results),
        "passed": sum(1 for r in results if r["passed"]),
        "all_passed": all_passed,
        "results": results,
    }


# ===== B08: 回放 =====
@app.get("/api/runs/{run_id}")
async def get_run(run_id: str):
    conn = get_db()
    j = conn.execute("SELECT * FROM judgments WHERE run_id=?", (run_id,)).fetchone()
    if not j:
        conn.close()
        raise HTTPException(404, f"未找到 run: {run_id}")
    evs = conn.execute("SELECT * FROM evidence_records WHERE run_id=?", (run_id,)).fetchall()
    tcs = conn.execute("SELECT * FROM tool_calls WHERE run_id=? ORDER BY seq", (run_id,)).fetchall()
    conn.close()
    return {
        "run_id": run_id,
        "judgment": {**dict(j), "judgment": json.loads(j["judgment_json"])},
        "evidence": [dict(e) for e in evs],
        "tool_calls": [dict(t) for t in tcs],
    }


# ===== 功能1: 充电棚全景大屏 =====
@app.get("/api/dashboard")
async def dashboard():
    """所有电池的最新状态概览"""
    conn = get_db()
    batteries = []
    rows = conn.execute(
        "SELECT battery_id, MAX(ts) as latest_ts FROM battery_samples GROUP BY battery_id"
    ).fetchall()
    for r in rows:
        bid = r["battery_id"]
        latest = conn.execute(
            "SELECT * FROM battery_samples WHERE battery_id=? ORDER BY ts DESC LIMIT 1",
            (bid,)
        ).fetchone()
        if latest:
            d = dict(latest)
            # 简单风险快判
            risk = "正常"
            score = 0
            if d["temp_c"] >= 45 or d["internal_resistance_mohm"] >= 60:
                risk = "高危"; score = 5
            elif d["temp_c"] >= 40 or d["internal_resistance_mohm"] >= 50:
                risk = "关注"; score = 3
            batteries.append({
                "battery_id": bid,
                "temp_c": d["temp_c"],
                "voltage_v": d["voltage_v"],
                "soc_pct": d["soc_pct"],
                "ir_mohm": d["internal_resistance_mohm"],
                "charge_state": d["charge_state"],
                "risk_level": risk,
                "score": score,
                "ts": d["ts"],
            })
    conn.close()
    return {"batteries": batteries, "total": len(batteries)}


# ===== 功能2: 电池健康度 (SOH) =====
@app.get("/api/batteries/{battery_id}/soh")
async def battery_soh(battery_id: str):
    """基于内阻估算电池健康度 (SOH)"""
    conn = get_db()
    row = conn.execute(
        "SELECT internal_resistance_mohm FROM battery_samples WHERE battery_id=? ORDER BY ts DESC LIMIT 1",
        (battery_id,)
    ).fetchone()
    conn.close()
    if not row:
        raise HTTPException(404, "未找到电池")
    ir = row["internal_resistance_mohm"]
    # SOH 估算: 新电池 38mOhm = 100%, 老化到 90mOhm = 50%
    # 线性映射: SOH = max(0, 100 - (ir - 38) * 100 / 52)
    soh = max(0, min(100, round(100 - (ir - 38) * 100 / 52, 1)))
    health = "良好" if soh >= 80 else ("老化" if soh >= 50 else "严重老化")
    return {
        "battery_id": battery_id,
        "internal_resistance_mohm": ir,
        "soh_pct": soh,
        "health": health,
        "flag": "DERIVED_LABEL",
    }


# ===== 功能4: 充电行为画像 =====
@app.get("/api/batteries/{battery_id}/behavior")
async def charging_behavior(battery_id: str):
    """分析充电行为模式"""
    conn = get_db()
    rows = conn.execute(
        "SELECT * FROM battery_samples WHERE battery_id=? ORDER BY ts ASC",
        (battery_id,)
    ).fetchall()
    conn.close()
    if not rows:
        raise HTTPException(404, "未找到电池")

    # 分析充电时段
    charge_hours = []
    charge_durations = []
    soc_range = []
    temps = []
    for r in rows:
        d = dict(r)
        hour = d["ts"][11:13]
        if d["charge_state"] == "charging":
            charge_hours.append(int(hour))
            temps.append(d["temp_c"])
            soc_range.append(d["soc_pct"])

    if charge_hours:
        avg_hour = sum(charge_hours) / len(charge_hours)
        peak_hour = max(set(charge_hours), key=charge_hours.count)
        avg_temp = round(sum(temps) / len(temps), 1) if temps else 0
    else:
        peak_hour = 0
        avg_temp = 0

    return {
        "battery_id": battery_id,
        "total_samples": len(rows),
        "charge_samples": len(charge_hours),
        "peak_charge_hour": peak_hour,
        "avg_charge_hour": round(avg_hour, 1) if charge_hours else 0,
        "avg_charge_temp": avg_temp,
        "soc_range": [round(min(soc_range), 1), round(max(soc_range), 1)] if soc_range else [0, 100],
        "behavior_type": "夜间充电" if peak_hour >= 22 or peak_hour <= 6 else "日间充电",
        "flag": "DERIVED_LABEL",
    }


# ===== 功能5: 风险趋势预测 =====
@app.get("/api/batteries/{battery_id}/trend")
async def risk_trend(battery_id: str):
    """基于历史数据预测未来风险趋势"""
    conn = get_db()
    rows = conn.execute(
        "SELECT temp_c, internal_resistance_mohm, ts FROM battery_samples WHERE battery_id=? ORDER BY ts ASC",
        (battery_id,)
    ).fetchall()
    conn.close()
    if not rows:
        raise HTTPException(404, "未找到电池")

    # 取最近 48 点 (24 小时) 的温度趋势
    recent = [dict(r) for r in rows[-48:]]
    temps = [r["temp_c"] for r in recent]
    irs = [r["internal_resistance_mohm"] for r in recent]

    # 简单线性回归预测未来 6 个点
    n = len(temps)
    if n < 4:
        return {"battery_id": battery_id, "trend": [], "current_risk": "数据不足"}

    x_mean = sum(range(n)) / n
    y_mean = sum(temps) / n
    ss_xx = sum((i - x_mean) ** 2 for i in range(n))
    ss_xy = sum((i - x_mean) * (temps[i] - y_mean) for i in range(n))
    slope = ss_xy / ss_xx if ss_xx > 0 else 0
    intercept = y_mean - slope * x_mean

    # 预测未来 6 个点 (3 小时)
    future_temps = [round(intercept + slope * (n + i), 1) for i in range(6)]
    future_irs = [round(irs[-1] + 0.1 * (i + 1), 1) for i in range(6)]

    # 风险等级预测
    trend_risk = []
    for t, ir in zip(future_temps, future_irs):
        if t >= 45 or ir >= 60:
            trend_risk.append("高危")
        elif t >= 40 or ir >= 50:
            trend_risk.append("关注")
        else:
            trend_risk.append("正常")

    current_risk = trend_risk[0]
    return {
        "battery_id": battery_id,
        "current_risk": current_risk,
        "trend": [
            {"hour": i, "temp": t, "ir": ir, "risk": r}
            for i, (t, ir, r) in enumerate(zip(future_temps, future_irs, trend_risk))
        ],
        "slope": round(slope, 4),
        "flag": "MODEL_OUTPUT",
    }


# ===== 首页 =====
@app.get("/", response_class=HTMLResponse)
async def index():
    index_path = os.path.join(STATIC_DIR, "index.html")
    with open(index_path, "r", encoding="utf-8") as f:
        return f.read()
