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
from capabilities.tools import execute_tool, TOOL_DEFINITIONS
from capabilities.model import train_and_evaluate, predict_next_window_risk
from evidence.recorder import EvidenceRecorder, judge, explain_with_llm, APP_VERSION

CST = timezone(timedelta(hours=8))
STATIC_DIR = os.path.join(os.path.dirname(__file__), "static")


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_database()
    yield


app = FastAPI(title="VoltMate 电池安全官", version=APP_VERSION, lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


# ===== Models =====
class AnalyzeRequest(BaseModel):
    battery_id: str = "BAT-017"
    location: str = "南京"
    question: str = "这块电池现在还能继续充电吗？"
    scenario: str = "S2_drift"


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

    # 调用工具 (LLM 决策调用顺序, 这里按固定顺序演示)
    # Tool 1: 当前状态
    r1 = await execute_tool("get_battery_state", {"battery_id": req.battery_id})
    await recorder.record_tool_call("get_battery_state", {"battery_id": req.battery_id}, r1)

    # Tool 2: 历史
    r2 = await execute_tool("get_battery_history", {"battery_id": req.battery_id, "hours": 24})
    await recorder.record_tool_call("get_battery_history", {"battery_id": req.battery_id, "hours": 24}, r2)

    # Tool 3: 天气
    r3 = await execute_tool("get_weather_forecast", {"location": req.location})
    await recorder.record_tool_call("get_weather_forecast", {"location": req.location}, r3)

    # Tool 4: 知识
    r4 = await execute_tool("search_battery_knowledge", {"query": req.question, "top_k": 5})
    await recorder.record_tool_call("search_battery_knowledge", {"query": req.question, "top_k": 5}, r4)

    # Tool 5: 模型预测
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
        "app_version": APP_VERSION,
        "model_version": r5.get("model_version", "unknown"),
        "data_flags": ["SIMULATED", "DERIVED_LABEL", "MODEL_OUTPUT"],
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


# ===== 首页 =====
@app.get("/", response_class=HTMLResponse)
async def index():
    index_path = os.path.join(STATIC_DIR, "index.html")
    with open(index_path, "r", encoding="utf-8") as f:
        return f.read()
