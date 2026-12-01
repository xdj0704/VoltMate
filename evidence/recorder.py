"""
B07: 证据记录器 + 判定引擎 + LLM 解释
证据记录 → 结构化判断 → LLM 解释 (一致性校验)
"""
import os
import json
import uuid
import httpx
from datetime import datetime, timezone, timedelta
from data.init_db import get_db
from capabilities.tools import execute_tool
from capabilities.model import predict_next_window_risk

CST = timezone(timedelta(hours=8))
APP_VERSION = "volmate-0.8.0"

# LLM 配置
LLM_API_KEY = os.environ.get("LLM_API_KEY", "")
LLM_BASE_URL = os.environ.get("LLM_BASE_URL", "https://api.openai.com/v1")
LLM_MODEL = os.environ.get("LLM_MODEL", "gpt-4o-mini")


# ===== 证据记录器 =====
class EvidenceRecorder:
    def __init__(self, run_id):
        self.run_id = run_id
        self.evidence = []
        self.tool_calls = []
        self._seq = 0

    async def record_tool_call(self, name, arguments, result):
        self._seq += 1
        self.tool_calls.append({
            "seq": self._seq,
            "tool": name,
            "arguments": arguments,
            "result_status": result["status"],
            "result_data": json.dumps(result.get("data"), ensure_ascii=False)[:500] if result.get("data") else None,
            "error": result.get("error"),
            "called_at": result.get("time", datetime.now(CST).isoformat()),
        })

        # 根据工具结果生成证据
        if result["status"] == "ok" and result.get("data"):
            ev = self._make_evidence(name, result["data"])
            if ev:
                self.evidence.append(ev)
        elif result["status"] in ("unavailable", "error"):
            self.evidence.append({
                "evidence_id": f"EV-{len(self.evidence)+1:03d}",
                "type": name,
                "source": result.get("source", "unknown"),
                "observed_at": result.get("time", datetime.now(CST).isoformat()),
                "direction": "neutral",
                "weight": 0,
                "reliability": 0,
                "status": result["status"],
                "payload": json.dumps(result.get("error", "证据不可用"), ensure_ascii=False),
                "citation": None,
            })

    def _make_evidence(self, tool_name, data):
        ev = {
            "evidence_id": f"EV-{len(self.evidence)+1:03d}",
            "type": tool_name,
            "source": "system",
            "observed_at": datetime.now(CST).isoformat(),
            "direction": "neutral",
            "weight": 0,
            "reliability": 0.8,
            "status": "ok",
            "payload": json.dumps(data, ensure_ascii=False),
            "citation": None,
        }

        # 方向判定
        if tool_name == "get_battery_state":
            temp = data.get("temp_c", 0)
            ir = data.get("internal_resistance_mohm", 0)
            if temp >= 45 or ir >= 60:
                ev["direction"] = "risk_up"
                ev["weight"] = 2
            elif temp >= 40 or ir >= 50:
                ev["direction"] = "risk_up"
                ev["weight"] = 1
            else:
                ev["direction"] = "neutral"

        elif tool_name == "get_battery_history":
            ir_delta = data.get("ir_delta_pct", 0)
            temp_max = data.get("temp_max", 0)
            v_std = data.get("voltage_std", 0)
            if ir_delta >= 30 or temp_max >= 45 or v_std >= 0.20:
                ev["direction"] = "risk_up"
                ev["weight"] = 2
            elif ir_delta >= 15 or temp_max >= 40:
                ev["direction"] = "risk_up"
                ev["weight"] = 1
            else:
                ev["direction"] = "neutral"

        elif tool_name == "get_weather_forecast":
            temp_max = data.get("temp_max", 0)
            warning = data.get("warning")
            if warning == "高温预警" or temp_max >= 37:
                ev["direction"] = "risk_up"
                ev["weight"] = 1
            else:
                ev["direction"] = "neutral"

        elif tool_name == "search_battery_knowledge":
            results = data if isinstance(data, list) else []
            has_stop_charge = any("停止" in str(r) or "45" in str(r) or "高温" in str(r) for r in results)
            if has_stop_charge:
                ev["direction"] = "risk_up"
                ev["weight"] = 2
                ev["citation"] = results[0].get("citation", "") if results else None
            else:
                ev["direction"] = "neutral"

        elif tool_name == "get_charge_pile_data":
            has_spike = data.get("has_current_spike", False)
            anomaly_count = data.get("anomaly_count", 0)
            current_max = data.get("current_max", 0)
            if has_spike or anomaly_count > 0 or current_max > 4.0:
                ev["direction"] = "risk_up"
                ev["weight"] = 2
            else:
                ev["direction"] = "neutral"

        elif tool_name == "get_user_reports":
            has_overheat = data.get("has_overheat_report", False)
            report_count = data.get("count", 0)
            if has_overheat or report_count > 0:
                ev["direction"] = "risk_up"
                ev["weight"] = 2
            else:
                ev["direction"] = "neutral"

        return ev

    def save(self, battery_id, analysis_time):
        conn = get_db()
        # 保存证据
        for ev in self.evidence:
            conn.execute(
                """INSERT OR REPLACE INTO evidence_records
                (evidence_id, run_id, type, source, observed_at, direction, weight, reliability, status, payload_json, citation)
                VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
                (ev["evidence_id"], self.run_id, ev["type"], ev["source"],
                 ev["observed_at"], ev["direction"], ev["weight"], ev["reliability"],
                 ev["status"], ev["payload"], ev.get("citation"))
            )
        # 保存工具调用
        for tc in self.tool_calls:
            conn.execute(
                """INSERT INTO tool_calls (run_id, seq, tool_name, arguments, result_status, result_data, error, called_at)
                VALUES (?,?,?,?,?,?,?,?)""",
                (self.run_id, tc["seq"], tc["tool"], json.dumps(tc["arguments"], ensure_ascii=False),
                 tc["result_status"], tc["result_data"], tc["error"], tc["called_at"])
            )
        conn.commit()
        conn.close()


# ===== 判定引擎 (确定性) =====
def judge(evidence_list, model_prediction=None):
    """
    确定性规则判定
    返回: risk_level, score, confidence, reasons, conflicts, missing, actions
    """
    score = 0
    reasons = []
    conflicts = []
    missing = []
    hard_redline = False

    for ev in evidence_list:
        if ev["status"] != "ok":
            missing.append(ev["type"])
            continue
        if ev["direction"] == "risk_up":
            score += ev.get("weight", 0)
            reasons.append({
                "evidence_id": ev["evidence_id"],
                "text": _evidence_text(ev),
            })

    # 模型预测加分
    if model_prediction and model_prediction.get("status") == "ok":
        if model_prediction["prediction"] == "WATCH":
            score += 1
            reasons.append({
                "evidence_id": "MODEL",
                "text": f"模型预测 WATCH (概率 {model_prediction['probability_watch']})",
            })

    # 硬红线检查
    for ev in evidence_list:
        if ev["status"] == "ok" and ev["type"] == "get_battery_state":
            try:
                data = json.loads(ev["payload"]) if ev["payload"] else {}
            except (json.JSONDecodeError, TypeError):
                data = {}
            temp = data.get("temp_c", 0)
            if temp >= 55:
                hard_redline = True
                reasons.append({"evidence_id": ev["evidence_id"], "text": f"硬红线: 温度 {temp}℃ ≥ 55℃"})

    # 冲突检测: BMS 正常但其他证据指向风险
    bms_ok = any(e["type"] == "get_battery_state" and e["status"] == "ok" and e["direction"] == "neutral" for e in evidence_list)
    other_risk = [e for e in evidence_list if e["status"] == "ok" and e["direction"] == "risk_up" and e["type"] != "get_battery_state"]
    if bms_ok and len(other_risk) >= 2:
        conflicts.append({
            "between": ["get_battery_state", other_risk[0]["type"]],
            "note": "BMS 判正常, 但另有 ≥2 条独立证据指向风险"
        })
        if score < 3:
            score = 3  # 至少关注

    # 分级
    if hard_redline:
        risk_level = "ALERT"
        confidence = "high"
    elif missing and not any(e["status"] == "ok" and e["type"] == "get_battery_state" for e in evidence_list):
        risk_level = "UNKNOWN"
        confidence = "low"
    elif score >= 5:
        risk_level = "ALERT"
        confidence = "high"
    elif score >= 3:
        risk_level = "WATCH"
        confidence = "medium"
    else:
        risk_level = "NORMAL"
        confidence = "high"

    # 行动建议
    actions = _generate_actions(risk_level, conflicts, missing, hard_redline)

    return {
        "risk_level": risk_level,
        "score": score,
        "confidence": confidence,
        "reasons": reasons,
        "conflicts": conflicts,
        "missing": missing,
        "actions": actions,
        "hard_redline": hard_redline,
    }


def _evidence_text(ev):
    try:
        data = json.loads(ev["payload"]) if ev["payload"] else {}
    except (json.JSONDecodeError, TypeError):
        data = {}
    t = ev["type"]
    if t == "get_battery_state":
        return f"当前温度 {data.get('temp_c','?')}℃, 内阻 {data.get('internal_resistance_mohm','?')} mΩ"
    elif t == "get_battery_history":
        return f"内阻变化 {data.get('ir_delta_pct','?')}%, 最高温 {data.get('temp_max','?')}℃, 电压标准差 {data.get('voltage_std','?')} V"
    elif t == "get_weather_forecast":
        return f"未来最高温 {data.get('temp_max','?')}℃{', 高温预警' if data.get('warning') else ''}"
    elif t == "search_battery_knowledge":
        return f"知识库命中 {len(data) if isinstance(data, list) else 0} 条相关资料"
    elif t == "get_charge_pile_data":
        return f"充电桩电流峰值 {data.get('current_max','?')}A, 异常 {data.get('anomaly_count',0)} 次{', 电流尖峰!' if data.get('has_current_spike') else ''}"
    elif t == "get_user_reports":
        return f"用户报修 {data.get('count',0)} 条{', 含发烫/异味!' if data.get('has_overheat_report') else ''}"
    elif t == "predict_next_window_risk":
        return f"模型预测: {data.get('prediction','?')}"
    return f"{t}: {json.dumps(data, ensure_ascii=False)[:80]}"


def _generate_actions(level, conflicts, missing, hard_redline):
    actions = []
    if hard_redline:
        actions.append("立即停止充电并现场查看")
        actions.append("如出现冒烟或异味, 立即撤离并拨打 119")
    elif level == "ALERT":
        actions.append("建议立即停止充电")
        actions.append("现场检查电池外观与充电口")
    elif level == "WATCH":
        if conflicts:
            actions.append("建议人工复核充电枪与电池外观")
            actions.append("避免夜间无人值守继续充电")
        else:
            actions.append("缩短充电时长并复检")
            actions.append("关注后续温度变化")
    elif level == "UNKNOWN":
        actions.append("BMS 数据不可用, 建议现场检查")
        actions.append("暂停充电直至数据恢复")
    else:
        actions.append("正常充电, 注意通风")
    return actions


# ===== LLM 解释 (带一致性校验) =====
async def explain_with_llm(judgment, evidence_list):
    """
    LLM 只负责解释, 不参与判定
    生成后做一致性校验, 不一致则回退模板
    """
    # 构建上下文
    evidence_summary = "\n".join(
        f"- [{e['evidence_id']}] {e['type']}: {_evidence_text(e)} (方向: {e['direction']}, 权重: {e['weight']})"
        for e in evidence_list if e["status"] == "ok"
    )
    missing_summary = ", ".join(judgment.get("missing", [])) or "无"

    prompt = f"""你是 VoltMate 电池安全官的解释模块。
系统已完成结构化判断, 你只需要用自然语言解释判断依据与限制。

判断结果:
- 风险等级: {judgment['risk_level']}
- 评分: {judgment['score']}
- 置信度: {judgment['confidence']}
- 冲突: {json.dumps(judgment.get('conflicts', []), ensure_ascii=False)}
- 缺失证据: {missing_summary}

证据列表:
{evidence_summary}

行动建议:
{json.dumps(judgment['actions'], ensure_ascii=False)}

要求:
1. 只解释, 不要修改风险等级
2. 每条事实必须引用 evidence_id
3. 不得补造未提供的数值
4. 如果证据不足, 明确说明
5. 用中文回答, 200 字以内"""

    explanation = await _call_llm(prompt)

    # 一致性校验
    if not _consistency_check(explanation, judgment):
        explanation = _template_explanation(judgment, evidence_list)

    return explanation


async def _call_llm(prompt):
    """调用 LLM API"""
    if not LLM_API_KEY or LLM_API_KEY == "your-api-key-here":
        return None  # 无 Key 时回退模板

    try:
        async with httpx.AsyncClient(timeout=20) as client:
            resp = await client.post(
                f"{LLM_BASE_URL}/chat/completions",
                headers={"Authorization": f"Bearer {LLM_API_KEY}"},
                json={
                    "model": LLM_MODEL,
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": 400,
                    "temperature": 0.3,
                }
            )
            resp.raise_for_status()
            return resp.json()["choices"][0]["message"]["content"]
    except Exception:
        return None


def _consistency_check(explanation, judgment):
    """检查 LLM 解释是否与判定一致"""
    if not explanation:
        return False
    level = judgment["risk_level"]
    # 检查解释中是否包含与判定矛盾的关键词
    if level == "UNKNOWN" and "正常" in explanation and "无法判定" not in explanation:
        return False
    if level == "ALERT" and "正常充电" in explanation and "停止" not in explanation:
        return False
    return True


def _template_explanation(judgment, evidence_list):
    """模板化解释 (LLM 不可用或校验失败时)"""
    level_map = {
        "NORMAL": "综合当前证据, 电池状态正常, 可以继续充电。",
        "WATCH": "检测到多项风险信号, 建议关注并缩短充电时长。",
        "ALERT": "检测到高风险信号, 建议立即停止充电并现场检查。",
        "UNKNOWN": "关键证据缺失, 无法做出可靠判断, 建议现场检查。",
    }
    base = level_map.get(judgment["risk_level"], "综合判断如下。")
    detail = " 主要依据: " + "; ".join(r["text"] for r in judgment["reasons"][:3]) if judgment["reasons"] else ""
    conflict_note = " 注意: 存在证据冲突, 建议人工复核。" if judgment.get("conflicts") else ""
    missing_note = f" 缺失证据: {', '.join(judgment['missing'])}。" if judgment.get("missing") else ""
    return base + detail + conflict_note + missing_note
