"""
B05: 工具智能体 - 工具定义与调用闭环
4 个标准工具 + 统一返回外壳
"""
from datetime import datetime, timezone, timedelta
from data.init_db import get_db
from capabilities.weather import get_weather_forecast
from capabilities.rag import search_knowledge

CST = timezone(timedelta(hours=8))


def _envelope(status, source, data, error=None, time=None, **extra):
    """统一返回外壳"""
    return {
        "status": status,  # ok / unavailable / error
        "source": source,
        "time": time or datetime.now(CST).isoformat(),
        "data": data,
        "error": error,
        **extra,
    }


# ===== 工具定义 =====
TOOL_DEFINITIONS = [
    {
        "name": "get_battery_state",
        "description": "获取指定电池的当前状态 (温度、电压、电流、内阻、SOC)",
        "parameters": {
            "type": "object",
            "properties": {
                "battery_id": {"type": "string", "description": "电池编号, 如 BAT-017"}
            },
            "required": ["battery_id"]
        }
    },
    {
        "name": "get_battery_history",
        "description": "查询指定电池最近 N 小时的采样数据、统计与异常片段",
        "parameters": {
            "type": "object",
            "properties": {
                "battery_id": {"type": "string"},
                "hours": {"type": "integer", "minimum": 1, "maximum": 168}
            },
            "required": ["battery_id", "hours"]
        }
    },
    {
        "name": "get_weather_forecast",
        "description": "获取指定城市未来天气预报 (最高温、最低温、降水概率、高温预警)",
        "parameters": {
            "type": "object",
            "properties": {
                "location": {"type": "string", "description": "城市名, 如 南京"}
            },
            "required": ["location"]
        }
    },
    {
        "name": "search_battery_knowledge",
        "description": "检索电池安全国标与充电规范知识库, 返回 Top-K 片段与引用",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "检索问题"},
                "top_k": {"type": "integer", "minimum": 1, "maximum": 10}
            },
            "required": ["query"]
        }
    }
]


# ===== 工具执行函数 =====
async def execute_tool(name, arguments):
    """执行工具调用, 返回统一外壳"""
    if name == "get_battery_state":
        return await _tool_battery_state(arguments)
    elif name == "get_battery_history":
        return await _tool_battery_history(arguments)
    elif name == "get_weather_forecast":
        return await _tool_weather(arguments)
    elif name == "search_battery_knowledge":
        return await _tool_knowledge(arguments)
    else:
        return _envelope("error", "unknown", None, f"未知工具: {name}")


async def _tool_battery_state(args):
    bid = args.get("battery_id", "BAT-017")
    conn = get_db()
    row = conn.execute(
        "SELECT * FROM battery_samples WHERE battery_id=? ORDER BY ts DESC LIMIT 1",
        (bid,)
    ).fetchone()
    conn.close()
    if not row:
        return _envelope("unavailable", "battery_samples", None, f"未找到电池 {bid}")
    return _envelope("ok", "battery_samples", dict(row))


async def _tool_battery_history(args):
    bid = args.get("battery_id", "BAT-017")
    hours = args.get("hours", 24)
    conn = get_db()
    rows = conn.execute(
        """SELECT * FROM battery_samples WHERE battery_id=? AND ts >= datetime('now', ?)
           ORDER BY ts ASC""",
        (bid, f"-{hours} hours")
    ).fetchall()
    conn.close()
    if not rows:
        return _envelope("unavailable", "battery_samples", None, f"无历史数据: {bid}")
    samples = [dict(r) for r in rows]
    temps = [s["temp_c"] for s in samples]
    voltage_std = _std([s["voltage_v"] for s in samples]) if samples else 0
    ir_list = [s["internal_resistance_mohm"] for s in samples]
    ir_base = ir_list[0] if ir_list else 0
    ir_delta_pct = ((ir_list[-1] - ir_base) / ir_base * 100) if ir_base > 0 else 0
    return _envelope("ok", "battery_samples", {
        "count": len(samples),
        "samples": samples[-10:],  # 最近10条
        "temp_max": max(temps) if temps else 0,
        "temp_min": min(temps) if temps else 0,
        "temp_mean": round(sum(temps) / len(temps), 2) if temps else 0,
        "voltage_std": round(voltage_std, 4),
        "ir_delta_pct": round(ir_delta_pct, 1),
        "window": f"最近 {hours} 小时",
    })


async def _tool_weather(args):
    location = args.get("location", "南京")
    result = await get_weather_forecast(location)
    return _envelope(
        result["status"], "open-meteo", result.get("data"),
        result.get("error"), result.get("retrieved_at"),
        provider="open-meteo"
    )


async def _tool_knowledge(args):
    query = args.get("query", "")
    top_k = args.get("top_k", 5)
    result = search_knowledge(query, top_k)
    return _envelope(
        result["status"], "knowledge_base", result.get("results"),
        None, result.get("retrieved_at"),
        query=query, top_k=result.get("top_k", 0)
    )


def _std(values):
    if not values:
        return 0
    mean = sum(values) / len(values)
    return math.sqrt(sum((v - mean) ** 2 for v in values) / len(values)) if values else 0


import math  # noqa: E402
