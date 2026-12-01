"""
B03: 天气 API 客户端
使用 Open-Meteo 免费 API (无需 API Key)
"""
import httpx
import os
from datetime import datetime, timezone, timedelta

WEATHER_API = os.environ.get("WEATHER_API_BASE", "https://api.open-meteo.com/v1/forecast")

# 城市坐标 (Open-Meteo 用经纬度)
CITY_COORDS = {
    "南京": (32.06, 118.80),
    "苏州": (31.30, 120.62),
    "上海": (31.23, 121.47),
    "北京": (39.90, 116.40),
    "广州": (23.13, 113.26),
    "深圳": (22.54, 114.06),
    "杭州": (30.27, 120.15),
    "成都": (30.67, 104.07),
    "武汉": (30.59, 114.31),
    "西安": (34.27, 108.95),
    "郑州": (34.75, 113.65),
    "重庆": (29.56, 106.55),
    "天津": (39.08, 117.20),
    "长沙": (28.23, 112.94),
    "合肥": (31.82, 117.27),
}

CST = timezone(timedelta(hours=8))


async def get_weather_forecast(location: str = "南京", hours: int = 24):
    """
    获取未来天气预报, 归一化为 weather_evidence 结构
    """
    if location not in CITY_COORDS:
        return {
            "status": "error",
            "source": "open-meteo",
            "time": datetime.now(CST).isoformat(),
            "data": None,
            "error": f"未知城市: {location}",
        }

    lat, lon = CITY_COORDS[location]
    params = {
        "latitude": lat,
        "longitude": lon,
        "daily": "temperature_2m_max,temperature_2m_min,precipitation_probability_max",
        "timezone": "Asia/Shanghai",
        "forecast_days": 2,
    }

    try:
        async with httpx.AsyncClient(timeout=10) as client:
            resp = await client.get(WEATHER_API, params=params)
            resp.raise_for_status()
            raw = resp.json()
    except httpx.TimeoutException:
        return {
            "status": "unavailable",
            "source": "open-meteo",
            "time": datetime.now(CST).isoformat(),
            "data": None,
            "error": "天气服务超时",
        }
    except Exception as e:
        return {
            "status": "error",
            "source": "open-meteo",
            "time": datetime.now(CST).isoformat(),
            "data": None,
            "error": str(e),
        }

    daily = raw.get("daily", {})
    temp_max_list = daily.get("temperature_2m_max", [])
    temp_min_list = daily.get("temperature_2m_min", [])
    precip_list = daily.get("precipitation_probability_max", [])

    # 取未来24小时内的最高温
    now = datetime.now(CST)
    future_max = max(temp_max_list) if temp_max_list else 0
    future_min = min(temp_min_list) if temp_min_list else 0
    precip_prob = max(precip_list) if precip_list else 0

    # 高温预警判断
    has_heat_warning = future_max >= 37

    return {
        "status": "ok",
        "source": "open-meteo",
        "retrieved_at": datetime.now(CST).isoformat(),
        "data": {
            "location": location,
            "analysis_time": now.isoformat(),
            "forecast_time": daily.get("time", [""])[0] if daily.get("time") else now.isoformat(),
            "temp_max": round(future_max, 1),
            "temp_min": round(future_min, 1),
            "precip_probability": round(precip_prob, 1),
            "warning": "高温预警" if has_heat_warning else None,
        },
        "error": None,
    }
