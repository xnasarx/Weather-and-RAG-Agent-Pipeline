from __future__ import annotations
import os
import json
import time
import requests
from pydantic import BaseModel, Field
from typing import Any, Dict, Optional

from langchain_core.tools import tool
from langchain.callbacks.base import BaseCallbackHandler
from langsmith import traceable
from dotenv import load_dotenv
load_dotenv(override=True)


class LocalJsonLogger(BaseCallbackHandler):
    """
    Minimal callback to mirror important events into /docs/logs as JSONL files.
    This supplements LangSmith so you can attach example logs/screenshots.
    """
    def __init__(self, name: str = "weather"):
        self.name = name
        os.makedirs("docs/logs", exist_ok=True)
        self.path = os.path.join("docs", "logs", f"{self.name}_runs.jsonl")

    def _write(self, payload: Dict[str, Any]):
        payload["ts"] = time.time()
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")

    def on_tool_start(self, serialized, input_str, **kwargs):
        self._write({"event": "tool_start", "tool": self.name, "input": input_str})

    def on_tool_end(self, output, **kwargs):
        self._write({"event": "tool_end", "tool": self.name, "output": output})

    def on_tool_error(self, error, **kwargs):
        self._write({"event": "tool_error", "tool": self.name, "error": str(error)})


class WeatherInput(BaseModel):
    city: str = Field(..., description="City name, e.g. 'Toronto'")


class WeatherClient:
    """
    Simple OpenWeatherMap wrapper. Focused on clarity.
    """
    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or os.getenv("OWM_API_KEY")
        if not self.api_key:
            raise ValueError("Missing OWM_API_KEY in environment.")
        self.session = requests.Session()
        self.base_url = "https://api.openweathermap.org/data/2.5/weather"

    @traceable(name="get_weather_realtime")
    def get_weather(self, city: str) -> Dict[str, Any]:
        params = {"q": city, "appid": self.api_key, "units": "metric"}
        resp = self.session.get(self.base_url, params=params, timeout=20)
        resp.raise_for_status()
        data = resp.json()
        # make it compact
        return {
            "city": data.get("name"),
            "temp_c": data["main"]["temp"],
            "feels_like_c": data["main"]["feels_like"],
            "humidity": data["main"]["humidity"],
            "weather": data["weather"][0]["description"],
            "wind_m_s": data["wind"]["speed"],
        }


# LangChain Tool wrapper (usable inside LangGraph)
@tool("get_weather", args_schema=WeatherInput, return_direct=False)
def get_weather_tool(city: str) -> str:
    """
    Retrieve real-time weather for a city using OpenWeatherMap.
    Returns a brief human-readable summary.
    """
    callbacks = [LocalJsonLogger("weather")]
    try:
        client = WeatherClient()
        for cb in callbacks:
            cb.on_tool_start(serialized={"name": "get_weather"}, input_str=city)
        data = client.get_weather(city)
        summary = (f"Weather in {data['city']}: {data['temp_c']}°C "
                   f"(feels {data['feels_like_c']}°C), {data['weather']}, "
                   f"humidity {data['humidity']}%, wind {data['wind_m_s']} m/s.")
        for cb in callbacks:
            cb.on_tool_end(summary)
        return summary
    except Exception as e:
        for cb in callbacks:
            cb.on_tool_error(e)
        raise
