"""Tests for Open-Meteo weather lookup and single no-live-search notice."""
import asyncio
import os
import sys

import httpx

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

from app.llm import gemini as gemini_mod
from app.services.weather import extract_weather_city, fetch_weather_for_query, format_weather_reply


def test_extract_weather_city_handles_typos_and_ignores_non_weather():
    assert extract_weather_city("What is the weather in Tirupati?") == "Tirupati"
    assert extract_weather_city("weather in Hyderbad today") == "Hyderbad"
    assert extract_weather_city("Explain overfitting in two sentences") is None


def test_weather_reply_confirms_misspelled_city_match():
    reply = format_weather_reply(
        "Hyderbad",
        {"name": "Hyderabad", "admin1": "Telangana", "country": "India"},
        {
            "current": {
                "temperature_2m": 31.2,
                "apparent_temperature": 33.0,
                "relative_humidity_2m": 52,
                "wind_speed_10m": 11.4,
                "weather_code": 2,
            },
            "daily": {"temperature_2m_max": [34.0], "temperature_2m_min": [23.5]},
        },
    )
    assert 'matched "Hyderbad" to **Hyderabad, Telangana, India**' in reply
    assert "31.2°C" in reply
    assert "Open-Meteo" in reply


def test_fetch_weather_uses_fuzzy_retry_for_typo():
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        if "geocoding-api" in str(request.url):
            name = request.url.params.get("name", "")
            if name.lower() == "tirup":
                return httpx.Response(
                    200,
                    json={"results": [{"name": "Tirupati", "admin1": "Andhra Pradesh", "country": "India", "latitude": 13.6288, "longitude": 79.4192}]},
                )
            return httpx.Response(200, json={"results": []})
        return httpx.Response(
            200,
            json={
                "current": {"temperature_2m": 29.0, "apparent_temperature": 30.1, "relative_humidity_2m": 60, "wind_speed_10m": 8.0, "weather_code": 1},
                "daily": {"temperature_2m_max": [32.0], "temperature_2m_min": [22.0]},
            },
        )

    async def run():
        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(transport=transport) as client:
            return await fetch_weather_for_query("weather in Tirupathi", client=client)

    out = asyncio.run(run())
    assert out is not None
    assert "Tirupati, Andhra Pradesh, India" in out
    assert 'matched "Tirupathi"' in out
    assert "29.0°C" in out


def test_gemini_instruction_does_not_repeat_live_search_disclaimer():
    assert "do not repeat any disclaimer" in gemini_mod.GENERAL_SYSTEM_INSTRUCTION.lower()
    assert gemini_mod._needs_web_search("Who is the current prime minister of India?") is True
    assert gemini_mod.SEARCH_UNAVAILABLE_NOTE.lower().count("live") == 1
