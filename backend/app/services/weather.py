"""Live weather lookup via Open-Meteo (free, no API key required)."""
from __future__ import annotations

import logging
import re
from typing import Optional

import httpx

logger = logging.getLogger(__name__)

WEATHER_QUERY_RE = re.compile(
    r"\b(?:weather|forecast|temperature|temp|rain|raining|humidity|wind|sunny|cloudy)\b",
    re.IGNORECASE,
)

CITY_EXTRACT_RES = [
    re.compile(
        r"(?:weather|forecast|temperature|temp|humidity|rain(?:ing)?|wind)\s+"
        r"(?:in|at|for|of|around)\s+([a-zA-Z][a-zA-Z\s\-',.]{1,60})",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:in|at|for)\s+([a-zA-Z][a-zA-Z\s\-',.]{1,60})\s+"
        r"(?:weather|forecast|temperature|temp|today|right now|tomorrow)?\s*\??$",
        re.IGNORECASE,
    ),
]

TRAILING_NOISE_RE = re.compile(
    r"\s+(?:today|tomorrow|tonight|right now|now|currently|this week|please|weather|forecast|temperature|temp)\b.*$",
    re.IGNORECASE,
)

WMO_CODES = {
    0: "Clear sky",
    1: "Mainly clear",
    2: "Partly cloudy",
    3: "Overcast",
    45: "Foggy",
    48: "Depositing rime fog",
    51: "Light drizzle",
    53: "Moderate drizzle",
    55: "Dense drizzle",
    61: "Light rain",
    63: "Moderate rain",
    65: "Heavy rain",
    71: "Light snow",
    73: "Moderate snow",
    75: "Heavy snow",
    80: "Light rain showers",
    81: "Moderate rain showers",
    82: "Heavy rain showers",
    95: "Thunderstorm",
    96: "Thunderstorm with hail",
    99: "Severe thunderstorm with hail",
}


def extract_weather_city(message: str) -> Optional[str]:
    """Return the city/place requested in a weather query, or None."""
    text = (message or "").strip()
    if not text or not WEATHER_QUERY_RE.search(text):
        return None
    for rx in CITY_EXTRACT_RES:
        m = rx.search(text)
        if m:
            candidate = m.group(1).strip(" ?.!,")
            candidate = TRAILING_NOISE_RE.sub("", candidate).strip(" ?.!,")
            if len(candidate) >= 2:
                return candidate
    return None


def _normalize(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", (s or "").lower())


def _candidate_queries(city: str) -> list[str]:
    """Build original + trimmed fallback queries to recover from minor typos."""
    c = city.strip()
    items = [c]
    # Trim trailing 1-2 characters or drop double letters for fuzzy Open-Meteo geocoding
    deduped = re.sub(r"(.)\1+", r"\1", c)
    if deduped.lower() != c.lower():
        items.append(deduped)
    if len(c) >= 5:
        items.append(c[:-1])
    if len(c) >= 6:
        items.append(c[:-2])
    if len(c) >= 5:
        items.append(c[:5])
    # Deduplicate preserving order
    seen = set()
    out = []
    for item in items:
        k = item.lower()
        if k not in seen and len(item) >= 3:
            seen.add(k)
            out.append(item)
    return out


def format_weather_reply(raw_query: str, place: dict, forecast: dict) -> str:
    """Format a plain-English weather reply, confirming fuzzy place matches."""
    name = place.get("name") or raw_query
    admin = place.get("admin1") or ""
    country = place.get("country") or ""
    full_place = ", ".join(p for p in [name, admin, country] if p)

    matched_note = ""
    if _normalize(raw_query) != _normalize(name):
        matched_note = f'*(I matched "{raw_query}" to **{full_place}** — tell me if you meant somewhere else.)*\n\n'

    current = forecast.get("current") or {}
    daily = forecast.get("daily") or {}
    temp = current.get("temperature_2m")
    feels = current.get("apparent_temperature")
    humidity = current.get("relative_humidity_2m")
    wind = current.get("wind_speed_10m")
    code = current.get("weather_code")
    condition = WMO_CODES.get(code, "Current conditions reported")

    highs = daily.get("temperature_2m_max") or []
    lows = daily.get("temperature_2m_min") or []
    hi_str = f"{highs[0]:.1f}°C" if highs else None
    lo_str = f"{lows[0]:.1f}°C" if lows else None

    lines = [
        f"{matched_note}**Live weather in {full_place}**",
        "",
        f"- **Now:** {temp:.1f}°C ({condition})" if temp is not None else f"- **Now:** {condition}",
    ]
    if feels is not None:
        lines.append(f"- **Feels like:** {feels:.1f}°C")
    if hi_str and lo_str:
        lines.append(f"- **Today's range:** {lo_str} to {hi_str}")
    if humidity is not None:
        lines.append(f"- **Humidity:** {humidity}%")
    if wind is not None:
        lines.append(f"- **Wind:** {wind:.1f} km/h")
    lines.extend(["", "**Source:** [Open-Meteo](https://open-meteo.com/) (live forecast)"])
    return "\n".join(lines)


async def fetch_weather_for_query(message: str, client: Optional[httpx.AsyncClient] = None) -> Optional[str]:
    """Fetch live Open-Meteo weather if ``message`` asks about weather in a place."""
    city = extract_weather_city(message)
    if not city:
        return None

    owns_client = client is None
    http = client or httpx.AsyncClient(timeout=10.0)
    try:
        place = None
        for q in _candidate_queries(city):
            resp = await http.get(
                "https://geocoding-api.open-meteo.com/v1/search",
                params={"name": q, "count": 5, "language": "en", "format": "json"},
            )
            if resp.status_code != 200:
                continue
            results = (resp.json() or {}).get("results") or []
            if results:
                place = max(results, key=lambda r: r.get("population") or 0)
                break

        if not place:
            return (
                f"I could not find a place matching **{city}** on Open-Meteo. "
                "Please check the spelling or add the country name (for example, `weather in Tirupati, India`)."
            )

        lat = place["latitude"]
        lon = place["longitude"]
        f_resp = await http.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": lat,
                "longitude": lon,
                "current": "temperature_2m,relative_humidity_2m,apparent_temperature,weather_code,wind_speed_10m",
                "daily": "temperature_2m_max,temperature_2m_min",
                "timezone": "auto",
                "forecast_days": 1,
            },
        )
        if f_resp.status_code != 200:
            return None
        return format_weather_reply(city, place, f_resp.json() or {})
    except Exception as exc:
        logger.warning("Open-Meteo weather lookup failed: %s", type(exc).__name__)
        return None
    finally:
        if owns_client:
            await http.aclose()
