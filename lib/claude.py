import json
import os
from pathlib import Path
from openai import OpenAI

MODEL = os.getenv("MODEL", "minimax/minimax-m2.5:free")

_iptc_dir = Path(__file__).parent / "iptc"
_topics = json.loads((_iptc_dir / "topics.json").read_text())
_genres = json.loads((_iptc_dir / "genres.json").read_text())

_valid_topic_codes = {t["code"] for t in _topics}
_valid_genre_codes = {g["code"] for g in _genres}

# Pre-serialized once at startup — not re-computed per request
_topics_json = json.dumps(_topics)
_genres_json = json.dumps(_genres)

_client = OpenAI(
    api_key=os.getenv("OPENROUTER_API_KEY"),
    base_url="https://openrouter.ai/api/v1",
)


def _build_system_prompt() -> str:
    return f"""You are a professional news metadata specialist trained in IPTC standards.

Your task is to analyze article text and suggest IPTC-compliant metadata. You must respond ONLY with valid JSON matching the exact schema below — no prose, no markdown fences, no explanation.

All label values in the response must be in German.

RESPONSE SCHEMA:
{{
  "title": string,
  "subjects": [{{"code": string, "label": string, "level": number}}],
  "keywords": [string],
  "genre": {{"code": string, "label": string}} or null,
  "persons": [string],
  "countries": [string],
  "locations": [string],
  "organizations": [string]
}}

VALID IPTC MEDIA TOPICS (use ONLY codes from this list):
{_topics_json}

VALID GENRE CODES (use ONLY codes from this list):
{_genres_json}

Rules:
- title: 3–10 word descriptive title summarizing the article
- subjects: pick 2–5 most relevant topics; prefer level-2 or level-3 codes over level-1
- keywords: 5–10 specific, lowercase keywords; avoid repeating names already in persons/countries/locations/organizations; do NOT include country names
- genre: pick exactly one genre from the list, or null if unclear
- persons: full names of people mentioned
- countries: country names (e.g. Germany, France) AND German federal states (Bundesländer, e.g. Bayern, NRW) — no cities
- locations: specific places where the action/events happen (e.g. cities, buildings, streets, venues) — NOT countries
- organizations: companies, institutions, government bodies mentioned
- Do NOT invent codes not in the reference lists above
- Return empty arrays for fields with no relevant values"""


def analyze_article(text: str) -> dict:
    response = _client.chat.completions.create(
        model=MODEL,
        max_tokens=1024,
        temperature=0,
        messages=[
            {"role": "system", "content": _build_system_prompt()},
            {"role": "user", "content": f"Analyze the following article and return metadata JSON:\n\n{text}"},
        ],
    )

    raw = response.choices[0].message.content or ""

    try:
        data = json.loads(raw)
    except json.JSONDecodeError as e:
        raise ValueError(f"Claude returned non-JSON: {raw[:200]}") from e

    # Validate codes
    data["subjects"] = [
        s for s in data.get("subjects", [])
        if isinstance(s, dict) and s.get("code") in _valid_topic_codes
    ]
    genre = data.get("genre")
    if genre and isinstance(genre, dict) and genre.get("code") not in _valid_genre_codes:
        data["genre"] = None

    return data
