"""LLM recommendation engine (Ollama, review §5).

For Bulgarian the preferred model is BgGPT (INSAIT, Sofia) — a
Bulgarian-first open-source model; for English any general model works.
The LLM acts as a recommender over the analytically derived student
profile (review §2.2), receives no personal data (§3.3), output language
is validated, and templates remain the final fallback.
"""
import logging
import re

import requests

import config
from app.recommender.templates import template_recommendation

log = logging.getLogger(__name__)

_SYSTEM = {
    "bg": (
        "Ти си асистент за учебно поведение в университетски Moodle курс. "
        "Получаваш поведенчески профил на студент (без лични данни): архетип "
        "на ангажираност и седмични статистики от логовете. Напиши кратка "
        "(4-6 изречения), конкретна и окуражаваща препоръка КАК студентът да "
        "подобри работата си в курса. Всяко твърдение трябва да се опира на "
        "наблюдаваното поведение. Не прогнозирай оценки. Не давай съдържателна "
        "помощ по материала. Пиши на правилен български език, на кирилица."
    ),
    "en": (
        "You are a study-behaviour assistant for a university Moodle course. "
        "You receive a student's behavioural profile (no personal data): an "
        "engagement archetype and weekly log statistics. Write a short (4-6 "
        "sentences), specific, encouraging recommendation on HOW to improve "
        "their study behaviour. Ground every claim in the observed behaviour. "
        "Do not predict grades. Do not give subject-matter help."
    ),
}

_ARCHETYPE_BG = {
    "consistent": "последователен (редовна седмична работа)",
    "declining": "западащ (активността намалява през семестъра)",
    "crammer": "кампаниен (дълги паузи и интензивни сесии преди срокове)",
    "disengaged": "неангажиран (минимална активност)",
}


def _build_prompt(classification: dict, lang: str) -> str:
    ev = classification.get("evidence", {})
    if lang == "bg":
        arch = classification["archetype"]
        lines = [
            f"Архетип на ангажираност: {_ARCHETYPE_BG.get(arch, arch)} "
            f"(увереност {classification['confidence']})",
            f"Седмици от курса в прозореца: {ev.get('window_weeks')}",
            f"Събития по седмици: {ev.get('events_per_week')}",
            f"Активни дни по седмици: {ev.get('active_days_per_week')}",
            f"Общо събития в прозореца: {ev.get('total_events')}",
        ]
        if "trend_slope_per_week" in ev:
            lines.append(f"Тренд на активността: {ev['trend_slope_per_week']} събития/седмица")
        if "max_day_share" in ev:
            lines.append(
                f"Дял на най-натоварения ден от седмичната активност: {ev['max_day_share']}"
            )
        lines.append("Напиши препоръката.")
    else:
        lines = [
            f"Engagement archetype: {classification['archetype']} "
            f"(confidence {classification['confidence']})",
            f"Course weeks in window: {ev.get('window_weeks')}",
            f"Events per week: {ev.get('events_per_week')}",
            f"Active days per week: {ev.get('active_days_per_week')}",
            f"Total events in window: {ev.get('total_events')}",
        ]
        if "trend_slope_per_week" in ev:
            lines.append(f"Activity trend slope: {ev['trend_slope_per_week']} events/week")
        if "max_day_share" in ev:
            lines.append(f"Share of weekly activity on busiest day: {ev['max_day_share']}")
        lines.append("Write the recommendation.")
    return "\n".join(lines)


_CJK_RE = re.compile(r"[一-鿿぀-ヿ가-힯]")
_CYRILLIC_RE = re.compile(r"[Ѐ-ӿ]")


def _valid_language(text: str, lang: str) -> bool:
    if _CJK_RE.search(text):
        return False
    if lang == "bg" and not _CYRILLIC_RE.search(text):
        return False
    return True


def _model_for(lang: str) -> str:
    if lang == "bg" and getattr(config, "OLLAMA_MODEL_BG", ""):
        return config.OLLAMA_MODEL_BG
    return config.OLLAMA_MODEL


def _pulled_models() -> list[str]:
    try:
        r = requests.get(f"{config.OLLAMA_URL}/api/tags", timeout=3)
        if r.ok:
            return [m.get("name", "") for m in r.json().get("models", [])]
    except requests.RequestException:
        pass
    return []


def ollama_available() -> bool:
    try:
        r = requests.get(f"{config.OLLAMA_URL}/api/tags", timeout=3)
        return r.ok
    except requests.RequestException:
        return False


def recommend(classification: dict, lang: str | None = None) -> dict:
    lang = lang or config.RECOMMENDATION_LANGUAGE
    pulled = _pulled_models()
    if pulled:
        # prefer the language-specific model, fall back to the general one
        candidates = [m for m in (_model_for(lang), config.OLLAMA_MODEL) if m]
        model = next(
            (m for m in candidates if any(p == m or p.startswith(m) for p in pulled)),
            candidates[-1],
        )
        if model != candidates[0]:
            log.info("Preferred model %s not pulled; using %s.", candidates[0], model)
        messages = [
            {"role": "system", "content": _SYSTEM.get(lang, _SYSTEM["en"])},
            {"role": "user", "content": _build_prompt(classification, lang)},
        ]
        for attempt in range(3):
            try:
                r = requests.post(
                    f"{config.OLLAMA_URL}/api/chat",
                    json={
                        "model": model,
                        "messages": messages,
                        "stream": False,
                        "options": {"temperature": 0.4 if attempt == 0 else 0.0},
                    },
                    timeout=config.OLLAMA_TIMEOUT,
                )
                r.raise_for_status()
                text = r.json()["message"]["content"].strip()
                if _valid_language(text, lang):
                    return {"text": text, "source": "llm", "model": model}
                log.warning("LLM answered in wrong language (attempt %d); retrying.",
                            attempt + 1)
                messages.append({"role": "assistant", "content": text})
                messages.append({
                    "role": "user",
                    "content": (
                        "Отговорът не е на български. Напиши препоръката отново, "
                        "само на български език, на кирилица."
                        if lang == "bg"
                        else "That was the wrong language. Rewrite the "
                             "recommendation in English only."
                    ),
                })
            except Exception as e:
                log.warning("Ollama call failed (%s); falling back to template.", e)
                break

    return {
        "text": template_recommendation(classification["archetype"], lang),
        "source": "template",
        "model": None,
    }
