import json
import logging

import requests

from config import GEMINI_API_KEY, GEMINI_MODEL, HEALTH_AI_ENABLED, HEALTH_AI_QUESTION_COUNT
from models import HealthCheck, Ticket

logger = logging.getLogger(__name__)

HEALTH_CHECK_FALLBACK = {
    "Network": [
        "What IP address, gateway ping result, DNS test, and WiFi/Ethernet status were confirmed?",
        "What cable, signal strength, router, switch port, or access point status was checked?",
        "What affected website, shared folder, cloud app, or internal service was tested successfully?",
        "What network error, packet loss, or intermittent disconnect symptom remains after the fix?",
        "What recent network change or outage status was checked before closure?",
    ],
    "Hardware": [
        "What power, display, keyboard, mouse, and peripheral status was confirmed after the fix?",
        "What disk, RAM, storage, temperature, or hardware warning status was checked?",
        "What restart or boot test result confirms the device is stable after the fix?",
        "What cable, port, adapter, or component test was completed to isolate the hardware fault?",
        "What remaining noise, heat, warning light, or physical damage was observed after the fix?",
    ],
    "Software": [
        "What app restart, version, update, and error-log status was confirmed after the fix?",
        "What normal user workflow was tested successfully in the affected application?",
        "What required background service, dependency, or permission status was checked?",
        "What recent install, update, or configuration change was reviewed before closure?",
        "What related app, file, or integration was tested for side effects after the fix?",
    ],
    "Printer": [
        "What test print, queue status, driver, paper, toner, and connection status was confirmed?",
        "What printer panel alert, error code, or supply warning remains after the fix?",
        "What user device or application was tested to confirm printing works normally?",
        "What network or USB connection status was checked for the printer?",
        "What default printer, paper size, and print setting status was verified?",
    ],
    "Account": [
        "What login result, lock status, password expiry, MFA/SSO, and access status was confirmed?",
        "What permission, role, group, mailbox, or shared-drive access was verified?",
        "What usual device, browser, VPN, or application login was tested successfully?",
        "What recent account change, reset, or policy update was checked before closure?",
        "What remaining authentication error or access limitation was observed after the fix?",
    ],
    "Other": [
        "What exact symptom, error, or user workflow was retested after the fix?",
        "What device, operating system, location, app, or service details were confirmed?",
        "What restart, reconnect, refresh, or repeat-use test result was recorded?",
        "What related device, app, service, or permission was checked for side effects?",
        "What recent change, update, movement, or outage was reviewed before closure?",
    ],
}

GENERAL_HEALTH_CHECK_FALLBACK = [
    "What network status was confirmed, including WiFi/Ethernet connection and IP address if available?",
    "What performance status was checked, including boot time, disk space, RAM usage, or unusual slowness?",
    "What critical app, file access, browser, or business workflow was tested after the fix?",
    "What remaining warning, error, alert, or user-impacting symptom was observed before closure?",
]

YES_NO_QUESTION_PREFIXES = (
    "is ",
    "are ",
    "can ",
    "could ",
    "did ",
    "do ",
    "does ",
    "has ",
    "have ",
    "was ",
    "were ",
)


def latest_health_check(ticket: Ticket) -> HealthCheck | None:
    if not ticket.health_checks:
        return None
    return sorted(ticket.health_checks, key=lambda x: x.created_at)[-1]


def _extract_json_text(text: str) -> str:
    cleaned = (text or "").strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`").strip()
        if cleaned.lower().startswith("json"):
            cleaned = cleaned[4:].strip()
    if cleaned.startswith("{") or cleaned.startswith("["):
        return cleaned
    start_obj = cleaned.find("{")
    start_arr = cleaned.find("[")
    starts = [s for s in [start_obj, start_arr] if s != -1]
    if not starts:
        return cleaned
    start = min(starts)
    end_obj = cleaned.rfind("}")
    end_arr = cleaned.rfind("]")
    end = max(end_obj, end_arr)
    if end > start:
        return cleaned[start:end + 1]
    return cleaned


def _is_yes_no_style_question(question: str) -> bool:
    lowered = question.lstrip().lower()
    return lowered.startswith(YES_NO_QUESTION_PREFIXES)


def _fallback_question_pool(fallback_category: str) -> list[str]:
    return (
        HEALTH_CHECK_FALLBACK.get(fallback_category, HEALTH_CHECK_FALLBACK["Other"])
        + GENERAL_HEALTH_CHECK_FALLBACK
        + HEALTH_CHECK_FALLBACK["Other"]
    )


def _sanitize_questions(raw_questions: list[str], fallback_category: str, max_questions: int) -> list[str]:
    cleaned: list[str] = []
    seen: set[str] = set()
    for q in raw_questions:
        if q is None:
            continue
        q_text = str(q).replace("\n", " ").strip()
        if not q_text:
            continue
        if _is_yes_no_style_question(q_text):
            continue
        if len(q_text) > 180:
            q_text = q_text[:180].rstrip()
        if not q_text.endswith("?"):
            q_text = q_text.rstrip(".")
            q_text = f"{q_text}?"
        key = q_text.lower()
        if key in seen:
            continue
        cleaned.append(q_text)
        seen.add(key)
        if len(cleaned) >= max_questions:
            break

    if len(cleaned) < max_questions:
        for q in _fallback_question_pool(fallback_category):
            q_text = str(q).strip()
            if not q_text:
                continue
            key = q_text.lower()
            if key in seen:
                continue
            cleaned.append(q_text)
            seen.add(key)
            if len(cleaned) >= max_questions:
                break

    if not cleaned:
        return _fallback_question_pool(fallback_category)[:max_questions]
    return cleaned


def _health_questions_ai(issue_title: str, description: str, category: str, max_questions: int) -> list[str] | None:
    if not GEMINI_API_KEY or not HEALTH_AI_ENABLED:
        return None

    prompt = f"""
You are an IT helpdesk quality-assurance assistant.

Return ONLY valid JSON (no markdown) with EXACT key:
questions

Rules:
- questions must be concise closure health checks for a technician who just fixed the issue
- avoid asking for credentials or personal data
- do not ask yes/no-only questions; ask for evidence, value, status, or test result
- use short questions, ideally under 22 words each
- mix the checklist: original issue verification, category checks, and general device/service health
- include network/IP and performance/storage/RAM checks when a workstation or device is involved
- avoid repeating the same cable, power, login, or symptom check in different words
- provide exactly {max_questions} questions

Category: {category}
Title: {issue_title}
Description: {description}
""".strip()

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent"

    try:
        resp = requests.post(
            url,
            params={"key": GEMINI_API_KEY},
            timeout=30,
            json={
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {
                    "temperature": 0.2,
                    "maxOutputTokens": 250,
                    "response_mime_type": "application/json",
                },
            },
        )
        resp.raise_for_status()
        data = resp.json()
        text = data["candidates"][0]["content"]["parts"][0]["text"].strip()
        text = _extract_json_text(text)
        parsed = json.loads(text)
        if isinstance(parsed, dict) and "questions" in parsed:
            parsed = parsed.get("questions", [])
        if not isinstance(parsed, list):
            return None
        return [str(q).strip() for q in parsed if str(q).strip()]
    except Exception as exc:
        logger.warning(
            "Gemini health-check generation failed; using fallback questions. error_type=%s",
            type(exc).__name__,
        )
        return None


def parse_questions_payload(raw_json: str) -> list[str] | None:
    if not raw_json:
        return None
    try:
        data = json.loads(raw_json)
    except Exception:
        return None
    if isinstance(data, dict) and "questions" in data:
        data = data.get("questions", [])
    if not isinstance(data, list):
        return None
    questions = []
    for q in data:
        q_text = str(q).strip()
        if q_text:
            questions.append(q_text)
    return questions or None


def _issue_specific_questions(issue_title: str, description: str) -> list[str]:
    title = (issue_title or "").strip()
    if not title:
        title = "the reported issue"
    short_title = title if len(title) <= 80 else title[:80].rstrip()
    return [
        f"What evidence confirms '{short_title}' no longer happens after the fix?",
        f"What reproduction steps were retested for '{short_title}', and what was the result?",
        "What remaining error, alert, or symptom was observed after the fix?",
        "What related app, service, device, or permission was checked for side effects?",
    ]


def _add_unique_questions(target: list[str], seen: set[str], candidates: list[str], limit: int) -> None:
    for question in candidates:
        if len(target) >= limit:
            return
        q_text = str(question).strip()
        if not q_text or _is_yes_no_style_question(q_text):
            continue
        key = q_text.lower()
        if key in seen:
            continue
        target.append(q_text)
        seen.add(key)


def _balanced_health_questions(
    issue_title: str,
    description: str,
    category: str,
    ai_questions: list[str] | None,
    max_questions: int,
) -> list[str]:
    selected: list[str] = []
    seen: set[str] = set()

    issue_questions = _issue_specific_questions(issue_title, description)
    general_slots = 2 if max_questions >= 5 else 1
    issue_slots = 1
    middle_slots = max(0, max_questions - issue_slots - general_slots)

    _add_unique_questions(selected, seen, issue_questions, issue_slots)
    middle_candidates = (ai_questions or []) + HEALTH_CHECK_FALLBACK.get(category, HEALTH_CHECK_FALLBACK["Other"])
    _add_unique_questions(selected, seen, middle_candidates, issue_slots + middle_slots)
    _add_unique_questions(selected, seen, GENERAL_HEALTH_CHECK_FALLBACK, max_questions)
    _add_unique_questions(selected, seen, _fallback_question_pool(category), max_questions)
    return selected


def health_questions(issue_title: str, description: str, category: str) -> list[str]:
    fallback_category = category if category in HEALTH_CHECK_FALLBACK else "Other"
    max_questions = HEALTH_AI_QUESTION_COUNT
    ai_questions = _health_questions_ai(issue_title, description, fallback_category, max_questions)
    balanced = _balanced_health_questions(
        issue_title,
        description,
        fallback_category,
        ai_questions,
        max_questions,
    )
    return _sanitize_questions(balanced, fallback_category, max_questions)


def get_or_create_health_questions(ticket: Ticket, db=None) -> list[str]:
    existing = parse_questions_payload(ticket.health_questions_json or "")
    if existing:
        return existing
    qs = health_questions(ticket.issue_title, ticket.description, ticket.category)
    ticket.health_questions_json = json.dumps(qs, ensure_ascii=True, separators=(",", ":"))
    if db is not None:
        db.add(ticket)
    return qs


def format_health_check_display(health: HealthCheck | None) -> dict | None:
    if not health or not health.checklist_json:
        return None
    try:
        data = json.loads(health.checklist_json)
    except Exception:
        return {"type": "raw", "raw": health.checklist_json}

    if isinstance(data, dict) and "questions" in data:
        questions = []
        for item in data.get("questions", []):
            if isinstance(item, dict):
                question = str(item.get("question", "")).strip()
                answer = str(item.get("answer", "")).strip()
            else:
                question = str(item).strip()
                answer = ""
            if question:
                questions.append({"question": question, "answer": answer})
        return {
            "type": "qa",
            "category": data.get("category"),
            "questions": questions,
            "failure_reason": data.get("failure_reason"),
            "next_action": data.get("next_action"),
            "override_requested": data.get("override_requested"),
            "override_reason": data.get("override_reason"),
        }

    if isinstance(data, dict):
        out = []
        for k, v in data.items():
            key = str(k).strip()
            val = str(v).strip()
            if key:
                out.append({"question": key, "answer": val})
        return {"type": "kv", "questions": out}

    if isinstance(data, list):
        questions = []
        for item in data:
            question = str(item).strip()
            if question:
                questions.append({"question": question, "answer": ""})
        return {"type": "list", "questions": questions}

    return {"type": "raw", "raw": health.checklist_json}
