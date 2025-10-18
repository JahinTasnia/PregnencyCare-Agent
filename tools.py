from datetime import date, timedelta
from typing import List, Dict, Any
from dateutil import parser as dtparser
from pydantic import BaseModel, Field
from langchain_core.tools import tool


class EDDInput(BaseModel):
    lmp_date: str = Field(
        description="First day of last menstrual period (ISO or natural text)."
    )


@tool("estimate_due_date", args_schema=EDDInput)
def estimate_due_date(lmp_date: str) -> Dict[str, Any]:
    """Estimate due date via Naegele’s rule (LMP + 280 days) and current gestational age."""
    try:
        lmp = dtparser.parse(lmp_date).date()
    except Exception:
        return {"ok": False, "error": "Could not parse LMP date. Try '2025-07-12'."}

    edd = lmp + timedelta(days=280)
    today = date.today()
    ga_days = (today - lmp).days
    ga_weeks = max(0, ga_days // 7)
    ga_rem = max(0, ga_days % 7)
    return {
        "ok": True,
        "lmp": str(lmp),
        "edd": str(edd),
        "gestational_age": {"weeks": ga_weeks, "days": ga_rem},
        "method": "Naegele (LMP + 280 days)",
    }


class SymptomInput(BaseModel):
    symptoms: List[str] = Field(..., description="List of symptoms, lower-case text.")


RED_FLAGS = {
    "heavy bleeding",
    "severe bleeding",
    "fainting",
    "passing out",
    "seizure",
    "seizures",
    "severe abdominal pain",
    "chest pain",
    "shortness of breath",
    "severe headache",
    "vision changes",
    "blurred vision",
    "fever",
    "chills",
    "severe vomiting",
    "reduced fetal movement",
    "no fetal movement",
}


@tool("check_symptoms", args_schema=SymptomInput)
def check_symptoms(symptoms: List[str]) -> Dict[str, Any]:
    """Basic symptom triage to flag urgent patterns and suggest next steps."""
    sym_set = {s.strip().lower() for s in symptoms}
    urgent_hits = sorted(s for s in sym_set if any(k in s for k in RED_FLAGS))

    if urgent_hits:
        return {
            "ok": True,
            "triage": "urgent",
            "matched_red_flags": urgent_hits,
            "action": "Seek urgent in-person evaluation (e.g., emergency department) now.",
        }

    nonurgent = []
    if any("nausea" in s or "morning sickness" in s for s in sym_set):
        nonurgent.append("nausea/morning sickness")
    if any("back pain" in s for s in sym_set):
        nonurgent.append("back pain")
    if any("mild cramp" in s for s in sym_set):
        nonurgent.append("mild cramps")

    return {
        "ok": True,
        "triage": "non-urgent",
        "matched_patterns": nonurgent,
        "action": "Monitor with self-care; consult your clinician if persistent or worsening.",
    }


class MedSafetyInput(BaseModel):
    name: str = Field(..., description="Medication or supplement name.")


MED_DB = {
    "acetaminophen": {
        "pregnancy_note": "Often considered for short-term pain/fever. Use lowest effective dose, shortest duration. Confirm with clinician.",
        "otc": True,
    },
    "ibuprofen": {
        "pregnancy_note": "Avoid in 3rd trimester; earlier use needs clinician guidance.",
        "otc": True,
    },
    "prenatal vitamin": {
        "pregnancy_note": "Generally recommended; ensure folic acid (~400–800 µg).",
        "otc": True,
    },
    "vitamin a high dose": {
        "pregnancy_note": "Avoid high-dose vitamin A (teratogenic risk).",
        "otc": False,
    },
}


@tool("med_safety_info", args_schema=MedSafetyInput)
def med_safety_info(name: str) -> Dict[str, Any]:
    """Return a cautious safety blurb for a medication/supplement."""
    key = name.strip().lower()
    info = MED_DB.get(key)
    if not info:
        return {
            "ok": False,
            "message": "No entry in local mini-KB. Consult your clinician or pharmacist.",
        }
    return {"ok": True, "name": key, "note": info["pregnancy_note"], "otc": info["otc"]}


class WeekGuideInput(BaseModel):
    weeks: int = Field(..., ge=0, le=42, description="Gestational age in whole weeks.")


WEEK_TIPS = {
    range(
        0, 5
    ): "Start/maintain prenatal vitamins with folic acid; avoid alcohol and smoking.",
    range(
        5, 9
    ): "Nausea common; small frequent meals, hydration, ginger; seek help if unable to keep fluids down.",
    range(
        9, 14
    ): "Discuss screening options; continue gentle activity and sleep hygiene.",
    range(14, 28): "Energy often improves; plan anomaly scan; pelvic floor exercises.",
    range(
        28, 37
    ): "Monitor fetal movements daily from ~28w; discuss birth preferences; prep hospital bag.",
    range(
        37, 43
    ): "Term: know your unit’s induction policy; watch for labor signs; keep contacts ready.",
}


@tool("week_by_week_guide", args_schema=WeekGuideInput)
def week_by_week_guide(weeks: int) -> Dict[str, Any]:
    """Practical weekly tips for the given gestational week."""
    for r, tip in WEEK_TIPS.items():
        if weeks in r:
            return {"ok": True, "weeks": weeks, "tips": tip}
    return {
        "ok": True,
        "weeks": weeks,
        "tips": "Maintain routine care, hydration, nutrition, and rest.",
    }


class HotlineInput(BaseModel):
    country: str = Field(
        ..., description="Country name (e.g., 'Bangladesh', 'USA', 'UK')."
    )


HOTLINES = {
    "bangladesh": {
        "emergency": "999",
        "poison": "02-9140753",
        "mental_health": "333 (Gov info), check local NGOs",
    },
    "usa": {"emergency": "911", "poison": "1-800-222-1222", "mental_health": "988"},
    "uk": {
        "emergency": "999",
        "non_emergency": "111",
        "mental_health": "Samaritans 116 123",
    },
}


@tool("crisis_hotlines", args_schema=HotlineInput)
def crisis_hotlines(country: str) -> Dict[str, Any]:
    """Country-level emergency numbers for escalation."""
    c = country.strip().lower()
    info = HOTLINES.get(c, {})
    if not info:
        return {
            "ok": False,
            "message": "No hotline entry found. Use your local emergency number.",
        }
    return {"ok": True, "country": c, "contacts": info}


TOOLS = [
    estimate_due_date,
    check_symptoms,
    med_safety_info,
    week_by_week_guide,
    crisis_hotlines,
]
