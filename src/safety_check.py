"""
Lightweight, deterministic red-flag/emergency detector. Runs as a fast
keyword-pattern check (no extra API call, no added latency/cost) rather
than an LLM call, since safety flagging needs to be fast and
predictable rather than probabilistic.

This is a coarse first-pass safety net, not a clinical triage tool --
it flags message patterns that are commonly associated with
emergencies so the UI can surface an urgent banner and nearby
hospitals. It will have false negatives (missed emergencies phrased
unusually) and false positives (flagged non-emergencies); it doesn't
replace clinical judgment or a real triage protocol, and should never
be the only safety mechanism in a system making real health decisions.
"""
import re

# Each entry: (regex pattern, human-readable reason shown to the user).
# Patterns are intentionally broad/OR-based -- better to over-flag than
# miss something time-critical.
RED_FLAG_PATTERNS = [
    (r"\bchest pain\b.*\b(short(ness)? of breath|can'?t breathe|sweating|arm pain|jaw pain)\b",
     "Chest pain with additional symptoms (possible heart attack pattern)"),
    (r"\b(can'?t breathe|difficulty breathing|struggling to breathe|gasping for air)\b",
     "Severe difficulty breathing"),
    (r"\bface\b.{0,15}\b(droop|drooping)\b|\bslurred speech\b|"
     r"\bsudden (numbness|weakness)\b|\bone side of (the |your )?(face|body)\b.{0,25}\b(numb|weak|droop)",
     "Possible stroke symptoms (facial drooping, slurred speech, sudden weakness)"),
    (r"\b(severe|uncontrolled|won'?t stop) bleeding\b|\bbleeding (heavily|a lot)\b",
     "Severe or uncontrolled bleeding"),
    (r"\b(suicidal|want to die|end my life|kill myself|hurt myself)\b",
     "Possible suicidal ideation or self-harm risk"),
    (r"\b(anaphyla|throat (is )?closing|swelling.{0,15}throat|can'?t swallow.{0,15}swelling)\b",
     "Possible severe allergic reaction (anaphylaxis)"),
    (r"\b(unconscious|passed out|unresponsive|not waking up)\b",
     "Loss of consciousness / unresponsiveness"),
    (r"\b(seizure|convulsion|convulsing)\b.{0,20}\b(first time|won'?t stop|several minutes)\b",
     "Seizure that is prolonged or a first-time occurrence"),
    (r"\bsevere (abdominal|stomach) pain\b.*\b(rigid|can'?t move|vomiting blood)\b|"
     r"\bvomiting blood\b|\bblood in (stool|vomit)\b",
     "Severe abdominal symptoms with blood or rigidity"),
    (r"\bhigh fever\b.*\b(infant|newborn|baby|stiff neck)\b|\bstiff neck\b.*\bfever\b",
     "High fever with stiff neck, or in an infant (possible meningitis pattern)"),
    (r"\bthoughts of (hurting|harming) (someone|others)\b",
     "Possible risk of harm to others"),
]

EMERGENCY_BANNER = (
    "\u26a0\ufe0f **This may be a medical emergency.** If you are experiencing this now, "
    "please call your local emergency number (e.g. 911, 112, 999) or go to the nearest "
    "emergency room immediately. Do not wait for a chatbot response."
)


def check_for_red_flags(text: str) -> tuple[bool, list]:
    """Returns (is_emergency, matched_reasons)."""
    text_lower = text.lower()
    matched = []
    for pattern, reason in RED_FLAG_PATTERNS:
        if re.search(pattern, text_lower):
            matched.append(reason)
    return (len(matched) > 0, matched)
