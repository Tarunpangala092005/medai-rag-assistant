"""
Section III-C of the paper: the conversational RAG core.

Three retrieval/grounding channels feed every answer:
1. Local FAISS index -- whatever you've indexed locally.
2. Live MedlinePlus lookup -- any condition, via the free NLM API.
3. Gemini's built-in Google Search grounding -- lets the model search
   the live web itself and cite whatever real, relevant pages it finds
   (Mayo Clinic, NHS, CDC, Cleveland Clinic, Healthline, etc.), matched
   specifically to the symptoms/question just asked, not a fixed
   single database.

The model is instructed to return a single structured JSON object
(top possible conditions, each with a risk level, an explanation,
supporting/contradicting evidence, and sources; plus a doctor summary
and recommended specialist) rather than one free-text paragraph, so
the UI can render an explainable, itemized assessment and build a PDF
report from it. If the model's output can't be parsed as that JSON
shape (rare, but not impossible with an LLM), we fall back to
wrapping its raw text as a single "Assessment" item so the UI never
breaks.
"""
import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from google import genai
from google.genai import types

from src.medlineplus_client import search_medlineplus
from src.safety_check import check_for_red_flags, EMERGENCY_BANNER

# NOTE: gemini-2.5-flash was reported sunset for new API keys after the
# Gemini 3 rollout and previously caused calls to fail silently. Set
# GEMINI_TEXT_MODEL to override if this model doesn't work for your key.
TEXT_MODEL = os.getenv("GEMINI_TEXT_MODEL", "gemini-2.5-flash")
EMBED_MODEL = os.getenv("HF_EMBEDDING_MODEL", "BAAI/bge-base-en-v1.5")
INDEX_DIR = os.getenv("FAISS_INDEX_DIR", "knowledge_base/faiss_index")
MAX_SOURCES = 5  # cap total sources shown, and skip Gemini calls where possible to conserve free-tier quota
MAX_CONDITIONS = 5

SAFETY_DISCLAIMER = (
    "This information is not a substitute for professional medical advice. "
    "If symptoms are severe, worsening, or you are concerned, please see a "
    "doctor or seek emergency care."
)

# Markers for transient, worth-retrying Gemini errors: 503/UNAVAILABLE
# ("high demand" overload on Google's side, not a bug in this app) and
# 429/RESOURCE_EXHAUSTED (free-tier rate limit). Anything else (a bad
# prompt, an auth error, a real bug) is not retried -- it's raised
# immediately so it surfaces instead of being masked by a silent retry
# loop.
_RETRYABLE_MARKERS = ("503", "UNAVAILABLE", "429", "RESOURCE_EXHAUSTED", "overloaded")


def _is_retryable(exc: Exception) -> bool:
    return any(marker in str(exc) for marker in _RETRYABLE_MARKERS)


def _call_with_retry(fn, max_attempts: int = 3, base_delay: float = 2.0):
    """Calls fn() with exponential backoff (2s, 4s, ...) on transient
    Gemini errors only. Re-raises immediately on the final attempt, or
    on any non-retryable error, so the caller's existing error handling
    (app.py's safe_error_text + user-facing message) still applies."""
    last_exc = None
    for attempt in range(max_attempts):
        try:
            return fn()
        except Exception as e:
            last_exc = e
            if not _is_retryable(e) or attempt == max_attempts - 1:
                raise
            time.sleep(base_delay * (2 ** attempt))
    raise last_exc  # unreachable -- loop above always returns or raises

SYSTEM_PROMPT_TEMPLATE = """You are a preliminary health-assessment assistant. You are NOT a doctor
and must never present your output as a confirmed diagnosis. Use the
retrieved medical reference context below as your primary grounding --
prefer it over general knowledge, and do not invent facts that
contradict it. You also have live web search available -- use it to
find and ground your answer in current, reputable medical sources
(e.g. Mayo Clinic, NHS, CDC, Cleveland Clinic, MedlinePlus, WebMD,
Healthline) specific to the symptoms described, rather than relying on
only one source.

RETRIEVED CONTEXT (local knowledge base + MedlinePlus):
{context}

CONVERSATION SUMMARY SO FAR:
{history_summary}

IMAGE DESCRIPTION (if an image was provided):
{image_description}

USER'S CURRENT MESSAGE:
{question}

Respond with ONLY a single valid JSON object -- no markdown code
fences, no prose before or after it -- matching exactly this shape:

{{
  "conditions": [
    {{
      "name": "Condition name",
      "category": "Short category tag, e.g. 'Fungal skin infection', 'Inflammatory skin condition'",
      "risk_level": "Low" | "Moderate" | "High",
      "likelihood_percent": 0-100 (integer; your relative estimate of how likely this condition is versus the others listed -- illustrative, not a calibrated clinical probability),
      "why": "1-2 sentence explanation of why this condition fits the reported symptoms",
      "supporting_evidence": ["short evidence point grounded in the context/search above", "..."],
      "key_factors": [
        {{"factor": "short observation, e.g. 'Ring-shaped lesion with central clearing'", "effect": "supports" | "against", "weight": "High" | "Medium" | "Low"}}
      ]
    }}
  ],
  "image_findings": ["short visual feature actually observed in the uploaded image, e.g. 'Annular (ring-shaped) lesion', 'Raised scaly border' -- omit or use an empty list if no image was provided"],
  "doctor_summary": "A concise paragraph the user could read aloud or show to a doctor: symptoms reported, top possibilities, and what to check or mention first.",
  "recommended_specialist": "Type of doctor/specialist to see (e.g. 'Dermatologist', 'General physician', 'Emergency care')",
  "clarifying_questions": ["Optional question that would help narrow the assessment -- omit or use an empty list if not needed"],
  "next_steps": ["Concrete, ordered next action, e.g. 'Consult a dermatologist within a few days', 'Monitor for spreading or fever' -- 2-4 items"],
  "home_remedies": ["Reasonable self-care step that's safe to try at home given the likely conditions -- omit or use an empty list if none are appropriate (e.g. red-flag symptoms present)"],
  "overall_confidence": "Low" | "Moderate" | "High",
  "confidence_reason": "1 sentence on what drives that confidence level (e.g. limited detail provided, textbook-clear presentation, conflicting signals)",
  "limitations": "1 sentence naming the biggest gap in this assessment (e.g. no lab data, image quality, symptom duration not given)"
}}

Rules:
- List up to {max_conditions} possible conditions, ordered most to
  least likely, grounded in the retrieved context and/or search
  results above. If evidence only clearly supports 1-2 conditions,
  return fewer rather than padding the list.
- risk_level reflects how serious/urgent that specific condition would
  be if it turned out to be correct, not how likely it is.
  likelihood_percent reflects relative likelihood, not severity --
  the two are independent (a low-likelihood condition can still be
  high risk).
- key_factors must include both factors that support the condition and
  ones that argue against it when they exist (mark each "supports" or
  "against") -- this is the explainable-AI breakdown, so don't omit
  genuine counter-evidence just because the condition is likely overall.
- Every "why", evidence point, and factor must be grounded in the
  retrieved context or live search above -- do not invent sources or
  fabricate citations.
- image_findings must only list features you can actually see
  described in the IMAGE DESCRIPTION above -- never invent visual
  findings when no image was provided.
- home_remedies must never include anything for a condition flagged
  High risk or for red-flag/emergency presentations -- return an empty
  list in that case and defer to next_steps/professional care instead.
- Keep each bullet point short (under ~20 words).
- Present these as possibilities to discuss with a doctor, never as a
  confirmed diagnosis.
"""


def _extract_first_json_object(text: str):
    """Scans for the first complete, balanced top-level {...} object,
    tracking brace depth and JSON string escaping so braces inside
    quoted strings (or stray braces in trailing prose/citations after
    the object, which grounded search responses sometimes add) don't
    throw off the match. Far more robust than a greedy regex, which
    would grab everything from the first '{' to the very last '}' in
    the whole response and then fail to parse. Returns None if no
    balanced object is found."""
    start = text.find("{")
    if start == -1:
        return None
    depth = 0
    in_string = False
    escape = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
        else:
            if ch == '"':
                in_string = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return text[start:i + 1]
    return None


def _parse_structured_response(raw_text: str):
    """Extracts and validates the model's JSON assessment. Returns None
    if it isn't valid/well-shaped JSON, so the caller can fall back
    gracefully instead of crashing the turn."""
    if not raw_text:
        return None
    text = raw_text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    candidate = _extract_first_json_object(text) or text
    try:
        data = json.loads(candidate)
    except (json.JSONDecodeError, TypeError):
        return None
    if not isinstance(data, dict) or not isinstance(data.get("conditions"), list):
        return None
    data["conditions"] = data["conditions"][:MAX_CONDITIONS]
    return data


def _rag_only_fallback(docs, live_results) -> dict:
    """Used when Gemini generation ultimately fails (e.g. a sustained
    503/429) even after _call_with_retry's attempts. The retrieval
    step -- local FAISS + live MedlinePlus -- doesn't call Gemini at
    all, so it has already succeeded by this point; rather than
    throwing that away and showing a hard error, this surfaces the raw
    retrieved reference passages directly. Clearly labeled as
    unprocessed reference material, not an AI-generated assessment,
    since nothing here has been reasoned about or risk-ranked."""
    conditions = []
    for d in docs[:MAX_CONDITIONS]:
        conditions.append({
            "name": d.metadata.get("title") or "Retrieved reference",
            "category": "Local knowledge base (not AI-analyzed)",
            "risk_level": "Unknown",
            "likelihood_percent": None,
            "why": (d.page_content or "")[:500],
            "supporting_evidence": [],
            "key_factors": [],
        })
    remaining = max(0, MAX_CONDITIONS - len(conditions))
    for r in live_results[:remaining]:
        conditions.append({
            "name": r.get("title") or "MedlinePlus result",
            "category": "MedlinePlus (not AI-analyzed)",
            "risk_level": "Unknown",
            "likelihood_percent": None,
            "why": r.get("snippet") or "(no snippet provided)",
            "supporting_evidence": [],
            "key_factors": [],
        })
    return {
        "conditions": conditions,
        "image_findings": [],
        "doctor_summary": (
            "The AI reasoning step is temporarily unavailable (Gemini is "
            "overloaded or rate-limited), so this shows raw reference "
            "material retrieved for your question instead of an analyzed "
            "assessment. Please resend your message shortly for a full "
            "AI-generated assessment."
        ),
        "recommended_specialist": "General physician",
        "clarifying_questions": [],
        "next_steps": ["Resend your message in a minute or two for a full, "
                        "AI-analyzed assessment."],
        "home_remedies": [],
        "overall_confidence": "Unknown",
        "confidence_reason": "",
        "limitations": "Generated from raw retrieval only, without Gemini "
                       "reasoning, due to a temporary service outage.",
    }


def _fallback_structured(raw_text: str) -> dict:
    """Used when the model didn't return parseable JSON -- wraps its
    raw text as a single condition entry so the UI still has something
    coherent to render instead of breaking."""
    return {
        "conditions": [{
            "name": "Assessment",
            "category": "",
            "risk_level": "Unknown",
            "likelihood_percent": None,
            "why": raw_text or "(no response text returned)",
            "supporting_evidence": [],
            "key_factors": [],
        }],
        "image_findings": [],
        "doctor_summary": raw_text or "",
        "recommended_specialist": "General physician",
        "clarifying_questions": [],
        "next_steps": [],
        "home_remedies": [],
        "overall_confidence": "Unknown",
        "confidence_reason": "",
        "limitations": "The model's response couldn't be parsed into a "
                       "structured assessment this turn.",
    }


def _flatten_structured(structured: dict) -> str:
    """Plain-text summary of the structured assessment, used as the
    chat-message text shown in the chat panel (and as a readable
    fallback anywhere plain text is needed)."""
    lines = []
    for c in structured.get("conditions", []):
        name = c.get("name", "Unknown")
        risk = c.get("risk_level", "Unknown")
        why = c.get("why", "")
        lines.append(f"- {name} ({risk} risk): {why}")
    if structured.get("doctor_summary"):
        lines.append("")
        lines.append(f"Summary: {structured['doctor_summary']}")
    return "\n".join(lines) if lines else "(no structured assessment returned)"


def _history_summary_text(structured: dict) -> str:
    """Shorter than _flatten_structured -- this is what gets fed back
    into future turns' CONVERSATION SUMMARY, so it stays compact (just
    condition names + risk level, no reasoning/evidence) rather than
    growing the prompt with the full explanation on every turn."""
    lines = []
    for c in structured.get("conditions", [])[:3]:
        lines.append(f"- {c.get('name', 'Unknown')} ({c.get('risk_level', 'Unknown')} risk)")
    if structured.get("doctor_summary"):
        lines.append(f"Summary: {structured['doctor_summary']}")
    return "\n".join(lines) if lines else "(no structured assessment returned)"


class MedicalRAGChatbot:
    def __init__(self, api_key: str):
        self.client = genai.Client(api_key=api_key)
        self.embeddings = None
        self._vectorstore = None
        self._kb_ready = threading.Event()
        # Heavy part (torch + embedding model + FAISS index) loads in a
        # background thread, so the UI appears immediately instead of
        # blocking for the whole model/index load.
        threading.Thread(target=self._load_kb, daemon=True).start()

    def _load_kb(self):
        try:
            index_file = os.path.join(INDEX_DIR, "index.faiss")
            if os.path.isfile(index_file):
                from langchain_community.vectorstores import FAISS
                from langchain_huggingface import HuggingFaceEmbeddings
                self.embeddings = HuggingFaceEmbeddings(
                    model_name=EMBED_MODEL,
                    model_kwargs={"device": "cpu"},
                )
                self._vectorstore = FAISS.load_local(
                    INDEX_DIR, self.embeddings, allow_dangerous_deserialization=True
                )
                try:  # warm-up so the first real question is fast
                    self.embeddings.embed_query("warm up")
                except Exception:
                    pass
        except Exception:
            # Corrupted/incompatible index -- degrade gracefully to
            # live-lookup-only mode rather than crashing the app.
            self._vectorstore = None
        finally:
            self._kb_ready.set()

    @property
    def kb_loaded(self) -> bool:
        return self._kb_ready.is_set()

    @property
    def vectorstore(self):
        # Only blocks if a question arrives before loading has finished.
        self._kb_ready.wait(timeout=180)
        return self._vectorstore

    def is_ready(self) -> bool:
        """The app can run purely off live lookups even without a
        local FAISS index."""
        return True

    def retrieve(self, query: str, k: int = 5):
        """Similarity search against the local FAISS index (if any);
        dedupes by chunk text to avoid redundant context, per the
        paper's uniqueness step."""
        if not self.vectorstore:
            return []
        results = self.vectorstore.similarity_search(query, k=k)
        seen, unique = set(), []
        for doc in results:
            key = doc.page_content[:120]
            if key not in seen:
                seen.add(key)
                unique.append(doc)
        return unique

    def retrieve_live(self, query: str, k: int = 4):
        """Live lookup against MedlinePlus -- covers any condition,
        not just what's locally indexed."""
        return search_medlineplus(query, max_results=k)

    def format_context(self, docs, live_results) -> str:
        blocks = []
        for d in docs:
            title = d.metadata.get("title", "unknown")
            src = d.metadata.get("source", "unknown")
            blocks.append(f"[Local KB: {title} | {src}]\n{d.page_content}")
        for r in live_results:
            snippet = r.get("snippet") or "(no snippet provided)"
            blocks.append(f"[MedlinePlus: {r['title']} | {r['url']}]\n{snippet}")
        if not blocks:
            return "(no local/MedlinePlus reference documents found -- rely on web search)"
        return "\n\n".join(blocks)

    def _generate(self, prompt: str, use_search: bool = False):
        """Calls Gemini, retrying transient 503/429 errors with backoff.
        When use_search=True, enables Google Search grounding so the
        model can pull in live, relevant citations from across the
        web. Falls back to a plain (non-grounded) call if grounding
        isn't available on this API key/plan (or fails for any other
        reason), rather than breaking the whole turn."""
        if use_search:
            try:
                config = types.GenerateContentConfig(
                    tools=[types.Tool(google_search=types.GoogleSearch())]
                )
                return _call_with_retry(lambda: self.client.models.generate_content(
                    model=TEXT_MODEL, contents=prompt, config=config
                ))
            except Exception:
                pass  # fall through to ungrounded call below
        return _call_with_retry(lambda: self.client.models.generate_content(
            model=TEXT_MODEL, contents=prompt
        ))

    def _extract_grounded_sources(self, resp) -> list[dict]:
        """Pulls real cited URLs (across whatever sites Gemini actually
        searched -- Mayo Clinic, NHS, CDC, etc.) out of the grounding
        metadata, if present."""
        sources = []
        try:
            candidate = resp.candidates[0]
            metadata = getattr(candidate, "grounding_metadata", None)
            if metadata and metadata.grounding_chunks:
                for chunk in metadata.grounding_chunks:
                    web = getattr(chunk, "web", None)
                    if web and web.uri:
                        sources.append(
                            {"title": web.title or "Web source", "source": web.uri}
                        )
        except Exception:
            pass
        return sources

    def summarize_history(self, history: list) -> str:
        """Condenses prior turns into a short summary so the prompt stays
        bounded (paper Sec III-C-3).

        No longer calls Gemini to do this -- gemini-2.5-flash's free tier
        is limited to 5 requests/minute, and a second LLM call per turn
        just for summarization burns through that quickly. Plain
        truncation to the last few turns is good enough context for the
        main answer call, and keeps quota usage to one Gemini call per
        turn instead of two."""
        if not history:
            return "(no prior conversation)"
        turns = "\n".join(f"{h['role']}: {h['content']}" for h in history[-6:])
        return turns

    def answer(self, question: str, history: list, image_description: str = "",
               use_search: bool = True) -> dict:
        """Runs the full RAG turn and returns a structured assessment +
        sources used. Combines local FAISS retrieval, a live
        MedlinePlus lookup, and (optionally) Gemini's own Google
        Search grounding, so sourcing spans multiple trusted sites and
        stays specific to what was asked. Runs local FAISS retrieval,
        live MedlinePlus lookup, and chat-history summarization in
        parallel (they don't depend on each other) rather than one
        after another, to cut response time. Set use_search=False to
        skip live web-search grounding for a faster (but less
        broadly-sourced) turn."""
        retrieval_query = question if not image_description else f"{question} {image_description}"

        with ThreadPoolExecutor(max_workers=3) as executor:
            future_docs = executor.submit(self.retrieve, retrieval_query, 5)
            future_live = executor.submit(self.retrieve_live, retrieval_query, 4)
            future_summary = executor.submit(self.summarize_history, history)
            docs = future_docs.result()
            live_results = future_live.result()
            history_summary = future_summary.result()

        context = self.format_context(docs, live_results)

        prompt = SYSTEM_PROMPT_TEMPLATE.format(
            context=context,
            history_summary=history_summary,
            image_description=image_description or "(no image provided)",
            question=question,
            max_conditions=MAX_CONDITIONS,
        )

        resp = None
        generation_failed = False
        try:
            resp = self._generate(prompt, use_search=use_search)
            raw_text = (resp.text or "").strip()
            structured = _parse_structured_response(raw_text)
            parse_ok = structured is not None
            if structured is None:
                structured = _fallback_structured(raw_text)
        except Exception:
            # Gemini generation failed even after _call_with_retry's
            # attempts (sustained 503/429, or something non-retryable).
            # Retrieval above already succeeded independently of
            # Gemini, so fall back to showing that raw reference
            # material instead of a hard error.
            raw_text = ""
            parse_ok = False
            generation_failed = True
            structured = _rag_only_fallback(docs, live_results)
        structured.setdefault("closing_note", SAFETY_DISCLAIMER)

        sources = [
            {"title": d.metadata.get("title"), "source": d.metadata.get("source")}
            for d in docs
        ]
        sources += [
            {"title": f"{r['title']} (MedlinePlus)", "source": r["url"]}
            for r in live_results
        ]
        if use_search and resp is not None:
            sources += self._extract_grounded_sources(resp)

        # de-dupe by URL while preserving order, then cap to top MAX_SOURCES
        seen_urls, deduped = set(), []
        for s in sources:
            url = s.get("source")
            if url and url not in seen_urls:
                seen_urls.add(url)
                deduped.append(s)
        deduped = deduped[:MAX_SOURCES]

        # Fast, deterministic red-flag check (no extra API call) --
        # checks the user's own words plus any image description, not
        # the model's generated answer, so it doesn't depend on the
        # model happening to mention urgency.
        is_emergency, emergency_reasons = check_for_red_flags(
            f"{question} {image_description}"
        )

        return {
            "structured": structured,
            "answer": _flatten_structured(structured),
            "history_text": _history_summary_text(structured),
            "sources": deduped,
            "is_emergency": is_emergency,
            "emergency_reasons": emergency_reasons,
            "emergency_banner": EMERGENCY_BANNER if is_emergency else None,
            "parsed_ok": parse_ok,
            "raw_text": raw_text,
            "generation_failed": generation_failed,
        }