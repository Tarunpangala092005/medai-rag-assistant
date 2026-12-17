"""
Live lookup against the MedlinePlus Web Service (U.S. National Library
of Medicine, NIH) -- https://medlineplus.gov/about/developers/webservices/

This is a free, keyless, no-registration API that returns real,
trusted health-topic pages ranked by relevance to a keyword query. It
lets the chatbot ground answers in verified sources for ANY condition,
not just the small local demo corpus in knowledge_base/raw_text/.

Used as a second retrieval channel alongside the local FAISS index:
FAISS covers whatever you've indexed locally, MedlinePlus covers
everything else in real time.
"""
import xml.etree.ElementTree as ET
import requests

MEDLINEPLUS_ENDPOINT = "https://wsearch.nlm.nih.gov/ws/query"


def _clean(elem) -> str:
    """MedlinePlus wraps matched query terms in <span> tags inside
    title/snippet content -- strip all tags, keep the text."""
    if elem is None:
        return ""
    return "".join(elem.itertext()).strip()


def search_medlineplus(query: str, max_results: int = 4) -> list[dict]:
    """Returns a list of {title, url, snippet} dicts for the given
    query, or an empty list if the request fails or nothing matches.
    Never raises -- network hiccups shouldn't break a chat turn."""
    params = {"db": "healthTopics", "term": query, "retmax": max_results}
    try:
        resp = requests.get(MEDLINEPLUS_ENDPOINT, params=params, timeout=6)
        resp.raise_for_status()
    except requests.RequestException:
        return []

    try:
        root = ET.fromstring(resp.content)
    except ET.ParseError:
        return []

    results = []
    for doc in root.findall(".//document"):
        url = doc.get("url", "")
        title_el = doc.find("./content[@name='title']")
        snippet_el = doc.find("./content[@name='snippet']")
        title = _clean(title_el) or "MedlinePlus health topic"
        snippet = _clean(snippet_el)
        if url:
            results.append({"title": title, "url": url, "snippet": snippet})
    return results
