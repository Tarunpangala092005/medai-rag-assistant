"""
Stage 2 of data collection (paper Sec. III-A).
Reads data/links.csv, visits each health-topic page, extracts the main
article text, and saves it as one .txt file per topic under
knowledge_base/raw_text/. This is the corpus later chunked + embedded
into FAISS.

Usage:
    python scraper/scrape_pages.py --links data/links.csv --out knowledge_base/raw_text
"""
import argparse
import csv
import os
import re
import time
import requests
from bs4 import BeautifulSoup

HEADERS = {"User-Agent": "Mozilla/5.0 (research data collection; contact: student project)"}

# Headings that mark the end of real article content on a WebMD page --
# everything after these is "More on <topic>" recommendation cards,
# doctor listings, related-links boilerplate, or the site footer
# (confirmed by inspecting live pages).
STOP_HEADING_MARKERS = ("more on ", "explore more on", "related links", "top doctors")
# "Sources" / "Update History" often appear as short standalone lines
# rather than proper <h2>/<h3> tags, so check exact-ish text too.
STOP_EXACT_MARKERS = {"sources", "update history"}


def slugify(title):
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", title.strip().lower())
    return slug.strip("_")[:80] or "topic"


def extract_article_text(html):
    """Anchors extraction to the page's real <h1> article title and
    collects paragraph/list/subheading text until hitting one of the
    known boilerplate section markers. This avoids the more fragile
    approach of guessing a container tag/class, which risks pulling in
    "More on <topic>" recommendation cards and footer links that live
    in the same page flow as the real article."""
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup.find_all(["script", "style"]):
        tag.decompose()

    h1 = soup.find("h1")
    started = h1 is None  # if no h1 found, fall back to scanning from the top
    collected = []

    for tag in soup.find_all(True):
        if not started:
            if tag is h1:
                started = True
            continue

        if tag.name in ("h2", "h3", "p", "li"):
            heading_text = tag.get_text(strip=True).lower()
            if any(marker in heading_text for marker in STOP_HEADING_MARKERS):
                break
            if heading_text in STOP_EXACT_MARKERS:
                break

        if tag.name in ("p", "li", "h2", "h3"):
            text = tag.get_text(" ", strip=True)
            if len(text) > 20:
                collected.append(text)

    return "\n".join(collected).strip()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--links", default="data/links.csv")
    parser.add_argument("--out", default="knowledge_base/raw_text")
    parser.add_argument("--delay", type=float, default=1.0)
    parser.add_argument("--limit", type=int, default=None,
                         help="optional cap for a quick test run")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)

    with open(args.links, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if args.limit:
        rows = rows[: args.limit]

    saved = 0
    for i, row in enumerate(rows, 1):
        title, url = row["title"], row["url"]
        fname = os.path.join(args.out, f"{slugify(title)}.txt")
        if os.path.exists(fname):
            continue
        try:
            resp = requests.get(url, headers=HEADERS, timeout=15)
            resp.raise_for_status()
        except requests.RequestException as e:
            print(f"[{i}/{len(rows)}] skip {url}: {e}")
            continue
        text = extract_article_text(resp.text)
        if len(text) < 100:
            print(f"[{i}/{len(rows)}] too short, skip: {title}")
            continue
        with open(fname, "w", encoding="utf-8") as out:
            out.write(f"TITLE: {title}\nSOURCE_URL: {url}\n\n{text}")
        saved += 1
        print(f"[{i}/{len(rows)}] saved {fname}")
        time.sleep(args.delay)

    print(f"Done. {saved} topic files saved to {args.out}")


if __name__ == "__main__":
    main()
