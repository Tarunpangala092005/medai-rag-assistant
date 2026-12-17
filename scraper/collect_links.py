"""
Stage 1 of data collection (paper Sec. III-A).
Crawls WebMD's alphabetical health-topic index pages, extracts every
topic hyperlink, and writes them to a CSV roadmap for stage 2.

Real topic links are scattered across dozens of unpredictable URL path
segments (/lung/, /brain/, /a-to-z-guides/<slug>, /anxiety-panic/,
/epilepsy/, etc. -- confirmed by inspecting the live page), so instead
of a hardcoded path whitelist, this anchors extraction to the actual
"Topics Starting With ..." heading on each letter page and collects
every link between it and the next heading (where an unrelated
"More on Health A-Z" / "Related Links" section begins).

Usage:
    python scraper/collect_links.py --out data/links.csv
"""
import argparse
import csv
import time
import string
import requests
from bs4 import BeautifulSoup

BASE_INDEX_URL = "https://www.webmd.com/a-to-z-guides/health-topics"
HEADERS = {"User-Agent": "Mozilla/5.0 (research data collection; contact: student project)"}

# Headings that mark the END of the real topic list on each letter page.
STOP_MARKERS = ("more on health a-z", "related links", "find more top doctors")
# A few link labels that appear inside the topic section but aren't
# actual health topics.
NOISE_LABELS = {"videos a-z", "view all", "back"}


def get_letter_urls():
    """Letter 'a' is the base index page with no query param; every
    other letter is ?pg=<letter> (confirmed against the live site)."""
    urls = [BASE_INDEX_URL]
    for letter in string.ascii_lowercase[1:]:
        urls.append(f"{BASE_INDEX_URL}?pg={letter}")
    return urls


def extract_links_from_page(html, seen):
    soup = BeautifulSoup(html, "html.parser")
    links = []
    in_section = False

    for tag in soup.find_all(True):
        if tag.name in ("h1", "h2", "h3", "h4"):
            heading_text = tag.get_text(strip=True).lower()
            if "topics starting with" in heading_text:
                in_section = True
                continue
            if in_section and any(marker in heading_text for marker in STOP_MARKERS):
                # nothing useful follows on the page after this point
                break

        if in_section and tag.name == "a" and tag.has_attr("href"):
            href = tag["href"]
            text = tag.get_text(strip=True)
            if not text or len(text) < 3:
                continue
            if text.lower() in NOISE_LABELS:
                continue
            if not href.startswith("http"):
                href = "https://www.webmd.com" + href
            if href not in seen:
                seen.add(href)
                links.append((text, href))

    return links


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="data/links.csv")
    parser.add_argument("--delay", type=float, default=1.0,
                         help="seconds between requests (be polite)")
    args = parser.parse_args()

    seen = set()
    rows = []
    for url in get_letter_urls():
        try:
            resp = requests.get(url, headers=HEADERS, timeout=15)
            resp.raise_for_status()
        except requests.RequestException as e:
            print(f"[skip] {url}: {e}")
            continue
        found = extract_links_from_page(resp.text, seen)
        rows.extend(found)
        print(f"{url} -> {len(found)} new links (total {len(rows)})")
        time.sleep(args.delay)

    with open(args.out, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["title", "url"])
        writer.writerows(rows)
    print(f"Saved {len(rows)} links to {args.out}")


if __name__ == "__main__":
    main()
