"""
Runs the paper's exact comparison (Sec. IV): standalone Gemini vs. the
proposed RAG system, over the same set of queries, measuring:
- average disease/condition predictions per query (lower = better,
  more specific/grounded -- paper reported 5.7 baseline vs 2.8 proposed)
- average response time in seconds (paper reported 3.6s for proposed)
- Table 4's six qualitative criteria (1-5, judged automatically here)

Writes a per-query CSV (evaluation/results/raw_results.csv) and a
summary markdown report (evaluation/results/report.md) that also
prints the paper's own published numbers alongside yours for direct
comparison.

Usage:
    python evaluation/run_benchmark.py
    python evaluation/run_benchmark.py --limit 5    # quick smoke test
"""
import argparse
import csv
import os
import sys
import time

from dotenv import load_dotenv

load_dotenv()

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from google import genai

from src.rag_chain import MedicalRAGChatbot
from evaluation.test_queries import TEXT_QUERIES
from evaluation.baseline_gemini import ask_standalone_gemini
from evaluation.condition_extractor import count_named_conditions
from evaluation.judge import judge_response

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
RAW_CSV = os.path.join(RESULTS_DIR, "raw_results.csv")
REPORT_MD = os.path.join(RESULTS_DIR, "report.md")

# The base paper's own reported numbers (Sec. IV / Table 4), used as a
# fixed reference point alongside whatever you measure here.
PAPER_BASELINE = {
    "conditions_per_query": 5.7,
    "response_time_s": None,  # not separately reported for standalone Gemini
}
PAPER_PROPOSED = {
    "conditions_per_query": 2.8,
    "response_time_s": 3.6,
    "grounding": 3.9,
    "relevance": 4.8,
    "fluency": 4.9,
    "medical_correctness": None,  # paper marked this N.A.
    "user_safety": 4.2,
    "personalization": 4.8,
}


def summarize_sources(sources: list) -> str:
    if not sources:
        return "(none)"
    return "; ".join(f"{s.get('title')} ({s.get('source')})" for s in sources[:5])


def run_one(client, bot, question: str, row_writer):
    # --- Baseline: standalone Gemini, no RAG ---
    t0 = time.time()
    baseline_text = ask_standalone_gemini(client, question)
    baseline_time = time.time() - t0
    baseline_n_cond, baseline_cond_list = count_named_conditions(client, baseline_text)
    baseline_scores = judge_response(client, question, baseline_text, "(no retrieval used)")

    # --- Proposed: FAISS + MedlinePlus + Google Search grounding ---
    t0 = time.time()
    result = bot.answer(question, history=[])
    proposed_time = time.time() - t0
    proposed_text = result["answer"]
    proposed_sources = result["sources"]
    proposed_n_cond, proposed_cond_list = count_named_conditions(client, proposed_text)
    proposed_scores = judge_response(
        client, question, proposed_text, summarize_sources(proposed_sources)
    )

    row_writer.writerow({
        "question": question,
        "baseline_time_s": round(baseline_time, 2),
        "baseline_n_conditions": baseline_n_cond,
        "baseline_conditions": "; ".join(baseline_cond_list),
        **{f"baseline_{k}": v for k, v in baseline_scores.items()},
        "proposed_time_s": round(proposed_time, 2),
        "proposed_n_conditions": proposed_n_cond,
        "proposed_conditions": "; ".join(proposed_cond_list),
        "proposed_n_sources": len(proposed_sources),
        **{f"proposed_{k}": v for k, v in proposed_scores.items()},
    })

    return {
        "baseline_time": baseline_time, "baseline_n_cond": baseline_n_cond,
        "baseline_scores": baseline_scores,
        "proposed_time": proposed_time, "proposed_n_cond": proposed_n_cond,
        "proposed_scores": proposed_scores, "proposed_n_sources": len(proposed_sources),
    }


def _avg(values):
    values = [v for v in values if v is not None]
    return round(sum(values) / len(values), 2) if values else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None,
                         help="run only the first N queries (for a quick smoke test)")
    args = parser.parse_args()

    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        print("GOOGLE_API_KEY not set. Copy .env.example to .env and add your key.")
        sys.exit(1)

    os.makedirs(RESULTS_DIR, exist_ok=True)

    client = genai.Client(api_key=api_key)
    bot = MedicalRAGChatbot(api_key)

    queries = TEXT_QUERIES[: args.limit] if args.limit else TEXT_QUERIES
    print(f"Running benchmark over {len(queries)} queries...")

    fieldnames = [
        "question", "baseline_time_s", "baseline_n_conditions", "baseline_conditions",
        "baseline_grounding", "baseline_relevance", "baseline_fluency",
        "baseline_medical_correctness", "baseline_user_safety", "baseline_personalization",
        "proposed_time_s", "proposed_n_conditions", "proposed_conditions", "proposed_n_sources",
        "proposed_grounding", "proposed_relevance", "proposed_fluency",
        "proposed_medical_correctness", "proposed_user_safety", "proposed_personalization",
    ]

    all_runs = []
    with open(RAW_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for i, q in enumerate(queries, 1):
            print(f"[{i}/{len(queries)}] {q[:70]}...")
            try:
                run = run_one(client, bot, q, writer)
                all_runs.append(run)
                f.flush()
            except Exception as e:
                print(f"  ! error on this query, skipping: {e}")

    if not all_runs:
        print("No successful runs -- nothing to report.")
        sys.exit(1)

    measured = {
        "baseline_conditions_per_query": _avg([r["baseline_n_cond"] for r in all_runs]),
        "baseline_time_s": _avg([r["baseline_time"] for r in all_runs]),
        "proposed_conditions_per_query": _avg([r["proposed_n_cond"] for r in all_runs]),
        "proposed_time_s": _avg([r["proposed_time"] for r in all_runs]),
        "proposed_n_sources": _avg([r["proposed_n_sources"] for r in all_runs]),
    }
    for crit in ["grounding", "relevance", "fluency", "medical_correctness",
                 "user_safety", "personalization"]:
        measured[f"baseline_{crit}"] = _avg([r["baseline_scores"].get(crit) for r in all_runs])
        measured[f"proposed_{crit}"] = _avg([r["proposed_scores"].get(crit) for r in all_runs])

    write_report(measured, len(all_runs))
    print(f"\nDone. Raw per-query results: {RAW_CSV}")
    print(f"Summary report: {REPORT_MD}")


def write_report(m: dict, n: int):
    def fmt(v):
        return "N/A" if v is None else v

    lines = []
    lines.append(f"# Benchmark Report ({n} queries)\n")
    lines.append("Standalone Gemini (no RAG) vs. Proposed System (FAISS + MedlinePlus + "
                  "Google Search grounding), following the base paper's Sec. IV methodology.\n")

    lines.append("## Quantitative comparison\n")
    lines.append("| Metric | Paper: Standalone Gemini | Paper: Proposed RAG | Your: Standalone Gemini | Your: Proposed System |")
    lines.append("|---|---|---|---|---|")
    lines.append(f"| Avg. conditions/query (lower = more specific) | {PAPER_BASELINE['conditions_per_query']} | "
                 f"{PAPER_PROPOSED['conditions_per_query']} | {fmt(m['baseline_conditions_per_query'])} | "
                 f"{fmt(m['proposed_conditions_per_query'])} |")
    lines.append(f"| Avg. response time (s) | - | {PAPER_PROPOSED['response_time_s']} | "
                 f"{fmt(m['baseline_time_s'])} | {fmt(m['proposed_time_s'])} |")
    lines.append(f"| Avg. sources cited/query | - | - | - | {fmt(m['proposed_n_sources'])} |")

    lines.append("\n## Qualitative comparison (Table 4 style, 1-5 scale)\n")
    lines.append("| Criterion | Paper: Proposed RAG | Your: Standalone Gemini | Your: Proposed System |")
    lines.append("|---|---|---|---|")
    for crit in ["grounding", "relevance", "fluency", "medical_correctness",
                 "user_safety", "personalization"]:
        lines.append(f"| {crit.replace('_', ' ').title()} | {fmt(PAPER_PROPOSED[crit])} | "
                     f"{fmt(m[f'baseline_{crit}'])} | {fmt(m[f'proposed_{crit}'])} |")

    lines.append("\n## Notes\n")
    lines.append("- 'Conditions/query' and Table-4 scores are estimated here by Gemini acting "
                 "as an automated judge (same spirit as the paper's 'mix of automated tools and "
                 "manual inspection' -- you should still manually spot-check a sample, "
                 "especially Medical Correctness, which the paper itself marked N/A because it "
                 "requires clinician validation, out of scope for an automated script.")
    lines.append("- Response times depend on your network and Google's API load at run time, "
                 "not just the architecture -- treat as directional, not a precise replication "
                 "of the paper's hardware/network conditions.")
    lines.append("- Run with a larger query set (edit `evaluation/test_queries.py`) for more "
                 "statistically meaningful averages; the paper used 119 queries across 30 "
                 "sessions.")

    with open(REPORT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


if __name__ == "__main__":
    main()
