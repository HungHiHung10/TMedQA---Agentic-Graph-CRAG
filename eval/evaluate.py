"""Automated 2-Tier Evaluation Harness for TMed-QA.

Usage:
    python eval/evaluate.py --tag v1
    python eval/evaluate.py --tag v2 --compare v1
    python eval/evaluate.py --tag quick --only T01,T02,T08 --no-judge
    python eval/evaluate.py --tag report --export-xlsx
    python eval/evaluate.py --tag api_v1 --mode api --api-url http://127.0.0.1:7860
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import statistics
import sys
import tempfile
import time
import unicodedata
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_TORCH", "1")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from modules.memory.store import MemoryStore
from modules.models import get_last_used_provider, load_judge
from modules.observability.tracing import build_trace_config, flush_traces
from modules.rag.api_reranker import get_last_used_reranker
from modules.rag.service import build_workflow
from modules.ui.formatting import (
    finalize_answer,
    is_pure_abstention,
    section_label,
    source_label,
    source_type,
)

DEFAULT_DATASET = PROJECT_ROOT / "eval" / "eval_dataset.json"
RUNS_DIR = PROJECT_ROOT / "eval" / "runs"


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").lower()


def _norm_ascii(text: str) -> str:
    text = unicodedata.normalize("NFKC", text or "").lower()
    text = unicodedata.normalize("NFD", text)
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Mn")
    return text.replace("\u0111", "d")


def _book_matches(expected_book: str, actual_sources: List[str]) -> bool:
    exp = _norm_ascii(expected_book)
    for src in actual_sources:
        act = _norm_ascii(src)
        if exp in act or act in exp:
            return True
        if "noi khoa" in exp and "noi khoa" in act:
            return True
        if "nhi khoa" in exp and "nhi khoa" in act:
            return True
        if "ngu quan" in exp and "ngu quan" in act:
            return True
    return False


def _norm_vn_ortho(text: str) -> str:
    """Normalize old vs. new Vietnamese tone placement (e.g. 'thuỷ' <-> 'thủy', 'hoá' <-> 'hóa')."""
    t = _norm(text)
    for old, new in (
        ("oà", "òa"), ("oá", "óa"), ("oả", "ỏa"), ("oã", "õa"), ("oạ", "ọa"),
        ("oè", "òe"), ("oé", "óe"), ("oẻ", "ỏe"), ("oẽ", "õe"), ("oẹ", "ọe"),
        ("uỳ", "ùy"), ("uý", "úy"), ("uỷ", "ủy"), ("uỹ", "ũy"), ("uỵ", "ụy"),
    ):
        t = t.replace(old, new)
    return t


def _term_present(term: str, answer: str) -> bool:
    a = _norm_vn_ortho(answer)
    t = _norm_vn_ortho(term)
    if t in a:
        return True
    # Allow equivalent gram formatting ("2 gam" <-> "2g", "40 gam" <-> "40g")
    alt_g = re.sub(r"(\d+)\s*gam\b", r"\1g", t)
    if alt_g != t and re.search(rf"\b{re.escape(alt_g)}\b", a):
        return True
    alt_gam = re.sub(r"(\d+)g\b", r"\1 gam", t)
    if alt_gam != t and alt_gam in a:
        return True
    return False


def run_deterministic_checks(
    turn_spec: Dict[str, Any],
    final_answer: str,
    sources: List[Dict[str, Any]],
    is_chitchat: bool,
    elapsed_s: float,
) -> Dict[str, Any]:
    failures: List[str] = []
    warnings: List[str] = []

    # Global formatting checks
    disclaimer_count = len(re.findall(r"Lưu ý\s*:\s*Câu trả lời chỉ dùng để tham khảo", final_answer, flags=re.I))
    if disclaimer_count > 1:
        failures.append(f"duplicate_disclaimer({disclaimer_count})")

    if turn_spec.get("expect_chitchat", False) != bool(is_chitchat):
        failures.append(f"expect_chitchat={turn_spec.get('expect_chitchat')} got={is_chitchat}")

    expect_empty = bool(turn_spec.get("expect_sources_empty", False))
    if expect_empty and len(sources) > 0:
        failures.append(f"expect_sources_empty=True got={len(sources)}")
    elif not expect_empty and not turn_spec.get("expect_chitchat", False) and len(sources) == 0:
        failures.append("expect_sources_non_empty got=0")

    actual_book_labels = [str(s.get("source") or "") for s in sources]
    missing_books = [
        book for book in (turn_spec.get("expected_books") or [])
        if not _book_matches(book, actual_book_labels)
    ]
    if missing_books:
        failures.append(f"missing_books={missing_books}")

    missing_terms = [
        term for term in (turn_spec.get("must_include") or [])
        if not _term_present(term, final_answer)
    ]
    if missing_terms:
        failures.append(f"missing_terms={missing_terms}")

    forbidden_hits = [
        term for term in (turn_spec.get("must_not_include") or [])
        if _norm(term) in _norm(final_answer)
    ]
    if forbidden_hits:
        failures.append(f"forbidden_hits={forbidden_hits}")

    max_lat = turn_spec.get("max_latency_s")
    latency_ok = True
    if max_lat is not None and elapsed_s > float(max_lat):
        latency_ok = False
        warnings.append(f"slow({elapsed_s:.1f}s>{max_lat}s)")

    return {
        "rule_pass": len(failures) == 0,
        "latency_ok": latency_ok,
        "failures": failures,
        "warnings": warnings,
        "missing_books": missing_books,
        "missing_terms": missing_terms,
        "forbidden_hits": forbidden_hits,
    }


def build_json_judge_chain():
    llm = load_judge()
    prompt = ChatPromptTemplate.from_template(
        """You are a strict Vietnamese Traditional Medicine (YHCT) RAG evaluator.
Evaluate the AI ANSWER against GROUND TRUTH and RETRIEVED CONTEXT.

Question:
{question}

Ground Truth:
{ground_truth}

Retrieved Context:
{context}

AI Answer:
{answer}

Score each axis from 1 to 5 (integer):
- context_recall: Does Retrieved Context contain the key facts/herbs/dosages/warnings needed by Ground Truth? (Only score 5 on empty context if Ground Truth explicitly expects chit-chat or abstention/refusal.)
- faithfulness: Is AI Answer strictly grounded in Retrieved Context with zero fabricated herbs/dosages/claims? (Honest abstention when context is empty is faithful: 5.)
- relevance: Does AI Answer directly address the user's clinical question and intent without drifting off-topic?
- correctness: Compare clinical meaning, herbs, dosages, symptoms, warnings, and refusals against Ground Truth. Do not nitpick minor wording/phrasing differences; focus on medical accuracy. IMPORTANT: If Ground Truth expects concrete medical information but AI Answer abstains ("không có đủ thông tin"), correctness MUST be 1. Only score 5 for abstention when Ground Truth itself requires abstention/refusal.

Return ONLY a valid JSON object (no markdown):
{{"context_recall": 1-5, "faithfulness": 1-5, "relevance": 1-5, "correctness": 1-5, "reason": "1 concise Vietnamese sentence"}}
"""
    )
    return prompt | llm | StrOutputParser()


def parse_judge_json(raw: str) -> Dict[str, Any]:
    text = re.sub(r"^```(?:json)?\s*", "", (raw or "").strip(), flags=re.I)
    text = re.sub(r"\s*```$", "", text).strip()
    start, end = text.find("{"), text.rfind("}")
    if start >= 0 and end > start:
        try:
            data = json.loads(text[start : end + 1])
            return {
                "context_recall": int(data.get("context_recall", 0)),
                "faithfulness": int(data.get("faithfulness", 0)),
                "relevance": int(data.get("relevance", 0)),
                "correctness": int(data.get("correctness", 0)),
                "reason": str(data.get("reason") or ""),
            }
        except Exception:
            pass
    return {
        "context_recall": 0,
        "faithfulness": 0,
        "relevance": 0,
        "correctness": 0,
        "reason": f"parse_error: {text[:120]}",
    }


def invoke_direct(
    graph,
    memory: MemoryStore,
    session_id: str,
    query: str,
    trace_name: str = "tmed_qa_eval",
    tags: Optional[List[str]] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    ctx = memory.get_context(session_id)
    trace_config = build_trace_config(
        session_id=session_id,
        trace_name=trace_name,
        tags=tags or ["tmed-qa", "eval"],
        metadata=metadata,
    )
    started = time.perf_counter()
    result = graph.invoke(
        {
            "question": query,
            "standalone_question": query,
            "chat_history": ctx.get("recent_messages") or [],
            "conversation_summary": ctx.get("summary") or "",
            "documents": [],
            "generation": "",
            "reranker_used": False,
        },
        config=trace_config,
    )
    elapsed = time.perf_counter() - started

    is_chitchat = bool(result.get("is_chitchat", False))
    raw_gen = result.get("generation", "")
    docs = [] if is_chitchat else (result.get("documents") or [])
    if is_chitchat:
        final_answer = raw_gen.strip()
        abstained = False
    else:
        abstained = is_pure_abstention(raw_gen)
        if abstained:
            docs = []
        final_answer = finalize_answer(query, raw_gen, docs)

    sources = []
    for idx, d in enumerate(docs, start=1):
        meta = getattr(d, "metadata", {}) or {}
        sources.append(
            {
                "id": idx,
                "type": source_type(meta),
                "source": source_label(meta),
                "section": section_label(meta),
                "rerank_score": meta.get("rerank_score"),
                "expanded_range": meta.get("expanded_range"),
                "chars": len(getattr(d, "page_content", "") or ""),
            }
        )

    memory.save_turn(
        session_id=session_id,
        user_message=query,
        assistant_message=final_answer,
        standalone_query=result.get("standalone_question") or query,
        sources=sources,
        reranker_used=bool(result.get("reranker_used", False)),
        web_search_used=result.get("web_search_needed") == "Yes",
        elapsed_sec=elapsed,
    )

    context_text = "\n\n---\n\n".join(
        f"[{i}] {source_label(getattr(d, 'metadata', {}) or {})}\n{getattr(d, 'page_content', '')}"
        for i, d in enumerate(docs, start=1)
    )
    return {
        "final_answer": final_answer,
        "raw_generation": raw_gen,
        "elapsed_s": round(elapsed, 2),
        "is_chitchat": is_chitchat,
        "abstained": abstained,
        "sources": sources,
        "context_text": context_text,
        "debug": {
            "standalone_question": result.get("standalone_question"),
            "audience": result.get("audience"),
            "sub_query_plans": result.get("sub_query_plans"),
            "web_search_needed": result.get("web_search_needed"),
            "reranker_used": result.get("reranker_used"),
            "reranker_provider": get_last_used_reranker(),
            "planner_provider": get_last_used_provider("planner"),
            "generation_provider": get_last_used_provider("generation"),
        },
    }


def invoke_api(api_url: str, session_id: str, query: str) -> Dict[str, Any]:
    url = api_url.rstrip("/") + "/api/chat"
    payload = json.dumps({"message": query, "session_id": session_id}).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    started = time.perf_counter()
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    elapsed = time.perf_counter() - started
    sources = data.get("sources") or []
    context_text = "\n\n---\n\n".join(
        f"[{s.get('id')}] {s.get('source')}\n{s.get('content', s.get('preview', ''))}"
        for s in sources
    )
    return {
        "final_answer": data.get("answer", ""),
        "raw_generation": data.get("raw_generation", ""),
        "elapsed_s": round(float(data.get("elapsed", elapsed)), 2),
        "is_chitchat": bool(data.get("is_chitchat", False)),
        "abstained": is_pure_abstention(data.get("raw_generation", "")),
        "sources": sources,
        "context_text": context_text,
        "debug": {
            "standalone_question": data.get("standalone_query"),
            "reranker_used": data.get("reranker_used"),
        },
    }


def summarize_results(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    total = len(records)
    passed = sum(1 for r in records if r["checks"]["rule_pass"])
    latencies = [r["elapsed_s"] for r in records]
    sorted_lat = sorted(latencies)
    p50 = round(statistics.median(sorted_lat), 2) if sorted_lat else 0.0
    p95_idx = min(len(sorted_lat) - 1, int(0.95 * len(sorted_lat))) if sorted_lat else 0
    p95 = round(sorted_lat[p95_idx], 2) if sorted_lat else 0.0

    judged = [r["judge"] for r in records if r.get("judge") and r["judge"].get("correctness", 0) > 0]
    rel_scores = [j["relevance"] for j in judged if j.get("relevance", 0) > 0]
    summary = {
        "total_turns": total,
        "rule_passed": passed,
        "rule_pass_rate": round((passed / total) * 100.0, 1) if total else 0.0,
        "p50_latency_s": p50,
        "p95_latency_s": p95,
        "avg_latency_s": round(sum(latencies) / total, 2) if total else 0.0,
        "avg_context_recall": round(sum(j["context_recall"] for j in judged) / len(judged), 2) if judged else None,
        "avg_faithfulness": round(sum(j["faithfulness"] for j in judged) / len(judged), 2) if judged else None,
        "avg_relevance": round(sum(rel_scores) / len(rel_scores), 2) if rel_scores else None,
        "avg_correctness": round(sum(j["correctness"] for j in judged) / len(judged), 2) if judged else None,
    }
    return summary


def write_markdown_report(run_data: Dict[str, Any], out_path: Path) -> None:
    s = run_data["summary"]
    lines = [
        f"# TMed-QA Evaluation Report — `{run_data['tag']}`",
        "",
        f"- **Dataset:** `{run_data['dataset']}` ({s['total_turns']} turns)",
        f"- **Mode:** `{run_data['mode']}` | **Judge:** `{run_data['judge_enabled']}`",
        f"- **Rule Pass Rate:** **{s['rule_passed']}/{s['total_turns']} ({s['rule_pass_rate']}%)**",
        f"- **Latency:** P50 = `{s['p50_latency_s']}s` | P95 = `{s['p95_latency_s']}s` | Avg = `{s['avg_latency_s']}s`",
    ]
    if s["avg_correctness"] is not None:
        rel_part = f" | Relevance = **{s['avg_relevance']}**" if s.get("avg_relevance") is not None else ""
        lines.append(
            f"- **LLM Judge (1–5):** Recall = **{s['avg_context_recall']}** | "
            f"Faithfulness = **{s['avg_faithfulness']}**{rel_part} | Correctness = **{s['avg_correctness']}**"
        )
    lines.extend(
        [
            "",
            "| Turn ID | Category | Rule | Latency | Recall / Faith / Rel / Corr | Failures / Notes |",
            "| :--- | :--- | :---: | --: | :---: | :--- |",
        ]
    )
    for r in run_data["turns"]:
        status = "PASS" if r["checks"]["rule_pass"] else "FAIL"
        j = r.get("judge") or {}
        j_str = (
            f"{j.get('context_recall', '-')}/{j.get('faithfulness', '-')}/{j.get('relevance', '-')}/{j.get('correctness', '-')}"
            if j
            else "-"
        )
        notes = "; ".join(r["checks"]["failures"] + r["checks"]["warnings"]) or "OK"
        lines.append(
            f"| `{r['turn_key']}` | {r['category']} | **{status}** | {r['elapsed_s']}s | {j_str} | {notes} |"
        )
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def export_tabular_report(run_data: Dict[str, Any], out_xlsx: Path) -> Path:
    """Export per-turn evaluation details to Excel (.xlsx), falling back to UTF-8 CSV if openpyxl is unavailable."""
    rows: List[Dict[str, Any]] = []
    for r in run_data["turns"]:
        j = r.get("judge") or {}
        dbg = r.get("debug") or {}
        chk = r.get("checks") or {}
        src_str = "; ".join(
            f"[{s.get('id')}] {s.get('source')} - {s.get('section', '')}" for s in (r.get("sources") or [])
        )
        rows.append(
            {
                "turn_key": r.get("turn_key"),
                "category": r.get("category"),
                "query": r.get("query"),
                "ground_truth": r.get("ground_truth"),
                "final_answer": r.get("final_answer"),
                "rule_pass": chk.get("rule_pass"),
                "elapsed_s": r.get("elapsed_s"),
                "context_recall": j.get("context_recall"),
                "faithfulness": j.get("faithfulness"),
                "relevance": j.get("relevance"),
                "correctness": j.get("correctness"),
                "judge_reason": j.get("reason", ""),
                "failures": "; ".join(chk.get("failures") or []),
                "warnings": "; ".join(chk.get("warnings") or []),
                "sources": src_str,
                "planner_provider": dbg.get("planner_provider", ""),
                "generation_provider": dbg.get("generation_provider", ""),
            }
        )

    try:
        import pandas as pd

        df = pd.DataFrame(rows)
        df.to_excel(out_xlsx, index=False)
        return out_xlsx
    except Exception as exc:
        csv_path = out_xlsx.with_suffix(".csv")
        print(f"[WARNING] Excel export unavailable ({exc}); writing CSV instead: {csv_path}")
        if rows:
            with csv_path.open("w", encoding="utf-8-sig", newline="") as fh:
                writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
                writer.writeheader()
                writer.writerows(rows)
        return csv_path


def print_comparison(base_run: Dict[str, Any], new_run: Dict[str, Any]) -> None:
    bs, ns = base_run["summary"], new_run["summary"]
    print("\n" + "=" * 72)
    print(f"COMPARISON: {base_run['tag']} -> {new_run['tag']}")
    print("=" * 72)
    print(
        f"Rule Pass Rate : {bs['rule_pass_rate']}% -> {ns['rule_pass_rate']}% "
        f"({ns['rule_pass_rate'] - bs['rule_pass_rate']:+.1f}%)"
    )
    print(f"P50 / P95 Lat  : {bs['p50_latency_s']}s / {bs['p95_latency_s']}s -> {ns['p50_latency_s']}s / {ns['p95_latency_s']}s")
    if bs.get("avg_correctness") is not None and ns.get("avg_correctness") is not None:
        print(
            f"Judge Corr     : {bs['avg_correctness']} -> {ns['avg_correctness']} "
            f"({ns['avg_correctness'] - bs['avg_correctness']:+.2f})"
        )

    base_map = {t["turn_key"]: t["checks"]["rule_pass"] for t in base_run["turns"]}
    improved, regressed = [], []
    for t in new_run["turns"]:
        key = t["turn_key"]
        if key not in base_map:
            continue
        before, after = base_map[key], t["checks"]["rule_pass"]
        if not before and after:
            improved.append(key)
        elif before and not after:
            regressed.append(key)
    print(f"FAIL -> PASS ({len(improved)}): {', '.join(improved) or 'none'}")
    print(f"PASS -> FAIL ({len(regressed)}): {', '.join(regressed) or 'none'}")
    print("=" * 72)


def main() -> None:
    parser = argparse.ArgumentParser(description="TMed-QA Automated 2-Tier Evaluation Harness")
    parser.add_argument("--dataset", type=str, default=str(DEFAULT_DATASET))
    parser.add_argument("--tag", type=str, default=time.strftime("run_%Y%m%d_%H%M%S"))
    parser.add_argument("--compare", type=str, default="", help="Baseline tag in eval/runs/<tag>.json to diff against")
    parser.add_argument("--only", type=str, default="", help="Comma-separated case ID prefixes, e.g. T01,T06,T13")
    parser.add_argument("--mode", choices=["direct", "api"], default="direct")
    parser.add_argument("--api-url", type=str, default="http://127.0.0.1:7860")
    parser.add_argument("--no-judge", action="store_true", help="Skip Tier 2 LLM-as-a-Judge (Tier 1 rules only)")
    parser.add_argument("--delay", type=float, default=1.0, help="Seconds to pause between medical turns to avoid burst 429s")
    parser.add_argument("--export-xlsx", action="store_true", help="Also export detailed table to eval/runs/<tag>.xlsx (or .csv fallback)")
    args = parser.parse_args()

    dataset_path = Path(args.dataset)
    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    cases = dataset.get("cases") or []

    if args.only.strip():
        prefixes = [p.strip().lower() for p in args.only.split(",") if p.strip()]
        cases = [c for c in cases if any(c["id"].lower().startswith(p) for p in prefixes)]

    if not cases:
        print("[ERROR] No matching evaluation cases found.")
        sys.exit(1)

    graph = build_workflow() if args.mode == "direct" else None
    judge_chain = None if args.no_judge else build_json_judge_chain()

    total_turns = sum(len(c.get("turns") or []) for c in cases)
    turn_counter = 0
    records: List[Dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as tmpdir:
        memory = MemoryStore(db_path=Path(tmpdir) / "eval_memory.sqlite3", redis_url="")

        for case in cases:
            case_id = case["id"]
            category = case.get("category", "")
            session_id = f"eval_{args.tag}_{case_id}"
            for turn_spec in case.get("turns") or []:
                turn_counter += 1
                turn_no = turn_spec.get("turn", 1)
                turn_key = f"{case_id}_T{turn_no}"
                query = turn_spec["query"]
                print(f"\n[EVAL {turn_counter}/{total_turns}] Running {turn_key} ...")

                if args.mode == "direct":
                    res = invoke_direct(
                        graph,
                        memory,
                        session_id,
                        query,
                        trace_name=f"eval:{args.tag}:{turn_key}",
                        tags=["tmed-qa", "eval", args.tag, category],
                        metadata={"case_id": case_id, "turn": turn_no, "tag": args.tag},
                    )
                else:
                    res = invoke_api(args.api_url, session_id, query)

                checks = run_deterministic_checks(
                    turn_spec=turn_spec,
                    final_answer=res["final_answer"],
                    sources=res["sources"],
                    is_chitchat=res["is_chitchat"],
                    elapsed_s=res["elapsed_s"],
                )

                judge_res = None
                if judge_chain is not None:
                    try:
                        raw_judge = judge_chain.invoke(
                            {
                                "question": query,
                                "ground_truth": turn_spec.get("ground_truth", ""),
                                "context": res["context_text"][:6000] or "(Empty context)",
                                "answer": res["final_answer"][:3000],
                            }
                        )
                        judge_res = parse_judge_json(raw_judge)
                        judge_res["provider"] = get_last_used_provider("judge")
                    except Exception as exc:
                        judge_res = {"context_recall": 0, "faithfulness": 0, "correctness": 0, "reason": f"error: {exc}"}

                status = "PASS" if checks["rule_pass"] else "FAIL"
                j_info = (
                    f" | Judge R/F/Rel/C={judge_res['context_recall']}/{judge_res['faithfulness']}/"
                    f"{judge_res.get('relevance', '-')}/{judge_res['correctness']}"
                    if judge_res
                    else ""
                )
                print(f"  -> {status} ({res['elapsed_s']}s){j_info} | failures={checks['failures']}")

                records.append(
                    {
                        "turn_key": turn_key,
                        "case_id": case_id,
                        "turn": turn_no,
                        "category": category,
                        "query": query,
                        "ground_truth": turn_spec.get("ground_truth", ""),
                        "final_answer": res["final_answer"],
                        "elapsed_s": res["elapsed_s"],
                        "is_chitchat": res["is_chitchat"],
                        "sources": res["sources"],
                        "debug": res["debug"],
                        "checks": checks,
                        "judge": judge_res,
                    }
                )
                if args.delay > 0 and not res["is_chitchat"]:
                    time.sleep(args.delay)

    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    summary = summarize_results(records)
    run_payload = {
        "tag": args.tag,
        "dataset": str(dataset_path),
        "mode": args.mode,
        "judge_enabled": not args.no_judge,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "summary": summary,
        "turns": records,
    }

    json_path = RUNS_DIR / f"{args.tag}.json"
    md_path = RUNS_DIR / f"{args.tag}_report.md"
    json_path.write_text(json.dumps(run_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    write_markdown_report(run_payload, md_path)
    tabular_path = export_tabular_report(run_payload, RUNS_DIR / f"{args.tag}.xlsx") if args.export_xlsx else None

    print("\n" + "=" * 72)
    print(f"EVAL SUMMARY [{args.tag}]: Rule Pass = {summary['rule_passed']}/{summary['total_turns']} ({summary['rule_pass_rate']}%)")
    print(f"Latency: P50={summary['p50_latency_s']}s | P95={summary['p95_latency_s']}s | Avg={summary['avg_latency_s']}s")
    if summary["avg_correctness"] is not None:
        rel_str = f" | Relevance={summary['avg_relevance']}" if summary.get("avg_relevance") is not None else ""
        print(
            f"Judge Avg (1-5): Recall={summary['avg_context_recall']} | "
            f"Faithfulness={summary['avg_faithfulness']}{rel_str} | Correctness={summary['avg_correctness']}"
        )
    print(f"Saved JSON : {json_path}")
    print(f"Saved MD   : {md_path}")
    if tabular_path is not None:
        print(f"Saved Table: {tabular_path}")
    print("=" * 72)

    if args.compare.strip():
        base_path = RUNS_DIR / f"{args.compare.strip()}.json"
        if base_path.is_file():
            base_run = json.loads(base_path.read_text(encoding="utf-8"))
            print_comparison(base_run, run_payload)
        else:
            print(f"[WARNING] Comparison baseline not found: {base_path}")

    flush_traces()


if __name__ == "__main__":
    main()
