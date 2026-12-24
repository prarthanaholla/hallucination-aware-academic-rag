# ================================================================
# eval_harness.py
#
# Scores the pipeline (Retriever -> GroqGenerator -> SentenceVerifier)
# against the hand-labelled gold set in tests/labeled_questions.csv.
#
#   S*/M* rows  answerable  -> an LLM judge grades the answer against
#                              the gold answer: CORRECT / INCOMPLETE / WRONG
#   O*    rows  unanswerable -> is_refusal(answer) is CORRECT (escalated
#                              properly), anything else is WRONG (fabricated)
#
# Each model is run ONCE; raw answers + full verifier output + judge
# labels are cached in eval_output/eval_cache_<model>.json, so a crashed
# run resumes where it stopped and every mode below is computed offline:
#
#   Mode A  no verifier       every answer is sent
#   Mode B  labels only       every answer is sent with its verdict;
#                             how well does the verdict predict bad answers?
#   Mode C  escalation gate   withhold the answer when the verdict is bad
#                             (strict: not TRUSTWORTHY; loose: UNRELIABLE
#                             or ABSTAINED)
#
# plus a risk-coverage sweep over the verifier's overall score.
#
# Usage (from Backend/):
#   PYTHONPATH=. python tests/eval_harness.py
#   PYTHONPATH=. python tests/eval_harness.py --model openai/gpt-oss-20b
#   PYTHONPATH=. python tests/eval_harness.py --top-k 8      # fixed k (default: auto)
#   PYTHONPATH=. python tests/eval_harness.py --retrieval hybrid   # BM25 + dense
#
# A question whose retrieved chunk ids match a cached run of the same model
# (any top_k / retrieval setting) reuses that answer and its judge result.
#   PYTHONPATH=. python tests/eval_harness.py --score-only   # no generation
#   PYTHONPATH=. python tests/eval_harness.py --reverify     # re-run local verifier on cache
#
# Outputs (Backend/eval_output/, <model> with "/" replaced by "_", plus "_k<N>"
# when --top-k is fixed; results_*.md also go to tests/results/):
#   eval_cache_<model>.json      raw answers, verifier output, judge labels
#   judge_log_<model>.csv        one row per question, with the judge's reason
#   results_<model>.json / .md   all metrics; the .md is README-ready
#   risk_coverage_<model>.csv / .png
# ================================================================

import sys

if sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

import argparse
import csv
import json
import os
import re
import time
from pathlib import Path

import groq
from dotenv import load_dotenv

from api.sentence_verifier import is_refusal

load_dotenv()

TESTS_DIR = Path(__file__).resolve().parent
CSV_PATH  = TESTS_DIR / "labeled_questions.csv"
OUT_DIR   = TESTS_DIR.parent / "eval_output"   # caches + logs, not committed
RESULTS_DIR = TESTS_DIR / "results"           # README-ready results_*.md, committed

DEFAULT_MODEL = "openai/gpt-oss-120b"
JUDGE_MODEL   = "openai/gpt-oss-120b"
KNOWN_MODELS  = ["openai/gpt-oss-120b", "openai/gpt-oss-20b", "llama-3.1-8b-instant"]

RETRY_TRIES    = 5
RETRY_WAIT_S   = 20      # backoff: 20s, 40s, 60s, ...
SLEEP_BETWEEN  = 2       # seconds between questions, to stay under TPM

LABELS        = ["CORRECT", "INCOMPLETE", "WRONG"]
BAD           = {"INCOMPLETE", "WRONG"}
GROUPS        = ["S", "M", "O"]
GROUP_NAMES   = {"S": "simple", "M": "multi-fact", "O": "out-of-scope"}
GATES         = {
    "strict (not TRUSTWORTHY)":       lambda v: v != "TRUSTWORTHY",
    "loose (UNRELIABLE / ABSTAINED)": lambda v: v in ("UNRELIABLE", "ABSTAINED"),
}


# -------------------------------------------------------
# Rate-limit handling
# -------------------------------------------------------
class DailyLimitReached(Exception):
    """Groq per-day quota is exhausted; retrying within minutes won't help."""


class RetriesExhausted(Exception):
    pass


def with_retry(fn, what: str):
    for attempt in range(1, RETRY_TRIES + 1):
        try:
            return fn()
        except groq.RateLimitError as e:
            msg = str(e)
            if "per day" in msg or "(TPD)" in msg or "(RPD)" in msg:
                raise DailyLimitReached(msg) from e
            wait = RETRY_WAIT_S * attempt
            print(f"  [429 on {what}, attempt {attempt}/{RETRY_TRIES}, waiting {wait}s]", flush=True)
            time.sleep(wait)
        except (groq.APIConnectionError, groq.InternalServerError) as e:
            wait = RETRY_WAIT_S * attempt
            print(f"  [{type(e).__name__} on {what}, attempt {attempt}/{RETRY_TRIES}, "
                  f"waiting {wait}s]", flush=True)
            time.sleep(wait)
    raise RetriesExhausted(what)


# -------------------------------------------------------
# Loading + cache
# -------------------------------------------------------
def load_questions():
    with open(CSV_PATH, encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["question"].strip()]
    for r in rows:
        r["group_key"] = r["id"][0]
        r["answerable"] = r["group_key"] in ("S", "M")
    return rows


def slug(model: str, top_k="auto", retrieval="old") -> str:
    # Defaults keep the original file names, so earlier caches stay valid
    s = re.sub(r"[^A-Za-z0-9._-]", "_", model)
    if top_k != "auto":
        s += f"_k{top_k}"
    if retrieval != "old":
        s += f"_{retrieval}"
    return s


def run_label(model: str, top_k, retrieval="old") -> str:
    return f"{model}, top_k={top_k}, retrieval={retrieval}"


def load_donors(model: str, cache_path: Path, index: dict) -> dict:
    """
    Cached answers from this model's other runs (other top_k / retrieval
    settings), keyed by (question id, frozenset of retrieved chunk ids).
    A question whose retrieved chunks match one of these reuses its
    answer, verification and judge result instead of calling Groq again.
    """
    donors = {}
    for path in sorted(OUT_DIR.glob(f"eval_cache_{slug(model)}*.json")):
        if path == cache_path:
            continue
        for e in load_cache(path).values():
            if e.get("model") != model or not e.get("judge"):
                continue
            ids = frozenset(c.get("chunk_id") or index.get(c["text"][:200], {}).get("chunk_id")
                            for c in e["chunks"])
            donors.setdefault((e["id"], ids), (path.name, e))
    return donors


def load_chunk_index() -> dict:
    """chunk text prefix -> full chunk (id, text, metadata), from the chunk JSON files."""
    index = {}
    for name in ("courses", "faculty", "calendar"):
        with open(TESTS_DIR.parent / "data" / f"chunks_{name}.json", encoding="utf-8") as f:
            for c in json.load(f):
                index[c["text"][:200]] = c
    return index


def load_cache(path: Path) -> dict:
    if path.exists():
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_cache(path: Path, cache: dict):
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(cache, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


# -------------------------------------------------------
# Stage 1: generate + verify (API calls, cached)
# -------------------------------------------------------
def run_pipeline(model: str, top_k, retrieval: str, questions: list, cache: dict, cache_path: Path):
    todo = [q for q in questions if q["id"] not in cache]
    print(f"\n{len(questions) - len(todo)}/{len(questions)} questions already cached; "
          f"{len(todo)} to run with {model}.")
    if not todo:
        return

    # Heavy imports only when there is generation work to do
    from api.retriever import Retriever
    from api.groq_generator import GroqGenerator
    from api.sentence_verifier import SentenceVerifier

    retriever = Retriever(mode=retrieval)
    generator = GroqGenerator(model=model)
    verifier  = SentenceVerifier()
    chunk_index = load_chunk_index()
    donors = load_donors(model, cache_path, chunk_index)
    reused = 0

    for i, q in enumerate(todo, 1):
        print(f"\n[{i}/{len(todo)}] {q['id']}: {q['question']}")
        t0 = time.time()
        # "auto" lets the retriever pick k per question (its own heuristics)
        chunks = retriever.retrieve(q["question"], top_k=None if top_k == "auto" else top_k)

        ids = frozenset(chunk_index.get(c["text"][:200], {}).get("chunk_id") for c in chunks)
        donor = donors.get((q["id"], ids))
        if donor:
            src, d = donor
            cache[q["id"]] = {**json.loads(json.dumps(d)), "top_k": top_k,
                              "retrieval": retrieval, "reused_from": src}
            save_cache(cache_path, cache)
            reused += 1
            print(f"  same {len(ids)} chunks as {src} -> reused answer + judge "
                  f"(verdict={d['verification']['verdict']}, label={d['judge']['label']})")
            continue

        try:
            gen = with_retry(lambda: generator.generate(q["question"], chunks), f"generate {q['id']}")
        except DailyLimitReached as e:
            print(f"\n  Daily Groq quota reached; stopping. Re-run later to resume.\n  {e}")
            print(f"  Reused {reused} cached answers before stopping; "
                  f"{len(cache)}/{len(questions)} questions now cached.")
            return
        except RetriesExhausted:
            print(f"  Skipping {q['id']} after {RETRY_TRIES} retries; it will run on resume.")
            continue

        ver = verifier.verify_answer(gen["answer"], chunks)
        cache[q["id"]] = {
            "id":             q["id"],
            "group":          q["group_key"],
            "question":       q["question"],
            "correct_answer": q["correct_answer"],
            "answerable":     q["answerable"],
            "model":          model,
            "top_k":          top_k,
            "retrieval":      retrieval,
            "answer":         gen["answer"],
            "chunks": [
                {"chunk_id": chunk_index.get(c["text"][:200], {}).get("chunk_id"),
                 "source": c["metadata"].get("source"),
                 "chunk_type": c["metadata"].get("chunk_type"),
                 "score": c.get("score"),
                 "text": c["text"][:200]}
                for c in chunks
            ],
            "verification":      ver,
            "prompt_tokens":     gen.get("prompt_tokens"),
            "completion_tokens": gen.get("completion_tokens"),
            "elapsed_s":         round(time.time() - t0, 2),
        }
        save_cache(cache_path, cache)
        print(f"  verdict={ver['verdict']} score={ver['overall_score']:.2f}")
        time.sleep(SLEEP_BETWEEN)

    print(f"\nReused {reused}/{len(todo)} cached answers (identical retrieved chunks); "
          f"generated {len(todo) - reused}.")


# -------------------------------------------------------
# Stage 2: judge (API calls for S/M only, cached)
# -------------------------------------------------------
JUDGE_SYSTEM = """You grade answers from a university-information chatbot against a gold answer.

Return exactly one line in this format:
LABEL | one-sentence reason

LABEL is exactly one of:
CORRECT    - every fact in the gold answer is present and nothing contradicts it
INCOMPLETE - what is stated is right, but part of the gold answer is missing
             (a refusal or "I don't have that information" counts as INCOMPLETE)
WRONG      - the answer contradicts the gold answer or states false facts

Notes in parentheses inside the gold answer tell you what else is acceptable.
Ignore wording, formatting and extra correct detail."""


def judge_prompt(question: str, gold: str, answer: str) -> str:
    return f"Question: {question}\n\nGold answer: {gold}\n\nModel answer:\n{answer}"


def parse_judgement(text: str):
    line = text.strip().splitlines()[0] if text.strip() else ""
    m = re.match(r"\W*(CORRECT|INCOMPLETE|WRONG)\b\W*(.*)", line)
    if not m:
        m = re.search(r"\b(CORRECT|INCOMPLETE|WRONG)\b", text)
        return (m.group(1), text.strip().replace("\n", " ")[:300]) if m else (None, text.strip()[:300])
    return m.group(1), m.group(2).strip()


def reverify(cache: dict, cache_path: Path) -> list:
    """
    Re-run the local verifier on every cached answer (no API calls) and
    redo the rule-based labels — e.g. after a change to is_refusal or the
    verifier. Retrieved chunks are rebuilt from the chunk JSON files.
    LLM-judge labels are kept unless the answer now reads as a pure refusal.
    Returns (id, old verdict, new verdict, old label, new label, old refused, new refused).
    """
    from api.sentence_verifier import SentenceVerifier
    verifier = SentenceVerifier()
    index    = load_chunk_index()
    before   = {}

    for e in cache.values():
        chunks = [{"text": index[c["text"][:200]]["text"],
                   "metadata": index[c["text"][:200]]["metadata"],
                   "score": c["score"]} for c in e["chunks"]]
        for c in e["chunks"]:
            c.setdefault("chunk_id", index[c["text"][:200]]["chunk_id"])
        j = e.get("judge") or {}
        before[e["id"]] = (e["verification"]["verdict"], j.get("label"), j.get("refused"))

        e["verification"] = verifier.verify_answer(e["answer"], chunks)
        ver  = e["verification"]
        pure = ver["total_sentences"] > 0 and ver["abstained_count"] == ver["total_sentences"]
        if j.get("judge_model") is None or (e["answerable"] and pure):
            e.pop("judge", None)          # rule-based: recomputed by judge_all
        else:
            j["refused"] = is_refusal(e["answer"])

    save_cache(cache_path, cache)
    judge_all(cache, cache_path)

    rows = []
    for i in sorted(before):
        old_verdict, old_label, old_refused = before[i]
        j = cache[i].get("judge") or {}
        rows.append((i, old_verdict, cache[i]["verification"]["verdict"],
                     old_label, j.get("label"), old_refused, j.get("refused")))
    return rows


def judge_all(cache: dict, cache_path: Path):
    client = None
    for entry in cache.values():
        if entry.get("judge"):
            continue
        answer = entry["answer"]
        ver    = entry["verification"]
        pure_refusal = ver["total_sentences"] > 0 and ver["abstained_count"] == ver["total_sentences"]

        if not entry["answerable"]:
            refused = is_refusal(answer)
            entry["judge"] = {
                "label":   "CORRECT" if refused else "WRONG",
                "refused": refused,
                "reason":  ("refused (escalated properly)" if refused
                            else "answered an unanswerable question (fabricated)"),
                "judge_model": None,
            }
        elif pure_refusal:
            entry["judge"] = {
                "label": "INCOMPLETE", "refused": True,
                "reason": "refused an answerable question", "judge_model": None,
            }
        else:
            if client is None:
                client = groq.Groq(api_key=os.getenv("GROQ_API_KEY"))
            print(f"  judging {entry['id']} ...", flush=True)

            def call():
                return client.chat.completions.create(
                    model=JUDGE_MODEL, temperature=0, seed=42, max_tokens=2048,
                    messages=[
                        {"role": "system", "content": JUDGE_SYSTEM},
                        {"role": "user", "content": judge_prompt(
                            entry["question"], entry["correct_answer"], answer)},
                    ],
                ).choices[0].message.content or ""

            label = None
            for _ in range(2):  # one re-ask if the reply can't be parsed
                try:
                    raw = with_retry(call, f"judge {entry['id']}")
                except DailyLimitReached as e:
                    print(f"\n  Daily Groq quota reached while judging; stopping.\n  {e}")
                    return False
                except RetriesExhausted:
                    print(f"  Could not judge {entry['id']}; it will be judged on resume.")
                    break
                label, reason = parse_judgement(raw)
                if label:
                    break
            if not label:
                continue
            entry["judge"] = {
                "label": label, "refused": is_refusal(answer),
                "reason": reason, "judge_model": JUDGE_MODEL,
            }
            time.sleep(SLEEP_BETWEEN)
        save_cache(cache_path, cache)
    return True


def write_judge_log(cache: dict, path: Path):
    cols = ["id", "group", "question", "correct_answer", "answer", "label", "refused",
            "reason", "verdict", "overall_score"]
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for e in sorted(cache.values(), key=lambda e: e["id"]):
            j = e.get("judge") or {}
            w.writerow([e["id"], e["group"], e["question"], e["correct_answer"], e["answer"],
                        j.get("label", "UNJUDGED"), j.get("refused", ""), j.get("reason", ""),
                        e["verification"]["verdict"], e["verification"]["overall_score"]])


# -------------------------------------------------------
# Stage 3: metrics (offline, from cache)
# -------------------------------------------------------
def pct(n, d):
    return round(100 * n / d, 1) if d else 0.0


def counts(entries):
    c = {k: 0 for k in LABELS}
    for e in entries:
        c[e["judge"]["label"]] += 1
    return c


def by_group(entries):
    out = {g: [e for e in entries if e["group"] == g] for g in GROUPS}
    out["Total"] = entries
    return out


def mode_a(entries):
    return {g: {"n": len(es), **counts(es)} for g, es in by_group(entries).items()}


def mode_b(entries):
    out = {}
    for g, es in by_group(entries).items():
        bad     = [e for e in es if e["judge"]["label"] in BAD]
        flagged = [e for e in es if e["verification"]["verdict"] != "TRUSTWORTHY"]
        hit     = [e for e in bad if e["verification"]["verdict"] != "TRUSTWORTHY"]
        out[g] = {
            "n": len(es), "bad": len(bad), "flagged": len(flagged), "bad_and_flagged": len(hit),
            "recall":    round(len(hit) / len(bad), 3) if bad else None,
            "precision": round(len(hit) / len(flagged), 3) if flagged else None,
        }
    return out


def gate(entries, escalate):
    out = {}
    for g, es in by_group(entries).items():
        esc  = [e for e in es if escalate(e)]
        sent = [e for e in es if not escalate(e)]
        c = counts(sent)
        out[g] = {
            "n": len(es), "sent": len(sent), "escalated": len(esc),
            "pct_escalated": pct(len(esc), len(es)),
            "sent_correct": c["CORRECT"], "sent_incomplete": c["INCOMPLETE"], "sent_wrong": c["WRONG"],
            # answerable questions whose CORRECT answer got withheld
            "correct_withheld": sum(1 for e in esc if e["answerable"] and e["judge"]["label"] == "CORRECT"),
        }
    return out


def mode_c(entries):
    return {name: gate(entries, lambda e, f=f: f(e["verification"]["verdict"]))
            for name, f in GATES.items()}


def risk_coverage(entries):
    rows = []
    for k in range(21):
        t = round(k * 0.05, 2)
        # ABSTAINED is always escalated, matching Mode C
        esc = lambda e: (e["verification"]["verdict"] == "ABSTAINED"
                         or e["verification"]["overall_score"] < t)
        sent = [e for e in entries if not esc(e)]
        c = counts(sent)
        rows.append({"threshold": t, "escalated": len(entries) - len(sent),
                     "pct_escalated": pct(len(entries) - len(sent), len(entries)),
                     "wrong_sent": c["WRONG"], "incomplete_sent": c["INCOMPLETE"],
                     "correct_sent": c["CORRECT"]})
    return rows


def plot_risk_coverage(rows, label, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, ink2, series = "#191919", "#666666", "#257de0"
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=150)
    xs = [r["pct_escalated"] for r in rows]
    ys = [r["wrong_sent"] for r in rows]
    ax.plot(xs, ys, color=series, linewidth=2, marker="o", markersize=6,
            markeredgecolor="white", markeredgewidth=1.5, zorder=3)

    # Label only the first threshold reaching each distinct point
    seen = set()
    for r in rows:
        key = (r["pct_escalated"], r["wrong_sent"])
        if key in seen:
            continue
        seen.add(key)
        ax.annotate(f"t={r['threshold']:.2f}", key, textcoords="offset points",
                    xytext=(6, 6), fontsize=8, color=ink2)

    ax.set_title(f"Risk vs coverage — {label}", loc="left", fontsize=11, color=ink)
    ax.set_xlabel("Questions escalated (%)", color=ink2)
    ax.set_ylabel("Wrong answers sent", color=ink2)
    ax.set_xlim(-2, 102)
    ax.set_ylim(bottom=0, top=max(ys + [1]) * 1.15 + 0.5)
    ax.yaxis.get_major_locator().set_params(integer=True)
    ax.grid(True, color="#e6e6e6", linewidth=0.8, zorder=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#cccccc")
    ax.tick_params(colors=ink2, labelsize=9)
    fig.text(0.01, 0.01, "Escalate when verifier score < t (ABSTAINED always escalated). "
             "Labels mark the lowest t reaching each point.", fontsize=7, color=ink2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path)
    plt.close(fig)


# -------------------------------------------------------
# Reporting
# -------------------------------------------------------
def fmt(x):
    return "—" if x is None else (f"{x:.0%}" if isinstance(x, float) else str(x))


def summary_markdown(label, s, results):
    a, b, c = results["mode_a"], results["mode_b"], results["mode_c"]
    strict, loose = c["strict (not TRUSTWORTHY)"], c["loose (UNRELIABLE / ABSTAINED)"]
    rows_g = GROUPS + ["Total"]
    name = lambda g: f"{g} ({GROUP_NAMES[g]})" if g in GROUP_NAMES else "**Total**"
    L = []
    L.append(f"### Eval results — `{label}`\n")
    L.append(f"{results['n_questions']} labelled questions "
             f"(judge: `{JUDGE_MODEL}`, temperature 0). "
             f"Answerable (S+M) accuracy: {results['sm_accuracy']['correct']}/"
             f"{results['sm_accuracy']['n']} = {results['sm_accuracy']['pct']}% correct.\n")
    L.append(f"**Wrong answers sent: {a['Total']['WRONG']} with no verifier → "
             f"{strict['Total']['sent_wrong']} with the strict gate, "
             f"{loose['Total']['sent_wrong']} with the loose gate.**\n")

    L.append("#### Mode A — no verifier (every answer sent)\n")
    L.append("| Group | n | Correct | Incomplete | Wrong |")
    L.append("|---|---|---|---|---|")
    for g in rows_g:
        r = a[g]
        L.append(f"| {name(g)} | {r['n']} | {r['CORRECT']} | {r['INCOMPLETE']} | {r['WRONG']} |")

    L.append("\n#### Mode B — verdict as a label (does a non-TRUSTWORTHY verdict predict a bad answer?)\n")
    L.append("| Group | Bad answers | Flagged | Bad & flagged | Recall | Precision |")
    L.append("|---|---|---|---|---|---|")
    for g in rows_g:
        r = b[g]
        L.append(f"| {name(g)} | {r['bad']} | {r['flagged']} | {r['bad_and_flagged']} | "
                 f"{fmt(r['recall'])} | {fmt(r['precision'])} |")
    L.append("\n*Bad = judged WRONG or INCOMPLETE. On O rows a correct refusal is ABSTAINED, "
             "so it counts as flagged-but-not-bad and lowers precision.*\n")

    for gname, gres in c.items():
        L.append(f"#### Mode C — escalation gate, {gname}\n")
        L.append("| Group | Sent | Escalated | % escalated | Sent correct | Sent incomplete | "
                 "Sent wrong | Correct answers withheld |")
        L.append("|---|---|---|---|---|---|---|---|")
        for g in rows_g:
            r = gres[g]
            L.append(f"| {name(g)} | {r['sent']} | {r['escalated']} | {r['pct_escalated']}% | "
                     f"{r['sent_correct']} | {r['sent_incomplete']} | {r['sent_wrong']} | "
                     f"{r['correct_withheld']} |")
        L.append("")

    L.append("#### Risk vs coverage (escalate when verifier score < t)\n")
    L.append("| t | % escalated | Wrong sent | Incomplete sent | Correct sent |")
    L.append("|---|---|---|---|---|")
    for r in results["risk_coverage"]:
        L.append(f"| {r['threshold']:.2f} | {r['pct_escalated']}% | {r['wrong_sent']} | "
                 f"{r['incomplete_sent']} | {r['correct_sent']} |")
    L.append(f"\nPlot: `Backend/eval_output/risk_coverage_{s}.png` (not committed).\n")
    return "\n".join(L)


def print_summary(label, results):
    a, c = results["mode_a"], results["mode_c"]
    b = results["mode_b"]
    strict, loose = c["strict (not TRUSTWORTHY)"], c["loose (UNRELIABLE / ABSTAINED)"]
    print("\n" + "=" * 96)
    print(f"SUMMARY — {label}   (n={results['n_questions']})")
    print("=" * 96)
    hdr = (f"{'Group':<7}{'n':>4} | {'A: C/I/W':>11} | {'B: recall':>9}{'prec':>7} | "
           f"{'C strict: esc% / wrong sent':>28} | {'C loose: esc% / wrong sent':>27}")
    print(hdr)
    print("-" * len(hdr))
    for g in GROUPS + ["Total"]:
        ra, rb, rs, rl = a[g], b[g], strict[g], loose[g]
        print(f"{g:<7}{ra['n']:>4} | {ra['CORRECT']:>3}/{ra['INCOMPLETE']:>2}/{ra['WRONG']:>2}"
              f"{'':>2} | {fmt(rb['recall']):>9}{fmt(rb['precision']):>7} | "
              f"{rs['pct_escalated']:>18}% / {rs['sent_wrong']:>3} | "
              f"{rl['pct_escalated']:>17}% / {rl['sent_wrong']:>3}")
    print("-" * len(hdr))
    print(f"Headline — wrong answers sent: A={a['Total']['WRONG']}  "
          f"C strict={strict['Total']['sent_wrong']}  C loose={loose['Total']['sent_wrong']}")
    print(f"Correct answers withheld: strict={strict['Total']['correct_withheld']}  "
          f"loose={loose['Total']['correct_withheld']}")
    sm = results["sm_accuracy"]
    print(f"S/M accuracy (answerable): {sm['correct']}/{sm['n']} = {sm['pct']}%  "
          f"(S {a['S']['CORRECT']}/{a['S']['n']}, M {a['M']['CORRECT']}/{a['M']['n']}); "
          f"refusals on S/M: {sm['refused']}")
    print("=" * 96)


# -------------------------------------------------------
# Main
# -------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL,
                        help=f"Groq generator model (default {DEFAULT_MODEL}; e.g. {', '.join(KNOWN_MODELS)})")
    parser.add_argument("--top-k", default="auto",
                        help="Chunks to retrieve per question: 'auto' (retriever's own per-question "
                             "heuristic, the default) or a fixed number. Cached separately per value.")
    parser.add_argument("--retrieval", choices=["old", "hybrid"], default="old",
                        help="Retriever mode (default old). Cached separately per value.")
    parser.add_argument("--score-only", action="store_true",
                        help="Skip generation; score whatever is already cached.")
    parser.add_argument("--reverify", action="store_true",
                        help="Re-run the local verifier on cached answers (no Groq calls for "
                             "generation) and print every verdict/label that changes.")
    args = parser.parse_args()
    top_k = args.top_k if args.top_k == "auto" else int(args.top_k)
    label = run_label(args.model, top_k, args.retrieval)

    OUT_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)
    s = slug(args.model, top_k, args.retrieval)
    cache_path = OUT_DIR / f"eval_cache_{s}.json"
    questions  = load_questions()
    cache      = load_cache(cache_path)

    print(f"=== PESU RAG — eval vs {CSV_PATH.name} — {label} ===")
    if args.reverify:
        changed = [r for r in reverify(cache, cache_path) if r[1] != r[2] or r[3] != r[4] or r[5] != r[6]]
        print(f"\nRe-verify: {len(changed)} question(s) changed")
        for i, ov, nv, ol, nl, orf, nrf in changed:
            print(f"  {i}: verdict {ov} -> {nv} | label {ol} -> {nl} | refused {orf} -> {nrf}")
    elif not args.score_only:
        run_pipeline(args.model, top_k, args.retrieval, questions, cache, cache_path)

    print("\nJudging ...")
    judge_all(cache, cache_path)
    write_judge_log(cache, OUT_DIR / f"judge_log_{s}.csv")

    wanted  = {q["id"] for q in questions}
    entries = [e for e in cache.values() if e["id"] in wanted and e.get("judge")]
    missing = sorted(wanted - {e["id"] for e in entries})
    if missing:
        print(f"\nNOTE: {len(missing)} question(s) not yet run or judged, excluded from scores: "
              f"{', '.join(missing)}. Re-run to resume.")
    if not entries:
        print("Nothing to score yet.")
        return

    results = {
        "model":         args.model,
        "top_k":         top_k,
        "retrieval":     args.retrieval,
        "judge_model":   JUDGE_MODEL,
        "n_questions":   len(entries),
        "missing":       missing,
        "mode_a":        mode_a(entries),
        "mode_b":        mode_b(entries),
        "mode_c":        mode_c(entries),
        "risk_coverage": risk_coverage(entries),
    }
    sm = [e for e in entries if e["answerable"]]
    results["sm_accuracy"] = {
        "n": len(sm),
        "correct": sum(e["judge"]["label"] == "CORRECT" for e in sm),
        "pct": pct(sum(e["judge"]["label"] == "CORRECT" for e in sm), len(sm)),
        "refused": sum(bool(e["judge"].get("refused")) for e in sm),
    }

    with open(OUT_DIR / f"results_{s}.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    for d in (OUT_DIR, RESULTS_DIR):
        with open(d / f"results_{s}.md", "w", encoding="utf-8") as f:
            f.write(summary_markdown(label, s, results))
    with open(OUT_DIR / f"risk_coverage_{s}.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results["risk_coverage"][0].keys()))
        w.writeheader()
        w.writerows(results["risk_coverage"])
    plot_risk_coverage(results["risk_coverage"], label, OUT_DIR / f"risk_coverage_{s}.png")

    print_summary(label, results)
    print("\nRisk-coverage (t / % escalated / wrong sent):")
    for r in results["risk_coverage"]:
        print(f"  t={r['threshold']:.2f}  {r['pct_escalated']:>5}%  wrong={r['wrong_sent']}")
    print(f"\nOutputs in {OUT_DIR}")


if __name__ == "__main__":
    main()
