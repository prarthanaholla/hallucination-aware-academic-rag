# Hallucination-Aware Academic RAG Chatbot

A question-answering chatbot over PES University CSE data (course syllabi, faculty profiles, academic calendar). Every answer is checked sentence by sentence against the retrieved source text, and answers that can't be backed by the data are flagged or withheld instead of being shown as fact.

This project is mainly about **measuring** a RAG system honestly: a hand-labeled test set, two generator models, and an error analysis that found where the system actually fails.

## The problem

A student asking "Which semester 5 electives use MATLAB?" or "When is ISA 2?" needs a correct answer or a clear "I don't know". A plain RAG chatbot can state wrong dates, credits or names with full confidence. This project adds a verification step and an evaluation harness to see how often that happens and what the verifier can and can't catch.

## How it works

```
question
   |
Retriever (ChromaDB, all-MiniLM-L6-v2, 384-dim, cosine)      ~540 chunks
   |   optional hybrid mode: BM25 + dense (reciprocal rank fusion),
   |   semester metadata filter, wider faculty-topic search
   v
Generator (Groq: openai/gpt-oss-120b, temperature 0, seed 42)
   v
Sentence verifier
   - splits the answer into sentences and clauses
   - scores each claim against the retrieved chunks with an NLI cross-encoder
     (cross-encoder/nli-deberta-v3-base)
   - labels: VERIFIED (>= 0.7), PARTIAL (>= 0.4), HALLUCINATED, ABSTAINED
   - overall verdict: TRUSTWORTHY / MIXED / UNRELIABLE / ABSTAINED
   v
Response builder (returns the answer with per-sentence labels and the verdict;
withholding is simulated in the evaluation harness, Mode C below)
```

Data: three chunk files (courses 339, faculty 135, calendar 68) embedded into one ChromaDB collection.

## How it is evaluated

`Backend/tests/labeled_questions.csv` has 60 hand-written questions, each checked against the data:

| Group | n | What it tests |
|---|---|---|
| S | 20 | Simple, one fact from one chunk |
| M | 20 | Multi-fact: lists, counts, date arithmetic, combining chunks |
| O | 20 | Out of scope: the data does not contain the answer, so the system should escalate |

`Backend/tests/eval_harness.py` generates an answer for every question, runs the verifier, and scores each answer with an LLM judge as CORRECT, INCOMPLETE or WRONG (out-of-scope questions are scored by refusal detection). It then computes three modes from the cached results:

- **A: no verifier.** Every answer is sent.
- **B: labels only.** Every answer is sent with its verdict. We measure how well the verdict predicts bad answers.
- **C: escalation gate.** Answers that are not TRUSTWORTHY are withheld (strict gate), or only UNRELIABLE/ABSTAINED are withheld (loose gate).

## Results

### Two generators, original retriever

| Model | S (C/I/W) | M (C/I/W) | O (correct refusals) | Answerable accuracy (S+M) | Wrong answers sent: no verifier -> gate |
|---|---|---|---|---|---|
| gpt-oss-120b | 18/2/0 | 9/10/1 | 20/20 | 27/40 (67.5%) | 1 -> 0 |
| gpt-oss-20b | 18/2/0 | 6/11/3 | 20/20 | 24/40 (60%) | 3 -> 1 |

C/I/W = correct / incomplete / wrong. The strict gate withheld 6 correct answers on 120b and 3 on 20b.

### What the numbers say

1. **The verifier catches wrong content, but the sample is small.** It flagged 3 of the 4 wrong answers across the two models. It missed one wrong date-difference answer ("55 days" instead of 56), because both dates in the sentence were real and only the subtraction was wrong. With 60 questions, the 1 -> 0 and 3 -> 1 differences are suggestive, not conclusive.
2. **The verifier cannot see missing information.** An answer that is accurate but incomplete (for example, 2 of 6 faculty names) is judged TRUSTWORTHY, because every claim in it is supported.
3. **The out-of-scope result is the generator's, not the verifier's.** Both models refused all 20 out-of-scope questions on their own, so that group did not test the verifier.
4. **The main failure is retrieval.** Only 9/20 multi-fact questions were answered correctly by the stronger model. Retrieving more chunks did not help (26/40 at fixed k=8). Inspecting the retrieved chunks showed three separate causes:
   - faculty-topic questions were routed only to partial domain-summary chunks, so the full faculty list was unreachable;
   - "semester 5" in a question was not used as a filter, so similar courses from other semesters outranked the right ones;
   - tool names (such as Wireshark or MATLAB) were matched by meaning rather than exact words.

### Retrieval fix: hybrid mode

Hybrid mode adds a semester metadata filter, BM25 combined with dense search by reciprocal rank fusion, and faculty-topic search over all faculty chunks. Without any change to the embeddings, the fraction of gold chunks retrieved improved on 7 of the 22 questions that have labeled gold chunks, and got worse on none:

| Question | Gold chunks retrieved: original -> hybrid |
|---|---|
| Faculty with Cloud + IoT expertise | 0/6 -> 4/6 |
| Semester 5 core courses that use Python | 0/1 -> 1/1 |
| Semester 5 electives that use MATLAB | 1/2 -> 2/2 |
| Semester 6 electives worth 5 credits | 0/1 -> 1/1 |
| Total credits of semester 5 core courses | 2/3 -> 3/3 |

End-to-end answer accuracy with hybrid retrieval (gpt-oss-120b):

| Retriever | S (C/I/W) | M (C/I/W) | O (correct refusals) | Answerable accuracy | Refusals on answerable | Wrong sent: none -> gate | Correct answers withheld (strict/loose) |
|---|---|---|---|---|---|---|---|
| original | 18/2/0 | 9/10/1 | 20/20 | 27/40 (67.5%) | 8 | 1 -> 0 | 6 / 4 |
| hybrid | 19/0/1 | 14/6/0 | 20/20 | 33/40 (82.5%) | 2 | 1 -> 0 | 11 / 8 |

Hybrid retrieval raised accuracy on answerable questions from 27/40 to 33/40 (S 19/20, M 14/20) and cut refusals on answerable questions from 8 to 2. Seven answers improved (M02, M06, M09, M11, M13, M17, S08) and two got worse: S16 went from a refusal to a wrong answer ('20 weeks', caught by the verifier) and M15 dropped from correct to incomplete. These fixes were designed after error analysis on this same 60-question set, so the improvement is likely optimistic for unseen questions.

## Bugs found and fixed along the way

- A correct answer was marked HALLUCINATED because the lexical-overlap check compared against a single chunk instead of every retrieved chunk. It is now checked against all chunks.
- A list ending in ", and 30 April 2026" was split into a fragment with no verb, which was then judged on its own. Clauses without a verb are now merged back into the previous clause.
- Refusal detection missed curly apostrophes ("don’t"). Quotes are now normalized.

## Limitations

- **Small, self-labeled test set.** 60 questions written by one person from one dataset. Results will not necessarily carry over to other data.
- **LLM judge.** Correctness is judged by gpt-oss-120b, the same model family as one of the generators. Every judgement is saved to a log and was spot-checked, but it is not independent.
- **Verifier scope.** It checks that claims are supported by the retrieved text. It does not check completeness, it can miss wrong arithmetic, and it sometimes marks correct calculated answers (counts, date differences) as UNRELIABLE because no single chunk states the result.
- **Near-binary scores.** Overall verifier scores are almost always 0 or 1, so a risk-coverage curve over score thresholds has only two points and is not reported.
- **Data quality.** The faculty domain-summary chunks are not always consistent with the individual profile chunks, which limits any faculty-list answer.
- **Remaining retrieval gaps.** Some gold chunks are still missed (for example, one of four courses for a tool-name question), and no rule was added for individual questions, to avoid overfitting the test set.
- **Gate cost with hybrid retrieval.** With hybrid retrieval the strict gate withholds 11 correct answers (up from 6), because correct counts and totals are marked UNRELIABLE when no single chunk states the result. Verifier precision fell from 28% to 11%.
- **Remaining failures.** M05 (4 of 6 faculty), M14 (3 of 4 courses), M20 (faculty half), M08 (still refuses). One gold-label note: the data has no name for the 14 April holiday in the holiday-list chunk (M10 is scored strictly).
- **Rate limits.** The free Groq tier limits requests per day, so a full evaluation run can take more than one day. The harness caches results and resumes.

## Run it

```bash
pip install -r requirements.txt

# all commands below run from Backend/ (paths in the code are relative to it)
cd Backend

# build the vector store from data/chunks_*.json into data/chromadb
python ingestion/embed_and_store.py

# set your Groq API key: export GROQ_API_KEY=... or put it in Backend/.env
# (see .env.example; read in api/groq_generator.py)

# evaluate (results are cached; reruns resume)
PYTHONPATH=. python tests/eval_harness.py                       # gpt-oss-120b, original retriever
PYTHONPATH=. python tests/eval_harness.py --model openai/gpt-oss-20b
PYTHONPATH=. python tests/eval_harness.py --retrieval hybrid
```

Result tables are written to `Backend/tests/results/`.

## Repository layout

```
Backend/
  api/          retriever, generator, sentence verifier, response builder, FastAPI app (main.py)
  ingestion/    PDF extraction, chunking, embed_and_store.py
  data/         source PDFs, extracted JSON and chunk files
                (data/chromadb/ is built locally by embed_and_store.py, not committed)
  tests/        labeled_questions.csv, eval_harness.py, results/
frontend/       React + Vite chat UI
```
