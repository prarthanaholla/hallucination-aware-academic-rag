### Eval results — `openai/gpt-oss-120b, top_k=auto, retrieval=hybrid`

60 labelled questions (judge: `openai/gpt-oss-120b`, temperature 0). Answerable (S+M) accuracy: 33/40 = 82.5% correct.

**Wrong answers sent: 1 with no verifier → 0 with the strict gate, 0 with the loose gate.**

#### Mode A — no verifier (every answer sent)

| Group | n | Correct | Incomplete | Wrong |
|---|---|---|---|---|
| S (simple) | 20 | 19 | 0 | 1 |
| M (multi-fact) | 20 | 14 | 6 | 0 |
| O (out-of-scope) | 20 | 20 | 0 | 0 |
| **Total** | 60 | 53 | 6 | 1 |

#### Mode B — verdict as a label (does a non-TRUSTWORTHY verdict predict a bad answer?)

| Group | Bad answers | Flagged | Bad & flagged | Recall | Precision |
|---|---|---|---|---|---|
| S (simple) | 1 | 6 | 1 | 100% | 17% |
| M (multi-fact) | 6 | 9 | 3 | 50% | 33% |
| O (out-of-scope) | 0 | 20 | 0 | — | 0% |
| **Total** | 7 | 35 | 4 | 57% | 11% |

*Bad = judged WRONG or INCOMPLETE. On O rows a correct refusal is ABSTAINED, so it counts as flagged-but-not-bad and lowers precision.*

#### Mode C — escalation gate, strict (not TRUSTWORTHY)

| Group | Sent | Escalated | % escalated | Sent correct | Sent incomplete | Sent wrong | Correct answers withheld |
|---|---|---|---|---|---|---|---|
| S (simple) | 14 | 6 | 30.0% | 14 | 0 | 0 | 5 |
| M (multi-fact) | 11 | 9 | 45.0% | 8 | 3 | 0 | 6 |
| O (out-of-scope) | 0 | 20 | 100.0% | 0 | 0 | 0 | 0 |
| **Total** | 25 | 35 | 58.3% | 22 | 3 | 0 | 11 |

#### Mode C — escalation gate, loose (UNRELIABLE / ABSTAINED)

| Group | Sent | Escalated | % escalated | Sent correct | Sent incomplete | Sent wrong | Correct answers withheld |
|---|---|---|---|---|---|---|---|
| S (simple) | 17 | 3 | 15.0% | 17 | 0 | 0 | 2 |
| M (multi-fact) | 12 | 8 | 40.0% | 8 | 4 | 0 | 6 |
| O (out-of-scope) | 0 | 20 | 100.0% | 0 | 0 | 0 | 0 |
| **Total** | 29 | 31 | 51.7% | 25 | 4 | 0 | 8 |

#### Risk vs coverage (escalate when verifier score < t)

| t | % escalated | Wrong sent | Incomplete sent | Correct sent |
|---|---|---|---|---|
| 0.00 | 35.0% | 1 | 5 | 33 |
| 0.05 | 51.7% | 0 | 4 | 25 |
| 0.10 | 51.7% | 0 | 4 | 25 |
| 0.15 | 51.7% | 0 | 4 | 25 |
| 0.20 | 51.7% | 0 | 4 | 25 |
| 0.25 | 51.7% | 0 | 4 | 25 |
| 0.30 | 51.7% | 0 | 4 | 25 |
| 0.35 | 51.7% | 0 | 4 | 25 |
| 0.40 | 51.7% | 0 | 4 | 25 |
| 0.45 | 51.7% | 0 | 4 | 25 |
| 0.50 | 51.7% | 0 | 4 | 25 |
| 0.55 | 56.7% | 0 | 4 | 22 |
| 0.60 | 56.7% | 0 | 4 | 22 |
| 0.65 | 56.7% | 0 | 4 | 22 |
| 0.70 | 56.7% | 0 | 4 | 22 |
| 0.75 | 56.7% | 0 | 4 | 22 |
| 0.80 | 56.7% | 0 | 4 | 22 |
| 0.85 | 56.7% | 0 | 4 | 22 |
| 0.90 | 56.7% | 0 | 4 | 22 |
| 0.95 | 56.7% | 0 | 4 | 22 |
| 1.00 | 56.7% | 0 | 4 | 22 |

Plot: `Backend/eval_output/risk_coverage_openai_gpt-oss-120b_hybrid.png` (not committed).
