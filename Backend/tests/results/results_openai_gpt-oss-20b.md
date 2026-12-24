### Eval results — `openai/gpt-oss-20b, top_k=auto`

60 labelled questions (judge: `openai/gpt-oss-120b`, temperature 0). Answerable (S+M) accuracy: 24/40 = 60.0% correct.

**Wrong answers sent: 3 with no verifier → 1 with the strict gate, 1 with the loose gate.**

#### Mode A — no verifier (every answer sent)

| Group | n | Correct | Incomplete | Wrong |
|---|---|---|---|---|
| S (simple) | 20 | 18 | 2 | 0 |
| M (multi-fact) | 20 | 6 | 11 | 3 |
| O (out-of-scope) | 20 | 20 | 0 | 0 |
| **Total** | 60 | 44 | 13 | 3 |

#### Mode B — verdict as a label (does a non-TRUSTWORTHY verdict predict a bad answer?)

| Group | Bad answers | Flagged | Bad & flagged | Recall | Precision |
|---|---|---|---|---|---|
| S (simple) | 2 | 5 | 2 | 100% | 40% |
| M (multi-fact) | 14 | 11 | 11 | 79% | 100% |
| O (out-of-scope) | 0 | 20 | 0 | — | 0% |
| **Total** | 16 | 36 | 13 | 81% | 36% |

*Bad = judged WRONG or INCOMPLETE. On O rows a correct refusal is ABSTAINED, so it counts as flagged-but-not-bad and lowers precision.*

#### Mode C — escalation gate, strict (not TRUSTWORTHY)

| Group | Sent | Escalated | % escalated | Sent correct | Sent incomplete | Sent wrong | Correct answers withheld |
|---|---|---|---|---|---|---|---|
| S (simple) | 15 | 5 | 25.0% | 15 | 0 | 0 | 3 |
| M (multi-fact) | 9 | 11 | 55.0% | 6 | 2 | 1 | 0 |
| O (out-of-scope) | 0 | 20 | 100.0% | 0 | 0 | 0 | 0 |
| **Total** | 24 | 36 | 60.0% | 21 | 2 | 1 | 3 |

#### Mode C — escalation gate, loose (UNRELIABLE / ABSTAINED)

| Group | Sent | Escalated | % escalated | Sent correct | Sent incomplete | Sent wrong | Correct answers withheld |
|---|---|---|---|---|---|---|---|
| S (simple) | 15 | 5 | 25.0% | 15 | 0 | 0 | 3 |
| M (multi-fact) | 9 | 11 | 55.0% | 6 | 2 | 1 | 0 |
| O (out-of-scope) | 0 | 20 | 100.0% | 0 | 0 | 0 | 0 |
| **Total** | 24 | 36 | 60.0% | 21 | 2 | 1 | 3 |

#### Risk vs coverage (escalate when verifier score < t)

| t | % escalated | Wrong sent | Incomplete sent | Correct sent |
|---|---|---|---|---|
| 0.00 | 46.7% | 3 | 5 | 24 |
| 0.05 | 60.0% | 1 | 2 | 21 |
| 0.10 | 60.0% | 1 | 2 | 21 |
| 0.15 | 60.0% | 1 | 2 | 21 |
| 0.20 | 60.0% | 1 | 2 | 21 |
| 0.25 | 60.0% | 1 | 2 | 21 |
| 0.30 | 60.0% | 1 | 2 | 21 |
| 0.35 | 60.0% | 1 | 2 | 21 |
| 0.40 | 60.0% | 1 | 2 | 21 |
| 0.45 | 60.0% | 1 | 2 | 21 |
| 0.50 | 60.0% | 1 | 2 | 21 |
| 0.55 | 60.0% | 1 | 2 | 21 |
| 0.60 | 60.0% | 1 | 2 | 21 |
| 0.65 | 60.0% | 1 | 2 | 21 |
| 0.70 | 60.0% | 1 | 2 | 21 |
| 0.75 | 60.0% | 1 | 2 | 21 |
| 0.80 | 60.0% | 1 | 2 | 21 |
| 0.85 | 60.0% | 1 | 2 | 21 |
| 0.90 | 60.0% | 1 | 2 | 21 |
| 0.95 | 60.0% | 1 | 2 | 21 |
| 1.00 | 60.0% | 1 | 2 | 21 |

Plot: `Backend/eval_output/risk_coverage_openai_gpt-oss-20b.png` (not committed).
