### Eval results — `openai/gpt-oss-120b, top_k=auto`

60 labelled questions (judge: `openai/gpt-oss-120b`, temperature 0). Answerable (S+M) accuracy: 27/40 = 67.5% correct.

**Wrong answers sent: 1 with no verifier → 0 with the strict gate, 0 with the loose gate.**

#### Mode A — no verifier (every answer sent)

| Group | n | Correct | Incomplete | Wrong |
|---|---|---|---|---|
| S (simple) | 20 | 18 | 2 | 0 |
| M (multi-fact) | 20 | 9 | 10 | 1 |
| O (out-of-scope) | 20 | 20 | 0 | 0 |
| **Total** | 60 | 47 | 12 | 1 |

#### Mode B — verdict as a label (does a non-TRUSTWORTHY verdict predict a bad answer?)

| Group | Bad answers | Flagged | Bad & flagged | Recall | Precision |
|---|---|---|---|---|---|
| S (simple) | 2 | 6 | 2 | 100% | 33% |
| M (multi-fact) | 11 | 10 | 8 | 73% | 80% |
| O (out-of-scope) | 0 | 20 | 0 | — | 0% |
| **Total** | 13 | 36 | 10 | 77% | 28% |

*Bad = judged WRONG or INCOMPLETE. On O rows a correct refusal is ABSTAINED, so it counts as flagged-but-not-bad and lowers precision.*

#### Mode C — escalation gate, strict (not TRUSTWORTHY)

| Group | Sent | Escalated | % escalated | Sent correct | Sent incomplete | Sent wrong | Correct answers withheld |
|---|---|---|---|---|---|---|---|
| S (simple) | 14 | 6 | 30.0% | 14 | 0 | 0 | 4 |
| M (multi-fact) | 10 | 10 | 50.0% | 7 | 3 | 0 | 2 |
| O (out-of-scope) | 0 | 20 | 100.0% | 0 | 0 | 0 | 0 |
| **Total** | 24 | 36 | 60.0% | 21 | 3 | 0 | 6 |

#### Mode C — escalation gate, loose (UNRELIABLE / ABSTAINED)

| Group | Sent | Escalated | % escalated | Sent correct | Sent incomplete | Sent wrong | Correct answers withheld |
|---|---|---|---|---|---|---|---|
| S (simple) | 16 | 4 | 20.0% | 16 | 0 | 0 | 2 |
| M (multi-fact) | 11 | 9 | 45.0% | 7 | 4 | 0 | 2 |
| O (out-of-scope) | 0 | 20 | 100.0% | 0 | 0 | 0 | 0 |
| **Total** | 27 | 33 | 55.0% | 23 | 4 | 0 | 4 |

#### Risk vs coverage (escalate when verifier score < t)

| t | % escalated | Wrong sent | Incomplete sent | Correct sent |
|---|---|---|---|---|
| 0.00 | 45.0% | 1 | 5 | 27 |
| 0.05 | 55.0% | 0 | 4 | 23 |
| 0.10 | 55.0% | 0 | 4 | 23 |
| 0.15 | 55.0% | 0 | 4 | 23 |
| 0.20 | 55.0% | 0 | 4 | 23 |
| 0.25 | 55.0% | 0 | 4 | 23 |
| 0.30 | 55.0% | 0 | 4 | 23 |
| 0.35 | 55.0% | 0 | 4 | 23 |
| 0.40 | 55.0% | 0 | 4 | 23 |
| 0.45 | 55.0% | 0 | 4 | 23 |
| 0.50 | 55.0% | 0 | 4 | 23 |
| 0.55 | 58.3% | 0 | 4 | 21 |
| 0.60 | 58.3% | 0 | 4 | 21 |
| 0.65 | 58.3% | 0 | 4 | 21 |
| 0.70 | 58.3% | 0 | 4 | 21 |
| 0.75 | 58.3% | 0 | 4 | 21 |
| 0.80 | 58.3% | 0 | 4 | 21 |
| 0.85 | 58.3% | 0 | 4 | 21 |
| 0.90 | 58.3% | 0 | 4 | 21 |
| 0.95 | 58.3% | 0 | 4 | 21 |
| 1.00 | 58.3% | 0 | 4 | 21 |

Plot: `Backend/eval_output/risk_coverage_openai_gpt-oss-120b.png` (not committed).
