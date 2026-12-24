### Eval results — `openai/gpt-oss-120b, top_k=8`

60 labelled questions (judge: `openai/gpt-oss-120b`, temperature 0). Answerable (S+M) accuracy: 26/40 = 65.0% correct.

**Wrong answers sent: 2 with no verifier → 0 with the strict gate, 1 with the loose gate.**

#### Mode A — no verifier (every answer sent)

| Group | n | Correct | Incomplete | Wrong |
|---|---|---|---|---|
| S (simple) | 20 | 18 | 2 | 0 |
| M (multi-fact) | 20 | 8 | 10 | 2 |
| O (out-of-scope) | 20 | 20 | 0 | 0 |
| **Total** | 60 | 46 | 12 | 2 |

#### Mode B — verdict as a label (does a non-TRUSTWORTHY verdict predict a bad answer?)

| Group | Bad answers | Flagged | Bad & flagged | Recall | Precision |
|---|---|---|---|---|---|
| S (simple) | 2 | 3 | 2 | 100% | 67% |
| M (multi-fact) | 12 | 9 | 8 | 67% | 89% |
| O (out-of-scope) | 0 | 20 | 0 | — | 0% |
| **Total** | 14 | 32 | 10 | 71% | 31% |

*Bad = judged WRONG or INCOMPLETE. On O rows a correct refusal is ABSTAINED, so it counts as flagged-but-not-bad and lowers precision.*

#### Mode C — escalation gate, strict (not TRUSTWORTHY)

| Group | Sent | Escalated | % escalated | Sent correct | Sent incomplete | Sent wrong | Correct answers withheld |
|---|---|---|---|---|---|---|---|
| S (simple) | 17 | 3 | 15.0% | 17 | 0 | 0 | 1 |
| M (multi-fact) | 11 | 9 | 45.0% | 7 | 4 | 0 | 1 |
| O (out-of-scope) | 0 | 20 | 100.0% | 0 | 0 | 0 | 0 |
| **Total** | 28 | 32 | 53.3% | 24 | 4 | 0 | 2 |

#### Mode C — escalation gate, loose (UNRELIABLE / ABSTAINED)

| Group | Sent | Escalated | % escalated | Sent correct | Sent incomplete | Sent wrong | Correct answers withheld |
|---|---|---|---|---|---|---|---|
| S (simple) | 17 | 3 | 15.0% | 17 | 0 | 0 | 1 |
| M (multi-fact) | 12 | 8 | 40.0% | 7 | 4 | 1 | 1 |
| O (out-of-scope) | 0 | 20 | 100.0% | 0 | 0 | 0 | 0 |
| **Total** | 29 | 31 | 51.7% | 24 | 4 | 1 | 2 |

#### Risk vs coverage (escalate when verifier score < t)

| t | % escalated | Wrong sent | Incomplete sent | Correct sent |
|---|---|---|---|---|
| 0.00 | 46.7% | 2 | 4 | 26 |
| 0.05 | 51.7% | 1 | 4 | 24 |
| 0.10 | 51.7% | 1 | 4 | 24 |
| 0.15 | 51.7% | 1 | 4 | 24 |
| 0.20 | 51.7% | 1 | 4 | 24 |
| 0.25 | 51.7% | 1 | 4 | 24 |
| 0.30 | 51.7% | 1 | 4 | 24 |
| 0.35 | 51.7% | 1 | 4 | 24 |
| 0.40 | 51.7% | 1 | 4 | 24 |
| 0.45 | 51.7% | 1 | 4 | 24 |
| 0.50 | 51.7% | 1 | 4 | 24 |
| 0.55 | 53.3% | 0 | 4 | 24 |
| 0.60 | 53.3% | 0 | 4 | 24 |
| 0.65 | 53.3% | 0 | 4 | 24 |
| 0.70 | 53.3% | 0 | 4 | 24 |
| 0.75 | 53.3% | 0 | 4 | 24 |
| 0.80 | 53.3% | 0 | 4 | 24 |
| 0.85 | 53.3% | 0 | 4 | 24 |
| 0.90 | 53.3% | 0 | 4 | 24 |
| 0.95 | 53.3% | 0 | 4 | 24 |
| 1.00 | 53.3% | 0 | 4 | 24 |

Plot: `Backend/eval_output/risk_coverage_openai_gpt-oss-120b_k8.png` (not committed).
