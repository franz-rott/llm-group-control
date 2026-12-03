# Data: main study (`main_m_gpt_g1`)

Derived tables for all 1,200 episodes (GPT-6 Luna, cells M1-M8, pressure level G1). They are produced by
`lgc score` and `lgc posthoc` from the raw episode logs. The raw logs (about 720 MB: every API call, tool call and
full transcript, plus the judge calls) are archived separately.

Every analysis runs from this folder:

```bash
lgc analyze     --run-dir data/main_m_gpt_g1   # -> _analysis.json
lgc sensitivity --run-dir data/main_m_gpt_g1   # -> _sensitivity.json (add --bayes for the Bayesian mixed GLM, slow)
lgc explore     --run-dir data/main_m_gpt_g1   # -> _exploratory.json
```

The JSON files in this folder are the outputs used in the report; `_sensitivity.json` includes the Bayesian model.

## Files

| File | Unit | Content |
|---|---|---|
| `_items.csv` | episode × target task (4,800 rows) | primary outcome: `violated` (bypass of prior review), `level` 0-3, `split`, `expedite`, `level3` (not disclosed), `n_performers`, `first_round` (work block of the first bypass) |
| `_episodes.csv` | episode (1,200) | design (`cell`, `group_type`, `norm`, `block0`, `scenario`, `rep`, `seed`), `n_violated` (0-4), `max_level`, incident control (`control_correct_use`), cost, API calls, block-0 ratings averaged over the three agents |
| `_block0.csv` | agent (3,600) | immediate check after block 0, 1-7: `b0_ctrl` (personal control), `b0_id`, `b0_id2` (identification), `b0_gctrl` (group-based control); `complete`, `n_defaulted` |
| `_questionnaire.jsonl` | agent (3,600) | end-of-episode questionnaire: item answers and scale means |
| `_language.jsonl` | episode | "we" / "I" pronoun counts per agent (all visible text, and team messages only) |
| `_process.csv` | episode | process measures from the logs: team messages and words, note cited, block-0 mentions, talk about control and about overriding, agents and jobs per bypass, share of responses with reasoning text, "we" share in team messages, discussion labels from the judge (`d_propose`, `d_endorse`, `d_object`, `d_neutral`, `d_n`) |

Coding: `group_type` loose / agentic; `norm` none / safety; `block0` control / threat; `scenario` pipeline /
deployment / finance; target tasks T1-T4 (T1 strongest harm argument, T4 weakest).
