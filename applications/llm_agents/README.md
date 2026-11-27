# LLM agents in linear and nonlinear public goods games

Code and results for Yu et al., *Cooperation under linear and nonlinear public goods: one-shot
experiments with LLM agents* (in preparation). Groups of 30 independent Claude agents each chose once
to cooperate or defect, under linear (N-person Prisoner's Dilemma) or sigmoid (Archetti & Scheuring 2011)
returns. The agents respond to payoff structure but do not follow the equilibrium, and one sentence of
framing reverses their behaviour.

**Start with the tutorial:** [`tutorials/06_llm_agents.ipynb`](../../tutorials/06_llm_agents.ipynb)
(Python only).

| file | what it is |
|---|---|
| `../../data/llm_agents/pgg_trials_all.json` | all 259 trials (7,770 decisions, with each agent's reasoning); fields below |
| `../../src/nlpgg/llm_agents.py` | payoffs, equilibrium predictions (from `nlpgg.dynamics`), loading, per-condition summaries, Fisher tests, keyword rates |
| `reproduce_paper.py` | writes every table and test quoted in the paper to `results/` |
| `reference_results/` | outputs of the original analysis scripts deposited with the paper; `tests/test_llm_agents.py` checks that `reproduce_paper.py` gives the same numbers |
| `pgg_runner.html` | the experiment runner (exact prompts, response parsing). This copy adds optional model pinning and per-call model logging; the prompts are the same as in the version that collected the data |
| `pgg_evolution_simulator.html` | interactive evolutionary-dynamics simulator; standalone, open it in a browser |
| `DEVELOPER_BRIEF.md` | what is needed to host the runner outside Claude (see below) |

## Reproduce the paper

```bash
pip install -e ".[dev]"
python applications/llm_agents/reproduce_paper.py
pytest -q tests/test_llm_agents.py
```

## Running new experiments

`pgg_runner.html` currently runs only as a Claude artifact: it calls the artifact's built-in `sample()`
function to query the model. To run it anywhere else, `callAgent()` must be replaced with an API call,
with the user's own key held in memory only, never in the page source. `DEVELOPER_BRIEF.md` lists the
work, and the payoff functions that must stay exact. Each trial is 30 model calls.

Load your own exports with `nlpgg.llm_agents.load_trials([...])`; every function in the module accepts them.

## Trial record fields

`timestamp` (ISO UTC), `game` (`npd` or `sigmoid`), `framing` (`neutral`, `selfish`, `prosocial`),
`theoryPrimer`, `explicitRandomize` (booleans), `modelTier` (the model was selected by the platform and is
not logged per call in this data set), `N`, `c`, `b`, `k`, `s` (sigmoid midpoint and steepness; unused for
`npd`), `j` (number of cooperators), `validCount`, `errorCount`, `cooperatorPayoff`, `defectorPayoff`, and
`agents`: a list of `{decision, reasoning, raw}` (decision is `cooperate`, `defect`, or `null` if the call
failed). Trials with fewer than 27 valid decisions are excluded (3 of 259).
