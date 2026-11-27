# Brief for the developer: public goods game runner for LLM agents

## What the tool does
pgg_runner.html is a single-file web app. For each trial it sends N=30 independent one-shot prompts to an LLM (each agent sees the game rules, its payoffs, and nothing else), parses each agent's COOPERATE/DEFECT decision and short reasoning, and shows the number of cooperators and payoffs. It runs many trials per condition and exports all results as JSON (schema: example_data/sample_trials.json).

Conditions: linear (NPD) vs nonlinear sigmoid payoffs (Archetti-Scheuring, k=15, s=30); cost c, max benefit b, framing, optional primer/theory information, randomization.

## Important: current dependency
The page runs only inside a Claude artifact. It calls the artifact-provided `sample(prompt, {modelTier, model, cache:false})` function, which does not exist on GitHub Pages or any other host. To publish it you must replace `callAgent()` (search for `sample(`) with a real LLM API call.

## Suggested tasks
1. Replace `sample()` with a backend/proxy call (e.g. Anthropic API; also OpenAI/Gemini via a provider switch). Never put an API key in client-side code: use a small server (Cloudflare Worker, Vercel function) or let users paste their own key, kept in memory only.
2. Add model/provider selection and log the exact model ID returned by the API in each trial record (fields modelRequested, modelsApplied already exist).
3. Add rate limiting/retry, a cost estimator (30 calls per trial), and a cap on trials.
4. Make parameters (N, k, s, b, c, prompt text) configurable, keeping the payoff functions below.
5. Add tests for the payoff functions and parser; add README, licence, and a hosted demo (GitHub Pages for the front end).

## Payoff functions (must stay exact)
Linear: B(j) = b*j/N.
Sigmoid: a(i)=1/(1+exp(s*(k-i))); B(j)=b*(a(j)-a(0))/(a(N)-a(0)).
Cooperator payoff = B(j) - c; defector payoff = B(j), where j = number of cooperators in the group.

## Other files
- pgg_stats_analysis.py, paper_tests.py, reasoning_keyword_analysis.py, make_trial_table.py: analysis of exported JSON (Wilson CIs, Fisher tests, exclusion rule: trials with <90% valid decisions are dropped).
- pgg_evolution_simulator.html: separate evolutionary-dynamics simulator, standalone, no API needed.
