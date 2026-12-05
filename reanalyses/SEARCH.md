# How datasets were found

The manuscript aims to reanalyse every published dataset that can test a linear or pairwise game against a nonlinear n-person public-goods game. That claim needs a search a reader can audit, so every search from December 2026 on is logged here: what was searched, when, with what terms, and what came of it.

## What a dataset needs (the screen)

From the manuscript, section 2.1. A quantitative measure of benefit, fitness, growth or success against either (a) the frequency or number of cooperators across several distinct mixtures, or (b) the size of the interacting group across several group sizes. Papers that fail get a folder with `status: screened_out` and one of these `screen_reason` values:

- `too_few_levels`: one or two mixing ratios or group sizes, or only categorical outcomes.
- `no_identifiable_group`: the benefit acts across the whole population.
- `density_confounded`: frequency and density vary together without a design that separates them.
- `non_isogenic`: strains differ in more than the cooperative trait, so costs and benefits absorb background differences. Usually a caveat, not a reason to exclude.
- `regulatory_layer`: what was measured is a signal-response curve, not the benefit curve.
- `over_aggregated`: data archived only as totals per group size, hiding repeated sampling of the same units.
- `wrong_quantity`: the paper measures something else (for example the cost of hunting, not its success).
- `no_data_available`: data neither deposited nor readable from the figures, and not supplied on request.
- `other`: explain in the README.

## Before December 2026

Systems were found through citation chains from Gore et al. 2009, MacLean et al. 2010 and Archetti, Ferraro & Christofori 2015, unlogged keyword searches, and leads from colleagues. How many papers were looked at and set aside in that period was not recorded and cannot be reconstructed. Papers found then have `found_via: before the logged search` unless their origin is known.

## Search log

Add one entry per search, newest last. Count every paper screened, including those set aside, so that the totals add up.

### YYYY-MM-DD, database name

- **Query:** the exact string, with any filters (years, document type, field).
- **Hits:** number returned.
- **Screened on title and abstract:** number. **Read in full:** number.
- **Outcome:** keys of the folders added (fitted, descriptive, screened out).
- **Notes:**

## Citation chains

For each paper whose references or citing papers were followed: the paper, the direction (backward, forward), the date, and the keys found.

## Other leads

Papers suggested by colleagues or found by chance: who or where, the date, and the key.
