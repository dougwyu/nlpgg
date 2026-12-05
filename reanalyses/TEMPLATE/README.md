# Author et al. YEAR: organism, trait

Full citation. doi:10.xxxx/xxxxx

**Status:** fitted | descriptive | screened out (reason).

## The system and the authors' frame

Two or three sentences: what cooperates, what the public good is, and what game or model the authors used (if any).

## Data

Where the numbers came from (deposit DOI and licence, supplement, or figure), how they were read, their precision, and how many observations were recovered against the published n. Which of the four data types this is.

## Reanalysis

What was fitted, with m (observations) and k (parameters) for each model, and why AICc or AIC. If group size is not identified, how the conclusion changes over a plausible range of n. If observations are clustered, how that was handled.

| model | k | AICc | delta_linear_minus_alt |
|---|---|---|---|
| linear (null) | | | 0 |
| logistic | | | |
| authors' frame | | | |

## Result

The headline, in plain sentences. What it changes about the authors' own interpretation.

## Caveats

## Main-text candidate?

Yes or no, and why (surprising result, resolves a published anomaly, negative result, new taxon, unusually rich data).

## Reproduce

```bash
python reanalyses/KEY/extract.py PATH/TO/paper.pdf   # only if data/ is read from the PDF
python reanalyses/KEY/analysis.py
pytest reanalyses/KEY
```
