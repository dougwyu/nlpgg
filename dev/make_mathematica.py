"""Generate the Mathematica tutorial notebooks in mathematica/ (run: python dev/make_mathematica.py).

Each notebook is written as a plain Notebook[...] expression with Title, Section, Text
and Input cells; input cells hold Wolfram Language source as strings, which the front
end parses when the cell is evaluated.  Every input cell is syntax-checked with the
Mathics parser if it is installed (pip install Mathics3).
"""
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "mathematica"

SETUP = r'''SetDirectory[If[$InputFileName =!= "", DirectoryName[$InputFileName], NotebookDirectory[]]];
Get["NLPGG.wl"];
SetOptions[{Plot, ListPlot, ListLinePlot, ListLogPlot, LogLinearPlot, ListLogLinearPlot}, ImageSize -> 360];'''


def T(s):
    return ("Title", s)


def S(s):
    return ("Section", s)


def X(s):
    return ("Text", s)


def I(s):
    return ("Input", s.strip("\n"))


# --------------------------------------------------------------------------- 01
nb1 = [
    T("1. Nonlinear public goods: dynamics in well-mixed populations"),
    X("Companion to Archetti, Scheuring & Yu, A Primer on Nonlinear Public Goods (Box 1, Fig. 2). "
      "Mathematica version of tutorials/01_nonlinear_pgg_basics.ipynb."),
    X("A population with cooperator frequency x is split at random into groups of size n. Every member of a "
      "group with i cooperators receives benefit b(i) (maximum 1); cooperators pay cost c. Cooperators increase "
      "when the gradient of selection β(x) = Σ p(i, n-1; x) [b(i+1) - b(i)] - c is positive. "
      "A linear benefit always gives Hardin's Tragedy; a sigmoid benefit gives stable coexistence of "
      "cooperators and defectors with no assortment and no enforcement."),
    I(SETUP),
    S("Benefit functions"),
    X("The normalised logistic b(i) has an inflection point h (fraction of the group) and steepness s. "
      "s → 0 gives the linear N-person Prisoner's Dilemma and s → ∞ a threshold game."),
    I(r'''n = 10;
benefits = {
   "linear" -> MakeBenefit["linear"],
   "logistic h=0.5, s=10" -> MakeBenefit["logistic", "h" -> 0.5, "s" -> 10],
   "logistic h=0.2, s=10" -> MakeBenefit["logistic", "h" -> 0.2, "s" -> 10],
   "threshold k=5" -> MakeBenefit["threshold", "k" -> 5],
   "power alpha=0.3" -> MakeBenefit["power", "alpha" -> 0.3]};
ListLinePlot[Table[Transpose[{Range[0, n], Table[b[[2]][i, n], {i, 0, n}]}], {b, benefits}],
  PlotMarkers -> Automatic, PlotLegends -> Keys[benefits],
  AxesLabel -> {"cooperators in the group, i", "benefit b(i)"}]'''),
    S("Linear vs sigmoid (manuscript Fig. 2A)"),
    X("Same group size (n = 10) and cost (c = 0.15)."),
    I(r'''c = 0.15;
GraphicsRow[{
  FitnessPlot[MakeBenefit["linear"], n, c, PlotLabel -> "linear (NPD)"],
  FitnessPlot[MakeBenefit["logistic", "h" -> 0.5, "s" -> 10], n, c, PlotLabel -> "sigmoid h = 0.5, s = 10"]},
  ImageSize -> 760]'''),
    I(r'''Grid[{
  {"linear", Equilibria[MakeBenefit["linear"], n, c]},
  {"sigmoid", Equilibria[MakeBenefit["logistic", "h" -> 0.5, "s" -> 10], n, c]}}, Alignment -> Left]'''),
    X("The linear game has only x = 0 stable: the Tragedy. The sigmoid game has an unstable interior point "
      "(the threshold that cooperators must exceed) and a stable interior equilibrium where cooperators and "
      "defectors coexist."),
    S("Effect of h and s (manuscript Fig. 2B)"),
    X("Equilibria are where the benefit gradient crosses the cost line (filled = stable, open = unstable)."),
    I(r'''GraphicsRow[{
  Show[Table[GradientPlot[MakeBenefit["logistic", "h" -> h, "s" -> 10], n, c,
      PlotStyle -> ColorData[97][Round[10 h]]], {h, {0.3, 0.5, 0.7}}],
    PlotLabel -> "s = 10; h = 0.3, 0.5, 0.7", PlotRange -> All],
  Show[Table[GradientPlot[MakeBenefit["logistic", "h" -> 0.5, "s" -> s], n, c,
      PlotStyle -> ColorData[97][Round[s/5]]], {s, {5, 10, 20}}],
    PlotLabel -> "h = 0.5; s = 5, 10, 20", PlotRange -> All]}, ImageSize -> 760]'''),
    S("When does cooperation survive? Critical cost and the (n, c) map"),
    X("CriticalCost is the highest cost at which cooperation is favoured anywhere. ConclusionMap classifies "
      "the outcome over a grid of group sizes and costs."),
    I(r'''b = MakeBenefit["logistic", "h" -> 0.5, "s" -> 10];
TableForm[Table[{nn, CriticalCost[b, nn]}, {nn, {5, 10, 20, 50}}],
  TableHeadings -> {None, {"n", "critical cost"}}]'''),
    I(r'''map = ConclusionMap[b, {5, 10, 20, 50}, Subdivide[0.01, 0.5, 59]];
ConclusionMapPlot[map]'''),
    X("Smaller groups and lower costs make coexistence possible over a wider range. Trajectories from "
      "several starting frequencies:"),
    I(r'''sols = Table[SimulateReplicator[x0, b, 10, 0.15, 300], {x0, {0.3, 0.5, 0.9}}];
Plot[Evaluate[Through[sols[t]]], {t, 0, 300}, PlotLegends -> {"x0 = 0.3", "x0 = 0.5", "x0 = 0.9"},
  AxesLabel -> {"time", "cooperator frequency"}, PlotRange -> {0, 1}]'''),
]

# --------------------------------------------------------------------------- 02
nb2 = [
    T("2. Fitting the benefit function to mixed-population data"),
    X("Mathematica version of tutorials/02_fitting_mixed_population_data.ipynb. Most experiments measure "
      "growth of populations mixed at different cooperator (producer) fractions. This notebook shows how to "
      "(1) fit the benefit curve to mean fitness of mixtures (FitMeanFitness; Fig. 3A of the manuscript), "
      "(2) fit cooperator and defector fitness separately (FitTypeFitness), which also identifies the cost c, "
      "(3) compare the nonlinear fit with the linear (Hardin) null model (CompareModels), and "
      "(4) report how the conclusion depends on the group size n, which mixed-population data rarely identify."),
    X("The data in this notebook are synthetic: they are simulated from known parameters so you can see "
      "whether the parameters are recovered. Replace them with your own measurements (see "
      "data/templates/ and ReadCSVRows). Random numbers differ from the Python version, so individual values "
      "differ slightly; the conclusions do not."),
    I(SETUP),
    S("Simulate an experiment"),
    X("True values: logistic benefit with h = 0.4 and s = 10, group size n = 10, cost c = 0.1. Ten mixing "
      "ratios, three replicates each, with measurement noise."),
    I(r'''SeedRandom[42];
bTrue = MakeBenefit["logistic", "h" -> 0.4, "s" -> 10.];
x = Flatten[Transpose[ConstantArray[Subdivide[0.05, 0.95, 9], 3]]];
sd = 0.01;
noise := RandomVariate[NormalDistribution[0, sd], Length[x]];
wCoop = 0.2 + FitnessCooperator[x, bTrue, 10, 0.1] + noise;
wDef = 0.2 + FitnessDefector[x, bTrue, 10] + noise;
wMean = 0.2 + MeanFitness[x, bTrue, 10, 0.1] + noise;
ListPlot[{Transpose[{x, wMean}], Transpose[{x, wCoop}], Transpose[{x, wDef}]},
  PlotLegends -> {"mean (mixture)", "cooperators", "defectors"},
  AxesLabel -> {"producer fraction x", "growth"}]'''),
    X("Mean growth here is sigmoid in the producer fraction. With a lower inflection point or a higher cost "
      "it would instead peak at an intermediate fraction, which a linear public good cannot produce."),
    S("Fit 1: cooperator and defector fitness measured separately"),
    I(r'''fitT = FitTypeFitness[x, wCoop, wDef, 10];
FitSummary[fitT]'''),
    S("Fit 2: mean fitness only, cost known"),
    X("The common situation (and that of Fig. 3A): the cost is fixed at its true value, as if measured "
      "independently."),
    I(r'''fitM = FitMeanFitness[x, wMean, 10, "logistic", 0.10];
p = fitM["params"];
Column[{FitSummary[fitM],
  Show[ListPlot[Transpose[{x, wMean}]],
    Plot[p["w0"] + p["A"] MeanFitness[xx, fitM["benefit"], 10, p["c"]], {xx, 0, 1}],
    AxesLabel -> {"producer fraction x", "mean growth"}]}]'''),
    S("Is the nonlinearity real? Compare with the linear null model"),
    I(r'''ranked = CompareModels[FitMeanFitness[x, wMean, 10, #, 0.10] &];
TableForm[{#["kind"], #["deltaAIC"], #["fit"]["rss"]} & /@ ranked,
  TableHeadings -> {None, {"benefit", "\[CapitalDelta]AIC", "RSS"}}]'''),
    X("ΔAIC > 10 against the linear model is strong evidence for a nonlinear benefit. If the linear "
      "model is within a few AIC units of the best, the data cannot distinguish a nonlinear public good from "
      "Hardin's commons, and you should say so."),
    S("What mean fitness cannot tell you: group size"),
    X("Refit the same data assuming different group sizes. If AIC barely changes, the data do not identify "
      "n; what matters is whether the conclusion (is there stable coexistence, and where?) changes."),
    I(r'''ns = {3, 5, 10, 20, 40, 80};
profile = ProfileGroupSize[FitMeanFitness[x, wMean, #, "logistic", 0.10] &, ns];
TableForm[{#["n"], #["AIC"], #["params"]["h"], #["params"]["s"],
     Cases[FittedEquilibria[#], e_ /; e["stable"] && 0 < e["x"] < 1 :> e["x"]]} & /@ profile,
  TableHeadings -> {None, {"n", "AIC", "h", "s", "stable coexistence"}}]'''),
    X("How often does mean fitness pick the wrong group size? Repeat the experiment (this takes a few "
      "minutes):"),
    I(r'''picked = Table[
   SeedRandom[seed];
   With[{w = 0.2 + MeanFitness[x, bTrue, 10, 0.1] + RandomVariate[NormalDistribution[0, sd], Length[x]]},
     First[MinimalBy[ProfileGroupSize[FitMeanFitness[x, w, #, "logistic", 0.10] &, ns], #["AIC"] &]]["n"]],
   {seed, 1, 20}];
Counts[picked]'''),
    X("Usually the right n is picked, but not reliably. With mean-fitness data alone, n must come from "
      "biology (diffusion range, neighbourhood size, measured group size), or results should be reported "
      "over a range of n. With the cost also free, its estimate moves with n and its standard error is "
      "large:"),
    I(r'''TableForm[{#["n"], #["AIC"], #["params"]["c"], #["stderr"]["c"]} & /@
   ProfileGroupSize[FitMeanFitness[x, wMean, #, "logistic"] &, ns],
  TableHeadings -> {None, {"n", "AIC", "c", "SE(c)"}}]'''),
    S("Report the conclusion over a range of n and c"),
    I(r'''ConclusionMapPlot[
  ConclusionMapFromFits[FitMeanFitness[x, wMean, #, "logistic", 0.10] &, {3, 5, 10, 20, 40},
    Subdivide[0.01, 0.4, 39]]]'''),
    S("Using your own data"),
    X("Fill in one of the CSV templates in data/templates/ and load it:  rows = ReadCSVRows[\"my_mixtures.csv\"]; "
      "fit = FitMeanFitness[#[\"x\"] & /@ rows, #[\"w_mean\"] & /@ rows, yourN, \"logistic\", yourCost]; "
      "FitSummary[fit]"),
]

# --------------------------------------------------------------------------- 03
nb3 = [
    T("3. Gore et al. (2009): the yeast snowdrift game as a nonlinear public good"),
    X("Mathematica version of tutorials/03_gore2009_reanalysis.ipynb. Gore, Youk & van Oudenaarden (2009, "
      "Nature 459:253) modelled growth of invertase-producing (cooperator) and non-producing (cheater) yeast "
      "with capture efficiency ε ≈ 0.01, a concave response to glucose with exponent "
      "α ≈ 0.15, and a cost c: P_C = [ε + x(1-ε)]^α - c, P_D = [x(1-ε)]^α. "
      "This is a nonlinear public goods game with b(i) = (i/n)^α and effective group size "
      "n = 1/ε ≈ 100, evaluated at the mean group composition. The 'private benefit' ε is the "
      "1/n share of its own contribution that any cooperator in a group of n receives."),
    I(SETUP),
    S("The mapping is exact at the mean group composition"),
    I(r'''{bG, nG} = GoreNLPGGEquivalent[$GoreAlpha, $GoreEps];
xs = Subdivide[0.01, 0.99, 49];
{pc, pd} = Transpose[GorePayoffs[#, $GoreAlpha, $GoreEps, 0, 0] & /@ xs];
{"n_eff" -> nG,
 "max |P_C - b(mean i)|" -> Max[Abs[pc - (bG[1 + (nG - 1) #, nG] & /@ xs)]],
 "max |P_D - b(mean i)|" -> Max[Abs[pd - (bG[(nG - 1) #, nG] & /@ xs)]]}'''),
    S("Equilibrium vs cost: Gore's shortcut vs the full game"),
    X("The full game averages b over the binomial spread of group compositions, which matters because b is "
      "strongly concave. Both predict a single stable interior equilibrium."),
    I(r'''costs = Subdivide[0.002, 0.12, 59];
xGore = GoreEquilibrium /@ costs;
xFull = GoreEquilibrium[#, "Model" -> "full"] & /@ costs;
ListLinePlot[{Transpose[{costs, xGore}], Transpose[{costs, xFull}]},
  PlotLegends -> {"Gore et al. model (mean composition)", "nonlinear PGG, n = 1/\[Epsilon] = 100"},
  PlotStyle -> {Automatic, Dashed}, AxesLabel -> {"cost c", "stable cooperator fraction"}]'''),
    I(r'''TableForm[Table[{c, GoreEquilibrium[c], GoreEquilibrium[c, "Model" -> "full"]},
   {c, {0.005, 0.01, 0.02, 0.04, 0.08}}], TableHeadings -> {None, {"c", "Gore", "full NLPGG"}}]'''),
    S("What ε (group size) does"),
    X("As ε → 0 (n → ∞) a cooperator's own share of the good vanishes and the coexistence "
      "frequency falls towards zero."),
    I(r'''TableForm[Table[{eps, Round[1/eps], GoreEquilibrium[0.02, "Eps" -> eps],
    GoreEquilibrium[0.02, "Eps" -> eps, "Model" -> "full"]}, {eps, {0.1, 0.05, 0.01, 0.001}}],
  TableHeadings -> {None, {"\[Epsilon]", "n", "Gore x*", "full NLPGG x*"}}]'''),
    S("Confronting the model with Gore et al.'s data"),
    X("data/gore2009/equilibria_supfig12.csv: equilibrium cooperator fraction for 6 histidine levels × "
      "7 glucose concentrations (SI Fig. 12; extinct = f < 3×10^-5). "
      "data/gore2009/growth_vs_histidine_supfig6.csv: growth of each strain against histidine (SI Fig. 6), "
      "giving the imposed cost c_his = 1 - r_C/r_D. The invertase cost (~2.5%, SI Fig. 5) is added to every "
      "condition. Glucose enters as g = (glucose % + 0.0001% background)/G0, where G0 is unknown."),
    I(r'''eq = ReadCSVRows["../data/gore2009/equilibria_supfig12.csv"];
growth = ReadCSVRows["../data/gore2009/growth_vs_histidine_supfig6.csv"];
chis = GoreHistidineCosts[growth]'''),
    I(r'''levels = DeleteDuplicates[#["histidine_X"] & /@ eq];
ListLogPlot[
  Table[{#["glucose_pct"], #["f_eq"]} & /@ Select[eq, #["histidine_X"] == h && #["extinct"] == 0 &], {h, levels}],
  Joined -> True, PlotMarkers -> Automatic, PlotLegends -> (ToString[#] <> "X his" & /@ levels),
  AxesLabel -> {"glucose (%)", "equilibrium cooperator fraction"},
  PlotLabel -> "Gore et al. 2009, SI Fig. 12 (extinct conditions not shown)"]'''),
    S("Test 1: published parameters and measured costs"),
    X("With ε = 0.01, α = 0.15 and the measured costs the model predicts far too little "
      "cooperation: about 2× too little at 1X histidine, 20-90× too little at 0.2X and 0.05X, and "
      "extinction at the three lowest histidine levels, where coexistence was observed."),
    I(r'''TableForm[Table[
   With[{c = $GoreInvertaseCost + chis[N[h]]},
     {h, c, First[Select[eq, #["histidine_X"] == h && #["glucose_pct"] == 0 &]]["f_eq"],
      GoreEquilibrium[c, "Glucose" -> $GoreGlucoseBackground]}],
   {h, levels}], TableHeadings -> {None, {"histidine", "cost", "observed", "predicted"}}]'''),
    S("Test 2: what parameters do the data want?"),
    X("Fit log10 ε, α, a scale factor κ on the histidine cost (c = 0.025 + κ c_his) and "
      "log10 G0 by minimising the squared log10 error over all 42 conditions, and compare: Gore's mean-field "
      "model; the full random-group game with n = 1/ε; a linear benefit (α = 1, the Hardin null "
      "model); and κ fixed at 1 (costs exactly as measured). Each fit is a global search "
      "(differential evolution within fixed bounds) and takes several minutes; the full game is slowest. "
      "Expected misfits, as in Python and R: mean-field 14.4 (ε = 0.0098, α = 0.152, κ = 0.13, "
      "G0 = 1.5%), linear 199, κ = 1 143, and full game 16.5 (here the full-game search is limited "
      "to 150 generations to save time, so it can stop slightly above that)."),
    I(r'''fits = <|
   "mean-field" -> GoreFitEquilibria[eq, chis, <||>, "mean-field", {-2., 0.16, 0.17, 0.4}],
   "linear benefit (alpha = 1)" -> GoreFitEquilibria[eq, chis, <|"alpha" -> 1.|>, "mean-field", {-1.5, 1., 0.01, -1.}],
   "measured cost (kappa = 1)" -> GoreFitEquilibria[eq, chis, <|"kappa" -> 1.|>, "mean-field", {-1.5, 0.15, 1., 0.6}]|>;
fits["full game, n = 1/eps"] = GoreFitEquilibria[eq, chis, <||>, "full",
   Values[fits["mean-field"][[1]]], 150];
TableForm[KeyValueMap[{#1, #2[[2]], 10^#2[[1]]["log10eps"], Round[10^-#2[[1]]["log10eps"]],
     #2[[1]]["alpha"], #2[[1]]["kappa"], 10^#2[[1]]["log10G0"]} &, fits],
  TableHeadings -> {None, {"model", "misfit", "\[Epsilon]", "n_eff", "\[Alpha]", "\[Kappa]", "G0 (%)"}}]'''),
    I(r'''best = Values[fits["mean-field"][[1]]];
pred = GorePredictEquilibria[eq, chis, best];
Show[
  ListLogPlot[Table[{#["glucose_pct"], #["f_eq"]} & /@ Select[eq, #["histidine_X"] == h && #["extinct"] == 0 &],
    {h, levels}], PlotMarkers -> Automatic, PlotLegends -> (ToString[#] <> "X" & /@ levels),
    PlotRange -> {10^-6, 1}],
  ListLogPlot[Table[Pick[Transpose[{#["glucose_pct"] & /@ eq, Max[#, 10^-6] & /@ pred}],
      (#["histidine_X"] == h) & /@ eq], {h, levels}], Joined -> True],
  AxesLabel -> {"glucose (%)", "cooperator fraction"},
  PlotLabel -> "data (points) vs best-fitting mean-field model (lines)"]'''),
    S("What the data say"),
    X("A linear benefit cannot fit these data: with α = 1 the gradient does not depend on x, so there "
      "is no interior equilibrium at all. With the cost scale free, the best fit recovers Gore et al.'s own "
      "parameters (ε ≈ 0.01, α ≈ 0.15), but only if the histidine cost acting during "
      "competition is about 1/7 (κ ≈ 0.13) of the cost measured for growth in 2% glucose. Even then the fit misses by "
      "about an order of magnitude at high histidine, and its response to glucose is much flatter than "
      "observed. The qualitative claims hold; the one-parameter power-law model does not explain the "
      "magnitudes."),
]

# --------------------------------------------------------------------------- 04
nb4 = [
    T("4. No demes needed: the well-mixed model of Károlyi & Scheuring"),
    X("Mathematica version of tutorials/04_wellmixed_karolyi_scheuring.ipynb. Károlyi & Scheuring "
      "(2023 bioRxiv; 2024 J Evol Biol 37:451): two focal individuals each play with N - 1 different random "
      "neighbours, then one copies the other with probability 1/2 + (s/2)(π_j - π_i)/Δπ. "
      "There are no demes. In the deterministic limit this is the replicator equation of the random-group "
      "model. Threshold game: the good (value 1) is produced if at least k of the N players cooperate."),
    X("Implementation note: within each simulated generation all comparisons use the composition at the "
      "start of the generation. With K = 2000 this is indistinguishable from the one-at-a-time updating of "
      "the Python version."),
    I(SETUP),
    S("1. The agent-based model reproduces the replicator equilibria"),
    I(r'''rows = Table[
   With[{nn = pr[[1]], k = pr[[2]]},
     With[{b = MakeBenefit["threshold", "k" -> k]},
       With[{eqs = Equilibria[b, nn, 0.1]},
         {nn, k, Cases[eqs, e_ /; ! e["stable"] && 0 < e["x"] < 1 :> e["x"]],
          First[Cases[eqs, e_ /; e["stable"] && 0 < e["x"] < 1 :> e["x"]]],
          MeanLast[SimulatePairwise[b, nn, 0.1, "x0" -> 0.8, "K" -> 2000, "s" -> 0.6,
            "Generations" -> 200, "Seed" -> 10 nn + k], 100]}]]],
   {pr, {{8, 1}, {8, 3}, {12, 4}, {12, 6}}}];
TableForm[rows, TableHeadings -> {None, {"N", "k", "unstable", "stable (replicator)", "stable (agent-based)"}}]'''),
    I(r'''b3 = MakeBenefit["threshold", "k" -> 3];
Show[
  ListLinePlot[Table[SimulatePairwise[b3, 8, 0.1, "x0" -> x0, "K" -> 2000, "Generations" -> 150,
      "Seed" -> Round[100 x0]], {x0, {0.05, 0.12, 0.5, 0.95}}],
    PlotLegends -> {"x0 = 0.05", "x0 = 0.12", "x0 = 0.5", "x0 = 0.95"}, PlotRange -> {0, 1},
    AxesLabel -> {"generation", "cooperator frequency"}, PlotLabel -> "N = 8, k = 3, c = 0.1"],
  Graphics[{Gray, If[#["stable"], Thin, Dotted], Line[{{0, #["x"]}, {150, #["x"]}}]} & /@ Equilibria[b3, 8, 0.1]]]'''),
    X("Starting below the unstable point cooperators are lost; above it the population converges to the "
      "stable mixture from both sides, with no group structure at all."),
    S("2. Variable group size (K&S Fig. 5)"),
    X("Each focal's group size is drawn uniformly from N - l ... N + l. Because each focal draws its own size "
      "independently, the expected gradient is the average of the fixed-size gradients (GradientVariableN). "
      "This predicts the pattern K&S found by simulation: for k = 1 more variance always helps cooperation; "
      "for k > 1 it helps until the smallest possible group (N - l) is smaller than k, and then it hurts. "
      "This cell runs 18 simulations and takes a little while."),
    I(r'''nn = 12; c = 0.1; ls = Range[0, 10];
panel[k_] := Module[{b = MakeBenefit["threshold", "k" -> k], det, sims},
   det = Table[With[{eqs = EquilibriaVariableN[b, c, Sequence @@ GroupSizeWeights[nn, l]]},
       With[{st = Cases[eqs, e_ /; e["stable"] && 0 < e["x"] < 1 :> e["x"]]},
         If[st =!= {}, Last[st], If[Last[eqs]["stable"], 1., 0.]]]], {l, ls}];
   sims = Table[{l, MeanLast[SimulatePairwise[b, nn, c, "x0" -> 0.7, "l" -> l, "Generations" -> 250,
        "Seed" -> l], 100]}, {l, 0, 10, 2}];
   Show[ListLinePlot[Transpose[{ls, det}], PlotStyle -> Black],
     ListPlot[sims, PlotStyle -> Orange],
     Graphics[{Gray, Dotted, Line[{{nn - k + 0.5, 0}, {nn - k + 0.5, 1}}]}],
     PlotLabel -> "k = " <> ToString[k], AxesLabel -> {"l", "stable cooperator frequency"},
     PlotRange -> {0, All}, ImageSize -> 250]];
GraphicsRow[panel /@ {1, 4, 6}, ImageSize -> 800]'''),
    X("Black line: replicator equation (averaged gradient). Orange points: agent-based model, one run each. "
      "The dotted line marks where N - l drops below k."),
    S("3. Density dependence (K&S Fig. 7)"),
    X("With K sites and death rate d the population settles at K(1 - d) individuals. Empty sites contribute "
      "nothing, like defectors, so a neighbouring site holds a cooperator with probability q(1 - d), where q "
      "is the cooperator frequency among individuals; equilibria in q are x*/(1 - d). Parameters as in K&S "
      "Fig. 7: N = 8, c = 0.2."),
    I(r'''nn = 8; c = 0.2; ds = Subdivide[0., 0.95, 95]; dSim = {0.1, 0.3, 0.5, 0.65, 0.75, 0.85};
ddPanel[k_] := Module[{b = MakeBenefit["threshold", "k" -> k], crit, sims},
   crit = CriticalDeathRates[b, nn, c];
   sims = Table[{d, MeanLast[SimulateDensityDependent[b, nn, c, d, "K" -> 2000, "Generations" -> 500,
         "q0" -> 0.9, "Seed" -> Round[100 d]]["x"], 100]}, {d, dSim}];
   Show[
     ListLinePlot[Transpose[{ds, DensityDependentOutcome[b, nn, c, #, 0.9] & /@ ds}], PlotStyle -> Black],
     ListPlot[sims, PlotStyle -> Orange, PlotMarkers -> {Automatic, 8}],
     Graphics[{Gray, Dotted, Line[{{#, 0}, {#, 1}}] & /@ Select[Values[crit], NumericQ]}],
     PlotLabel -> "k = " <> ToString[k] <> "   " <> ToString[crit],
     AxesLabel -> {"death rate d", "cooperator frequency"}, PlotRange -> {0, 1.05}, ImageSize -> 360]];
GraphicsRow[ddPanel /@ {1, 4}, ImageSize -> 780]'''),
    X("For k = 1 cooperation rises as density falls and then fixes. For k > 1 it rises, fixes once d passes "
      "dFix = 1 - x_s, and then collapses abruptly. dCollapse = 1 - x_u is where even an all-cooperator "
      "population falls below the unstable point; a population starting at q0 = 0.9 collapses slightly "
      "earlier, where 0.9(1 - d) < x_u. The population sits at K(1 - d) in the simulation, and the "
      "cooperator frequency fluctuates around the prediction:"),
    I(r'''b4 = MakeBenefit["threshold", "k" -> 4];
r = SimulateDensityDependent[b4, 8, 0.2, 0.3, "K" -> 2000, "Generations" -> 800, "q0" -> 0.9, "Seed" -> 0];
GraphicsRow[{
  ListLinePlot[r["n"], AxesLabel -> {"generation", "population size"},
    Epilog -> {Gray, Dotted, Line[{{0, 1400}, {800, 1400}}]}],
  ListLinePlot[r["x"], AxesLabel -> {"generation", "cooperator frequency"},
    Epilog -> {Gray, Dotted, Line[{{0, #}, {800, #}}] &[DensityDependentOutcome[b4, 8, 0.2, 0.3, 0.9]]}]},
  ImageSize -> 760]'''),
]

# --------------------------------------------------------------------------- 05
nb5 = [
    T("5. Chuang, Rivoire & Leibler (2009, 2010): Simpson's paradox and a saturating benefit"),
    X("Mathematica version of tutorials/05_chuang_simpson_and_saturation.ipynb. Producers make an "
      "autoinducer that induces chloramphenicol resistance in everyone; nonproducers do not. Datasets "
      "(extracted from the vector graphics of the PDFs): data/chuang2009_fig2a_subpopulations.csv, "
      "data/chuang2009_fig3a_global_change.csv and data/chuang2010_growth_vs_autoinducer_fig3b.csv."),
    I(SETUP),
    S("2009: producers lose inside every group"),
    X("Within each mixture (a single well-mixed culture, i.e. one very large group) the producer fraction "
      "falls: point 1 of the primer's intuitive explanation."),
    I(r'''d = ReadCSVRows["../data/chuang2009_fig2a_subpopulations.csv"];
p = #["p_initial"] & /@ d; w = #["growth_w"] & /@ d; dp = (#["p_final"] - #["p_initial"]) & /@ d;
inner = Pick[dp, (0.05 < # < 0.95) & /@ p];
{"subpopulations" -> Length[d], "fraction with dp < 0" -> N[Count[inner, _?Negative]/Length[inner]],
 "median dp" -> Median[inner]}'''),
    I(r'''GraphicsRow[{
  ListPlot[Transpose[{p, w}], AxesLabel -> {"initial producer fraction p", "growth w"}],
  ListPlot[Transpose[{p, dp}], AxesLabel -> {"initial producer fraction p", "within-group change dp"},
    Epilog -> {Gray, Line[{{0, 0}, {1, 0}}]}]}, ImageSize -> 760]'''),
    S("How nonlinear is the benefit?"),
    X("A single culture is one large group, so its growth traces the benefit curve directly (FitBenefitCurve "
      "with a large n)."),
    I(r'''nB = 100;
ranked = CompareModels[FitBenefitCurve[nB p, w, nB, #] &];
TableForm[{#["kind"], #["deltaAIC"], #["fit"]["params"]} & /@ ranked,
  TableHeadings -> {None, {"benefit", "\[CapitalDelta]AIC", "parameters"}}]'''),
    I(r'''Show[ListPlot[Transpose[{p, w}], PlotStyle -> Gray],
  Plot[Evaluate[Table[With[{f = r["fit"]}, f["params"]["y0"] + f["params"]["A"] f["benefit"][nB q, nB]], {r, ranked}]],
    {q, 0, 1}, PlotLegends -> (#["kind"] & /@ ranked)],
  AxesLabel -> {"producer fraction p", "growth w"}]'''),
    X("The benefit is only weakly sigmoid: statistically better than linear, but close to it. With one large "
      "group and a near-linear benefit, the theory predicts that producers decline, and they do."),
    S("Simpson's paradox: random small groups"),
    X("Producers increased globally only when cultures were founded by a few cells (Poisson mean λ): "
      "the random-group model with random group size. From the Fig. 2A curves alone (a smooth fit of w(p) "
      "and of the within-group change dp(p)), GlobalChangePoisson predicts the global change for each "
      "λ with no free parameters, to compare with Fig. 3A."),
    I(r'''best = First[ranked]["fit"];
W = Function[q, best["params"]["y0"] + best["params"]["A"] best["benefit"][nB q, nB]];
coef = LeastSquares[Transpose[{p (1 - p), p^2 (1 - p)}], dp];
DP = Function[q, q (1 - q) (coef[[1]] + coef[[2]] q)];
g = ReadCSVRows["../data/chuang2009_fig3a_global_change.csv"];
TableForm[{#["poisson_mean_lambda"], #["delta_p_global"], GlobalChangePoisson[W, DP, #["poisson_mean_lambda"]]} & /@ g,
  TableHeadings -> {None, {"\[Lambda]", "observed", "predicted"}}]'''),
    I(r'''lams = 10^Subdivide[Log10[1.5], Log10[300.], 40];
Show[
  ListLogLinearPlot[Transpose[{lams, GlobalChangePoisson[W, DP, #] & /@ lams}], Joined -> True],
  ListLogLinearPlot[{#["poisson_mean_lambda"], #["delta_p_global"]} & /@ g, PlotStyle -> Red,
    PlotMarkers -> {Automatic, 10}],
  AxesLabel -> {"mean founders per group, \[Lambda]", "global change in producers"}, PlotRange -> All]'''),
    X("The prediction has the right shape: a large gain with few founders, a sign change near "
      "λ ≈ 10-20, and a loss with many. It underestimates the magnitude, plausibly because real "
      "founding compositions were more variable than the binomial 50:50 draw assumed here. Note for the "
      "primer: Chuang et al. 2009 show Simpson's paradox with a near-linear benefit and producers rising "
      "towards fixation, not a sigmoid benefit or stable coexistence."),
    S("2010: a saturating benefit reverses selection"),
    X("In the 2010 paper nonproducers were made more sensitive to the autoinducer (extra rhlR). The growth "
      "response to autoinducer is the benefit function in signal units. Fit a Hill curve to each strain and "
      "chloramphenicol level:"),
    I(r'''r = ReadCSVRows["../data/chuang2010_growth_vs_autoinducer_fig3b.csv"];
groups = GatherBy[r, {#["strain"], #["Cm_ug_per_ml"]} &];
hillFits = Table[
   With[{data = {Log10[#["autoinducer_M"]], 1000 #["growth_rate_per_min"]} & /@ grp},
     NonlinearModelFit[data, y0 + A/(1 + 10^(hn (l50 - L))),
       {{y0, Min[data[[All, 2]]]}, {A, Max[data[[All, 2]]] - Min[data[[All, 2]]]}, {l50, -6}, {hn, 1}}, L]],
   {grp, groups}];
TableForm[MapThread[{#1[[1]]["strain"], #1[[1]]["Cm_ug_per_ml"], ScientificForm[10^(l50 /. #2["BestFitParameters"]), 2],
     hn /. #2["BestFitParameters"]} &, {groups, hillFits}],
  TableHeadings -> {None, {"strain", "Cm", "EC50 (M)", "Hill n"}}]'''),
    I(r'''Show[
  ListLogLinearPlot[Table[{#["autoinducer_M"], 1000 #["growth_rate_per_min"]} & /@ grp, {grp, groups}],
    PlotMarkers -> Automatic,
    PlotLegends -> (#[[1]]["strain"] <> ", Cm " <> ToString[#[[1]]["Cm_ug_per_ml"]] & /@ groups)],
  LogLinearPlot[Evaluate[Table[f[Log10[aa]], {f, hillFits}]], {aa, 10^-9, 10^-4}],
  Graphics[{Opacity[0.08], Magenta, Rectangle[{Log[3*^-7], 0}, {Log[3*^-5], 9}]}],
  AxesLabel -> {"autoinducer (M)", "growth rate (\[Times]10^-3 /min)"}, PlotRange -> All]'''),
    X("Both strains respond roughly hyperbolically (Hill n ≈ 1), but the extra-rhlR half-saturation "
      "point is 50-100× lower. Over the autoinducer range cells actually experienced (shaded), the "
      "extra-rhlR benefit is already saturated (concave, h → 0), while the control benefit is still "
      "rising almost linearly. In one large group a saturated benefit gives producers no advantage, and the "
      "2010 paper found that producers then declined globally (their Fig. 2C). The shape of the benefit "
      "function, not relatedness alone, decided the direction of selection."),
]


# --------------------------------------------------------------------------- writing
def wl_string(s):
    out = []
    for ch in s:
        if ch == "\\":
            out.append("\\\\")
        elif ch == '"':
            out.append('\\"')
        elif ch == "\n":
            out.append("\\n")
        elif ord(ch) > 127:
            out.append("\\:%04x" % ord(ch))
        else:
            out.append(ch)
    return '"' + "".join(out) + '"'


def notebook(cells):
    body = ",\n".join(f"Cell[{wl_string(text)}, {wl_string(style)}]" for style, text in cells)
    return ("(* Content-type: application/vnd.wolfram.mathematica *)\n"
            "(* Generated by dev/make_mathematica.py from the nlpgg repository; edit the generator, not this file. *)\n\n"
            "Notebook[{\n" + body + "\n},\nWindowSize -> {900, 800},\nStyleDefinitions -> \"Default.nb\"\n]\n")


def check(cells, name):
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from wlparse import parse_all
    except Exception:
        return
    for k, (style, text) in enumerate(cells):
        if style == "Input":
            try:
                parse_all(text)
            except Exception as e:
                raise SystemExit(f"{name}: syntax error in input cell {k}: {e}\n{text}")


NOTEBOOKS = {
    "01_nonlinear_pgg_basics.nb": nb1,
    "02_fitting_mixed_population_data.nb": nb2,
    "03_gore2009_reanalysis.nb": nb3,
    "04_wellmixed_karolyi_scheuring.nb": nb4,
    "05_chuang_simpson_and_saturation.nb": nb5,
}

if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for name, cells in NOTEBOOKS.items():
        check(cells, name)
        (OUT / name).write_text(notebook(cells), encoding="ascii")
        print("wrote", OUT / name, sum(1 for s, _ in cells if s == "Input"), "input cells")
