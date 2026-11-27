(* ::Package:: *)

(* NLPGG: nonlinear public goods games - dynamics, fitting and diagnostics.
   Wolfram Language companion to the Python package nlpgg
   (https://github.com/dougwyu/nlpgg) and to Archetti, Scheuring & Yu,
   "A Primer on Nonlinear Public Goods" (in preparation).

   Load with   Get["NLPGG.wl"]   (or Get[FileNameJoin[{dir, "NLPGG.wl"}]]).

   Conventions (as in the Python package):
     x      frequency of cooperators
     n      group size (groups formed at random)
     b      benefit function, called as b[i, n] for i = 0..n cooperators, b[0, n] = 0, b[n, n] = 1
     c      cost of cooperating (cost/benefit ratio)
*)

BeginPackage["NLPGG`"];

(* ---------- benefits ---------- *)
BenefitLogistic::usage = "BenefitLogistic[i, n, h, s] is the normalised logistic benefit (manuscript Box 1): inflection h (fraction of the group), steepness s.";
BenefitLinear::usage = "BenefitLinear[i, n] = i/n, the N-person Prisoner's Dilemma.";
BenefitThreshold::usage = "BenefitThreshold[i, n, k] is 1 if at least k cooperate, else 0.";
BenefitPower::usage = "BenefitPower[i, n, alpha] = (i/n)^alpha (alpha < 1: diminishing returns, as in Gore et al. 2009).";
BenefitDoubleLogistic::usage = "BenefitDoubleLogistic[i, n, h1, s1, h2, s2, w] = w logistic(h1, s1) + (1 - w) logistic(h2, s2).";
MakeBenefit::usage = "MakeBenefit[kind, \"param\" -> value, ...] returns a benefit function b[i, n]. kind is \"logistic\" (h, s), \"linear\", \"threshold\" (k), \"power\" (alpha) or \"doubleLogistic\" (h1, s1, h2, s2, w).";

(* ---------- dynamics ---------- *)
BinomialRow::usage = "BinomialRow[m, x] gives the binomial probabilities p_{i,m}(x), i = 0..m.";
FitnessCooperator::usage = "FitnessCooperator[x, b, n, c] is the expected fitness of a cooperator W_C(x) (Eq. 2). x may be a number or a list.";
FitnessDefector::usage = "FitnessDefector[x, b, n] is the expected fitness of a defector W_D(x) (Eq. 3).";
MeanFitness::usage = "MeanFitness[x, b, n, c] is the mean fitness of the population, x W_C + (1 - x) W_D.";
BenefitGradient::usage = "BenefitGradient[x, b, n] is sum_i p_{i,n-1}(x) (b(i+1) - b(i)); the gradient of selection is this minus c.";
SelectionGradient::usage = "SelectionGradient[x, b, n, c] is beta(x) = W_C - W_D (Eq. 6).";
EquilibriaOf::usage = "EquilibriaOf[g] gives the rest points of dx/dt = x (1 - x) g(x) for a numerical function g, as a list of <|\"x\" -> .., \"stable\" -> ..|>.";
Equilibria::usage = "Equilibria[b, n, c] gives all rest points of the replicator dynamics, with their stability.";
StableInteriorEquilibria::usage = "StableInteriorEquilibria[b, n, c] gives the frequencies of stable coexistence (empty if none).";
CriticalCost::usage = "CriticalCost[b, n] is the largest cost at which cooperation is favoured anywhere (max of the benefit gradient).";
PhaseTable::usage = "PhaseTable[b, n, costs] gives the equilibria for each cost, as a list of associations.";
SimulateReplicator::usage = "SimulateReplicator[x0, b, n, c, tmax] integrates the replicator equation and returns x[t] as an InterpolatingFunction.";

(* ---------- fitting ---------- *)
FitMeanFitness::usage = "FitMeanFitness[x, w, n, kind, c] fits whole-population fitness of mixtures to w0 + A (sum_j p_{j,n}(x) b(j) - c x). kind is \"logistic\", \"power\" or \"linear\"; c is a number (fixed) or Automatic (estimated).";
FitTypeFitness::usage = "FitTypeFitness[x, wCoop, wDef, n, kind] jointly fits cooperator and defector fitness (w0 + A W_C, w0 + A W_D); this identifies c. Non-numeric entries (missing types) are dropped.";
FitBenefitCurve::usage = "FitBenefitCurve[i, y, n, kind] fits y = y0 + A b(i) to a benefit measured against the number of cooperators i.";
FitSummary::usage = "FitSummary[fit] gives a readable summary of a fit, including the implied equilibria when the cost is known.";
FittedEquilibria::usage = "FittedEquilibria[fit] or FittedEquilibria[fit, c] or FittedEquilibria[fit, c, n] gives the equilibria implied by a fit.";
CompareModels::usage = "CompareModels[fitFn, kinds] fits each benefit family with fitFn[kind] and ranks them by AIC. Returns a list of <|\"kind\", \"deltaAIC\", \"fit\"|>.";
ProfileGroupSize::usage = "ProfileGroupSize[fitFn, ns] refits for each group size with fitFn[n].";
ConclusionMap::usage = "ConclusionMap[b, ns, costs] classifies the outcome over group sizes and costs: 0 Tragedy, 1 stable coexistence, 2 cooperation fixes.";
ConclusionMapFromFits::usage = "ConclusionMapFromFits[fitFn, ns, costs] refits the benefit at each n with fitFn[n] and classifies the outcome over costs.";
ConclusionMapPlot::usage = "ConclusionMapPlot[map] draws a conclusion map (yellow: Tragedy, blue: coexistence, green: cooperation fixes).";

(* ---------- well-mixed model (Karolyi & Scheuring) ---------- *)
GroupSizeWeights::usage = "GroupSizeWeights[nGroup, l] gives {sizes, weights} for group size uniform on nGroup - l .. nGroup + l.";
GradientVariableN::usage = "GradientVariableN[x, b, c, sizes, weights] is the gradient when each focal's group size is drawn from sizes with the given weights.";
EquilibriaVariableN::usage = "EquilibriaVariableN[b, c, sizes, weights] gives the equilibria with variable group size.";
DensityDependentGradient::usage = "DensityDependentGradient[q, b, n, c, d] is beta(q (1 - d)): empty sites (fraction d) act like defectors.";
DensityDependentEquilibria::usage = "DensityDependentEquilibria[b, n, c, d] gives the equilibria in q (cooperator frequency among individuals) at death rate d.";
DensityDependentOutcome::usage = "DensityDependentOutcome[b, n, c, d, q0] gives the stable cooperator frequency reached from q0.";
CriticalDeathRates::usage = "CriticalDeathRates[b, n, c] gives <|\"dFix\" -> 1 - x_s, \"dCollapse\" -> 1 - x_u|>.";
SimulatePairwise::usage = "SimulatePairwise[b, nGroup, c, opts] runs the well-mixed pairwise-comparison model with no demes and returns the cooperator frequency per generation. Options: \"x0\", \"K\", \"s\", \"Generations\", \"l\", \"Seed\".";
SimulateDensityDependent::usage = "SimulateDensityDependent[b, nGroup, c, d, opts] runs the density-dependent model and returns <|\"x\" -> frequencies, \"n\" -> population sizes|>. Options: \"K\", \"s\", \"Generations\", \"q0\", \"Fill\", \"Seed\".";
MeanLast::usage = "MeanLast[list, k] is the mean of the last k entries.";

(* ---------- groups with few founders ---------- *)
GlobalChangePoisson::usage = "GlobalChangePoisson[w, dp, lambda, p0] is the expected global change in producer frequency when groups are founded by Poisson(lambda) individuals, groups grow by w[p] and producers change by dp[p] within groups.";

(* ---------- Gore et al. 2009 ---------- *)
$GoreAlpha::usage = "Exponent reported by Gore et al. (2009), 0.15.";
$GoreEps::usage = "Capture efficiency reported by Gore et al. (2009), 0.01.";
$GoreInvertaseCost::usage = "Growth cost of invertase expression (Gore et al. SI Fig. 5), 0.025.";
$GoreGlucoseBackground::usage = "Residual monosaccharides in 5% sucrose media (%), 0.0001.";
GorePayoffs::usage = "GorePayoffs[x, alpha, eps, c, g] gives {P_C, P_D} of the Gore et al. model (g = glucose in units of full hydrolysis).";
GoreGradient::usage = "GoreGradient[x, alpha, eps, c, g] = P_C - P_D.";
GoreFullGameGradient::usage = "GoreFullGameGradient[x, alpha, n, c, g] is the gradient of the full random-group game with b(i) = (g + (1 - g) i/n)^alpha.";
GoreEquilibrium::usage = "GoreEquilibrium[c, opts] gives the stable cooperator fraction. Options: \"Alpha\", \"Eps\", \"Glucose\", \"Model\" (\"mean-field\" or \"full\").";
GoreNLPGGEquivalent::usage = "GoreNLPGGEquivalent[alpha, eps] gives {b, n}: the nonlinear public goods game that Gore's model approximates.";
GoreCostFromEquilibrium::usage = "GoreCostFromEquilibrium[xeq, alpha, eps] gives the cost that puts the equilibrium at xeq.";
GoreHistidineCosts::usage = "GoreHistidineCosts[growthRows] gives <|histidine -> 1 - r_C/r_D|> from rows of growth_vs_histidine_supfig6.csv.";
GorePredictEquilibria::usage = "GorePredictEquilibria[eqRows, costs, {log10eps, alpha, kappa, log10G0}, model] predicts the equilibrium fraction for each row.";
GoreLogMisfit::usage = "GoreLogMisfit[eqRows, costs, theta, model] is the sum of squared log10 errors (extinct rows penalised only above the detection floor).";
GoreFitEquilibria::usage = "GoreFitEquilibria[eqRows, costs, fixed, model, start] fits {log10eps, alpha, kappa, log10G0}; fixed is an association of held parameters. Returns {params, misfit}.";

(* ---------- plots ---------- *)
GradientPlot::usage = "GradientPlot[b, n, c] plots the benefit gradient with the cost line and the equilibria (filled = stable).";
FitnessPlot::usage = "FitnessPlot[b, n, c] plots W_C, W_D and mean fitness against x.";

ReadCSVRows::usage = "ReadCSVRows[file] imports a CSV with a header row as a list of associations.";

Begin["`Private`"];

(* ======================================================================= *)
(* benefits                                                                *)
(* ======================================================================= *)

(* (l[i] - l[0])/(l[n] - l[0]), with l[j] = 1/(1 + Exp[s (h - j/n)]), simplifies exactly to
     sinh(s i/(2n)) cosh(s (1 - h)/2) / (sinh(s/2) cosh(s (i/n - h)/2)).
   The form below is evaluated in log space: it never divides by zero (the original did
   when the curve saturated at both ends for large s) and does not underflow. *)
logSinhPos[x_] := x + Log[(1. - Exp[-2 x])/2.];
logCoshAbs[x_] := Abs[x] + Log[(1. + Exp[-2 Abs[x]])/2.];

BenefitLogistic[i_, n_, h_, s_] :=
  Which[
    s < 10^-6, N[i/n],
    i == 0, 0.,
    i == n, 1.,
    True, N[Exp[logSinhPos[s i/(2 n)] - logSinhPos[s/2] +
      logCoshAbs[s (1 - h)/2] - logCoshAbs[s (i/n - h)/2]]]];

BenefitLinear[i_, n_] := N[i/n];

BenefitThreshold[i_, n_, k_] := N[UnitStep[i - k]];

BenefitPower[i_, n_, alpha_] := N[(i/n)^alpha];

BenefitDoubleLogistic[i_, n_, h1_, s1_, h2_, s2_, w_] :=
  w BenefitLogistic[i, n, h1, s1] + (1 - w) BenefitLogistic[i, n, h2, s2];

MakeBenefit[kind_String, opts___Rule] := Module[{p = Association[opts]},
  Switch[kind,
    "logistic", With[{h = p["h"], s = p["s"]}, BenefitLogistic[#1, #2, h, s] &],
    "linear", BenefitLinear[#1, #2] &,
    "threshold", With[{k = p["k"]}, BenefitThreshold[#1, #2, k] &],
    "power", With[{a = p["alpha"]}, BenefitPower[#1, #2, a] &],
    "doubleLogistic", With[{h1 = p["h1"], s1 = p["s1"], h2 = p["h2"], s2 = p["s2"], w = p["w"]},
      BenefitDoubleLogistic[#1, #2, h1, s1, h2, s2, w] &],
    _, Message[MakeBenefit::kind, kind]; $Failed]];
MakeBenefit::kind = "Unknown benefit kind `1`.";

bvals[b_, n_Integer] := N[Table[b[i, n], {i, 0, n}]];

(* ======================================================================= *)
(* dynamics                                                                *)
(* ======================================================================= *)

BinomialRow[m_Integer, x_?NumericQ] :=
  Which[
    x <= 0, N[UnitVector[m + 1, 1]],
    x >= 1, N[UnitVector[m + 1, m + 1]],
    (* in log space; underflow to 0 is the correct value for tiny terms, so only
       General::munfl is silenced here *)
    True, Quiet[N[Table[Exp[LogGamma[m + 1] - LogGamma[i + 1] - LogGamma[m - i + 1] +
      i Log[x] + (m - i) Log[1 - x]], {i, 0, m}]], General::munfl]];

(* rows of binomial probabilities on a regular grid, cached *)
binomMatrix[m_Integer, grid_Integer] := binomMatrix[m, grid] =
  (BinomialRow[m, #] & /@ Subdivide[0., 1., grid - 1]);

FitnessCooperator[x_?NumericQ, b_, n_Integer, c_] := BinomialRow[n - 1, x] . Rest[bvals[b, n]] - c;
FitnessCooperator[x_List, b_, n_Integer, c_] := With[{bv = Rest[bvals[b, n]]},
  (BinomialRow[n - 1, #] . bv - c) & /@ x];

FitnessDefector[x_?NumericQ, b_, n_Integer, ___] := BinomialRow[n - 1, x] . Most[bvals[b, n]];
FitnessDefector[x_List, b_, n_Integer, ___] := With[{bv = Most[bvals[b, n]]},
  (BinomialRow[n - 1, #] . bv) & /@ x];

MeanFitness[x_?NumericQ, b_, n_Integer, c_] := BinomialRow[n, x] . bvals[b, n] - c x;
MeanFitness[x_List, b_, n_Integer, c_] := With[{bv = bvals[b, n]},
  (BinomialRow[n, #] . bv - c #) & /@ x];

BenefitGradient[x_?NumericQ, b_, n_Integer] := BinomialRow[n - 1, x] . Differences[bvals[b, n]];
BenefitGradient[x_List, b_, n_Integer] := With[{db = Differences[bvals[b, n]]},
  (BinomialRow[n - 1, #] . db) & /@ x];

SelectionGradient[x_, b_, n_Integer, c_] := BenefitGradient[x, b, n] - c;

(* bisection on a bracket [a, b] with f(a) f(b) < 0; converges to ~1e-13 *)
bracketRoot[f_, a0_, b0_] := Module[{a = N[a0], b = N[b0], fa, m, fm, it = 0},
  fa = f[a];
  While[b - a > 10.^-13 && it < 200,
    m = (a + b)/2; fm = f[m]; it++;
    If[fm == 0., a = m; b = m,
      If[Sign[fm] == Sign[fa], a = m; fa = fm, b = m]]];
  (a + b)/2];

(* rest points from gradient values gs on grid xs; g is the numerical gradient for refinement *)
equilibriaFromGrid[xs_List, gs_List, g_] := Module[{idx, gn, interior},
  gn[zz_?NumericQ] := g[zz];
  (* scan every grid cell, including the first and the last: a root closer to 0 or 1 than
     one grid step must not be missed *)
  idx = Select[Range[1, Length[xs] - 1], ((# > 1 && gs[[#]] == 0.) || gs[[#]] gs[[# + 1]] < 0) &];
  interior = Map[
    Function[k,
      If[gs[[k]] == 0.,
        <|"x" -> xs[[k]], "stable" -> TrueQ[gs[[k - 1]] > 0 > gs[[k + 1]]]|>,
        <|"x" -> bracketRoot[gn, xs[[k]], xs[[k + 1]]],
          "stable" -> TrueQ[gs[[k]] > 0]|>]],
    idx];
  interior = Select[interior, 0 < #["x"] < 1 &];
  Join[{<|"x" -> 0., "stable" -> TrueQ[gs[[1]] < 0]|>}, interior,
    {<|"x" -> 1., "stable" -> TrueQ[gs[[-1]] > 0]|>}]];

EquilibriaOf[g_, grid_Integer : 2001] := Module[{xs = Subdivide[0., 1., grid - 1]},
  equilibriaFromGrid[xs, g /@ xs, g]];

Equilibria[b_, n_Integer, c_, grid_Integer : 2001] := Module[{db, xs, gs},
  db = Differences[bvals[b, n]];
  xs = Subdivide[0., 1., grid - 1];
  gs = binomMatrix[n - 1, grid] . db - c;
  equilibriaFromGrid[xs, gs, Function[z, BinomialRow[n - 1, z] . db - c]]];

StableInteriorEquilibria[b_, n_Integer, c_] :=
  Cases[Equilibria[b, n, c], e_ /; e["stable"] && 0 < e["x"] < 1 :> e["x"]];

CriticalCost[b_, n_Integer, grid_Integer : 2001] :=
  Max[binomMatrix[n - 1, grid] . Differences[bvals[b, n]]];

PhaseTable[b_, n_Integer, costs_List] := Table[
  With[{eqs = Equilibria[b, n, c]},
    <|"c" -> c,
      "stableInterior" -> Cases[eqs, e_ /; e["stable"] && 0 < e["x"] < 1 :> e["x"]],
      "unstableInterior" -> Cases[eqs, e_ /; ! e["stable"] && 0 < e["x"] < 1 :> e["x"]],
      "x0Stable" -> First[eqs]["stable"], "x1Stable" -> Last[eqs]["stable"]|>],
  {c, costs}];

SimulateReplicator[x0_, b_, n_Integer, c_, tmax_] := Module[{db, f, x, t},
  db = Differences[bvals[b, n]];
  f[z_?NumericQ] := z (1 - z) (BinomialRow[n - 1, z] . db - c);
  NDSolveValue[{x'[t] == f[x[t]], x[0] == x0}, x, {t, 0, tmax}]];

(* ======================================================================= *)
(* fitting                                                                 *)
(* ======================================================================= *)

families = <|
  "linear" -> <|"names" -> {}, "lo" -> {}, "hi" -> {}|>,
  "logistic" -> <|"names" -> {"h", "s"}, "lo" -> {-0.5, 0.001}, "hi" -> {1.5, 200.}|>,
  "power" -> <|"names" -> {"alpha"}, "lo" -> {0.001}, "hi" -> {10.}|>|>;

familyBenefit[kind_, theta_List] := Switch[kind,
  "linear", BenefitLinear[#1, #2] &,
  "logistic", With[{h = theta[[1]], s = theta[[2]]}, BenefitLogistic[#1, #2, h, s] &],
  "power", With[{a = theta[[1]]}, BenefitPower[#1, #2, a] &]];

(* least squares for y ~ w0 + A f, A > 0; returns {rss, {w0, A}} *)
linearPart[f_List, y_List] := Module[{X, coef, r},
  X = Transpose[{ConstantArray[1., Length[f]], f}];
  coef = LeastSquares[X, y];
  If[coef[[2]] <= 0,
    coef = {Mean[y], 10.^-9}];
  r = X . coef - y;
  {r . r, coef}];

(* Variable projection: minimise over the nonlinear parameters theta (box-bounded) with
   w0 and A solved exactly at each step.  featFn[theta] returns the feature vector f. *)
vpFit[featFn_, y_List, lo_List, hi_List] := Module[{k = Length[lo], vars, obj, sol, theta},
  If[k == 0, Return[{{}, linearPart[featFn[{}], y]}]];
  vars = Table[Unique["th"], {k}];
  obj[v : {__?NumericQ}] := First[linearPart[featFn[v], y]];
  sol = NMinimize[{obj[vars], And @@ Thread[lo <= vars <= hi]}, vars,
    Method -> {"NelderMead", "PostProcess" -> False}, MaxIterations -> 2000];
  theta = vars /. Last[sol];
  {theta, linearPart[featFn[theta], y]}];

(* standard errors from a central-difference Jacobian of the residuals *)
stdErrors[featFn_, y_List, theta_List, coef_List, rss_] := Module[
  {p, resid, k, m = Length[y], J, h, cov, dof},
  resid[pp_] := pp[[1]] + pp[[2]] featFn[Drop[pp, 2]] - y;
  p = Join[coef, theta];
  k = Length[p];
  J = Transpose[Table[
    h = 10.^-6 Max[1., Abs[p[[j]]]];
    (resid[ReplacePart[p, j -> p[[j]] + h]] - resid[ReplacePart[p, j -> p[[j]] - h]])/(2 h),
    {j, k}]];
  dof = Max[m - k, 1];
  cov = PseudoInverse[Transpose[J] . J] rss/dof;
  Sqrt[Abs[Diagonal[cov]]]];

aic[rss_, m_, k_] := m Log[Max[rss, 10.^-300]/m] + 2 k;

packFit[kind_, n_, names_, theta_, {rss_, coef_}, extraNames_, cFixed_, m_, featFn_, y_, dataKind_] :=
  Module[{allNames, se, params, k, fam},
    allNames = Join[extraNames, names];
    k = Length[coef] + Length[theta];
    se = stdErrors[featFn, y, theta, coef, rss];
    params = AssociationThread[allNames -> Join[coef, theta]];
    If[cFixed =!= Automatic, params["c"] = cFixed];
    fam = familyBenefit[kind, If[MemberQ[names, "c"], Most[theta], theta]];
    <|"kind" -> kind, "n" -> n, "dataKind" -> dataKind, "params" -> params,
      "stderr" -> AssociationThread[allNames -> se], "rss" -> rss, "nObs" -> m,
      "nParams" -> k, "AIC" -> aic[rss, m, k], "benefit" -> fam|>];

FitMeanFitness[x_List, w_List, n_Integer, kind_String : "logistic", c_ : Automatic] :=
  Module[{fam = families[kind], P, xs = N[x], y = N[w], fitC, lo, hi, names, featFn, res},
    fitC = (c === Automatic);
    P = BinomialRow[n, #] & /@ xs;
    names = Join[fam["names"], If[fitC, {"c"}, {}]];
    lo = Join[fam["lo"], If[fitC, {0.}, {}]];
    hi = Join[fam["hi"], If[fitC, {1.}, {}]];
    featFn = Function[th, Module[{tb, cc},
      tb = If[fitC, Most[th], th];
      cc = If[fitC, Last[th], c];
      P . bvals[familyBenefit[kind, tb], n] - cc xs]];
    res = vpFit[featFn, y, lo, hi];
    packFit[kind, n, names, res[[1]], res[[2]], {"w0", "A"}, c, Length[y], featFn, y, "mean-fitness"]];

FitTypeFitness[x_List, wCoop_List, wDef_List, n_Integer, kind_String : "logistic"] :=
  Module[{fam = families[kind], xs = N[x], mc, md, Pm, y, names, lo, hi, featFn, res},
    mc = NumericQ /@ wCoop; md = NumericQ /@ wDef;
    Pm = BinomialRow[n - 1, #] & /@ xs;
    y = N[Join[Pick[wCoop, mc], Pick[wDef, md]]];
    names = Join[fam["names"], {"c"}];
    lo = Join[fam["lo"], {0.}]; hi = Join[fam["hi"], {1.}];
    featFn = Function[th, Module[{bv, cc = Last[th]},
      bv = bvals[familyBenefit[kind, Most[th]], n];
      Join[Pick[Pm . Rest[bv] - cc, mc], Pick[Pm . Most[bv], md]]]];
    res = vpFit[featFn, y, lo, hi];
    packFit[kind, n, names, res[[1]], res[[2]], {"w0", "A"}, Automatic, Length[y], featFn, y,
      "type-specific-fitness"]];

FitBenefitCurve[i_List, y_List, n_Integer, kind_String : "logistic"] :=
  Module[{fam = families[kind], is = N[i], ys = N[y], featFn, res},
    featFn = Function[th, With[{bb = familyBenefit[kind, th]}, bb[#, n] & /@ is]];
    res = vpFit[featFn, ys, fam["lo"], fam["hi"]];
    packFit[kind, n, fam["names"], res[[1]], res[[2]], {"y0", "A"}, Automatic, Length[ys], featFn, ys,
      "benefit-curve"]];

FittedEquilibria[fit_Association, c_ : Automatic, n_ : Automatic] := Module[{cc, nn},
  cc = If[c === Automatic, Lookup[fit["params"], "c", Missing["NoCost"]], c];
  nn = If[n === Automatic, fit["n"], n];
  If[MatchQ[cc, _Missing], Missing["NoCost"], Equilibria[fit["benefit"], nn, cc]]];

FitSummary[fit_Association] := Module[{lines, eq},
  lines = {
    StringForm["`1` fit, benefit = `2`, n = `3`", fit["dataKind"], fit["kind"], fit["n"]],
    StringForm["  observations = `1`, parameters = `2`, RSS = `3`, AIC = `4`",
      fit["nObs"], fit["nParams"], NumberForm[fit["rss"], 4], NumberForm[fit["AIC"], {6, 2}]]};
  lines = Join[lines, KeyValueMap[
    StringForm["  `1` = `2`  (SE `3`)", #1, NumberForm[#2, 4],
      NumberForm[Lookup[fit["stderr"], #1, 0.], 2]] &, fit["params"]]];
  eq = FittedEquilibria[fit];
  If[! MatchQ[eq, _Missing],
    AppendTo[lines, StringForm["  equilibria: `1`",
      StringRiffle[(ToString[NumberForm[#["x"], 3]] <> If[#["stable"], " (stable)", " (unstable)"]) & /@ eq, ", "]]]];
  Column[lines]];

CompareModels[fitFn_, kinds_List : {"linear", "power", "logistic"}] := Module[{fits, best},
  fits = (# -> fitFn[#]) & /@ kinds;
  best = Min[#[[2]]["AIC"] & /@ fits];
  SortBy[<|"kind" -> #[[1]], "deltaAIC" -> #[[2]]["AIC"] - best, "fit" -> #[[2]]|> & /@ fits,
    #["deltaAIC"] &]];

ProfileGroupSize[fitFn_, ns_List] := fitFn /@ ns;

classify[b_, n_, c_] := Module[{eqs = Equilibria[b, n, c, 801]},
  Which[
    AnyTrue[eqs, #["stable"] && 0 < #["x"] < 1 &], 1,
    Last[eqs]["stable"], 2,
    True, 0]];

ConclusionMap[b_, ns_List, costs_List] :=
  <|"ns" -> ns, "costs" -> costs, "outcome" -> Table[classify[b, n, c], {n, ns}, {c, costs}]|>;

ConclusionMapFromFits[fitFn_, ns_List, costs_List] :=
  <|"ns" -> ns, "costs" -> costs,
    "outcome" -> Table[With[{bb = fitFn[n]["benefit"]}, Table[classify[bb, n, c], {c, costs}]], {n, ns}]|>;

ConclusionMapPlot[map_Association] := ArrayPlot[map["outcome"],
  ColorRules -> {0 -> RGBColor["#f2c14e"], 1 -> RGBColor["#5b8def"], 2 -> RGBColor["#9bd18b"]},
  DataReversed -> True, AspectRatio -> 1/2, Frame -> True,
  FrameTicks -> {
    {Table[{k, map["ns"][[k]]}, {k, Length[map["ns"]]}], None},
    {Table[{k, NumberForm[map["costs"][[k]], 2]}, {k, 1, Length[map["costs"]], Max[1, Floor[Length[map["costs"]]/6]]}], None}},
  FrameLabel -> {"cost of cooperation, c", "group size, n"},
  PlotLabel -> "yellow: Tragedy   blue: stable coexistence   green: cooperation fixes"];

(* ======================================================================= *)
(* well-mixed model of Karolyi & Scheuring                                 *)
(* ======================================================================= *)

GroupSizeWeights[nGroup_Integer, l_Integer : 0] := With[{sizes = Range[nGroup - l, nGroup + l]},
  {sizes, ConstantArray[1./Length[sizes], Length[sizes]]}];

GradientVariableN[x_, b_, c_, sizes_List, weights_List] :=
  Total[MapThread[#2 BenefitGradient[x, b, #1] &, {sizes, weights}]] - c;

EquilibriaVariableN[b_, c_, sizes_List, weights_List, grid_Integer : 2001] := Module[{xs, gs, dbs},
  xs = Subdivide[0., 1., grid - 1];
  dbs = Differences[bvals[b, #]] & /@ sizes;
  gs = Total[MapThread[#3 (binomMatrix[#1 - 1, grid] . #2) &, {sizes, dbs, weights}]] - c;
  equilibriaFromGrid[xs, gs,
    Function[z, Total[MapThread[#3 (BinomialRow[#1 - 1, z] . #2) &, {sizes, dbs, weights}]] - c]]];

DensityDependentGradient[q_, b_, n_Integer, c_, d_] := SelectionGradient[q (1 - d), b, n, c];

DensityDependentEquilibria[b_, n_Integer, c_, d_] :=
  EquilibriaOf[DensityDependentGradient[#, b, n, c, d] &];

DensityDependentOutcome[b_, n_Integer, c_, d_, q0_ : 0.5] := Module[{eqs, g0, cands},
  eqs = DensityDependentEquilibria[b, n, c, d];
  g0 = DensityDependentGradient[q0, b, n, c, d];
  Which[
    g0 > 0, cands = Cases[eqs, e_ /; e["stable"] && e["x"] >= q0 :> e["x"]];
      If[cands === {}, 1., Min[cands]],
    g0 < 0, cands = Cases[eqs, e_ /; e["stable"] && e["x"] <= q0 :> e["x"]];
      If[cands === {}, 0., Max[cands]],
    True, q0]];

CriticalDeathRates[b_, n_Integer, c_] := Module[{eqs, xs, xu},
  eqs = Select[Equilibria[b, n, c], 0 < #["x"] < 1 &];
  xs = Cases[eqs, e_ /; e["stable"] :> e["x"]];
  xu = Cases[eqs, e_ /; ! e["stable"] :> e["x"]];
  <|"dFix" -> If[xs === {}, Missing[], 1 - Last[xs]],
    "dCollapse" -> If[xu === {}, Missing[], 1 - First[xu]]|>];

MeanLast[list_List, k_Integer : 100] := Mean[Take[list, -Min[k, Length[list]]]];

(* neighbours: number of cooperators among m - 1 random others, for each focal *)
drawNeighbours[m_List, x_] := Module[{rules},
  rules = Flatten[Map[
    Function[sz, With[{pos = Flatten[Position[m, sz]]},
      Thread[pos -> RandomVariate[BinomialDistribution[sz - 1, x], Length[pos]]]]],
    Union[m]]];
  ReplacePart[ConstantArray[0, Length[m]], rules]];

payoffVector[coop_List, k_List, m_List, btab_, c_] :=
  MapThread[If[#1 == 1, btab[#3][[#2 + 2]] - c, btab[#3][[#2 + 1]]] &, {coop, k, m}];

Options[SimulatePairwise] = {"x0" -> 0.5, "K" -> 2000, "s" -> 0.6, "Generations" -> 200,
  "l" -> 0, "Seed" -> Automatic};

(* One generation = K/2 pairwise comparisons.  Each focal plays with its own nGroup - 1 random
   neighbours; one adopts the other's strategy with probability 1/2 + (s/2)(pi_j - pi_i)/Dpi
   (K&S Eq. 1).  Within a generation all comparisons use the composition at the start of the
   generation (binomial neighbourhoods); with K = 2000 this is indistinguishable from the
   one-at-a-time updating of the Python version. *)
SimulatePairwise[b_, nGroup_Integer, c_, OptionsPattern[]] := Module[
  {popK = OptionValue["K"], s = OptionValue["s"], l = OptionValue["l"], sizes, btab, dpi, pairs,
   nC, traj, x, ci, cj, mI, mJ, kI, kJ, piI, piJ, adopt},
  If[OptionValue["Seed"] =!= Automatic, SeedRandom[OptionValue["Seed"]]];
  sizes = Range[nGroup - l, nGroup + l];
  btab = AssociationThread[sizes -> (bvals[b, #] & /@ sizes)];
  dpi = Max[Flatten[Values[btab]]] - Min[Flatten[Values[btab]]] + c;
  pairs = Quotient[popK, 2];
  nC = Round[OptionValue["x0"] popK];
  traj = {N[nC/popK]};
  Do[
    If[0 < nC < popK,
      x = N[nC/popK];
      ci = RandomVariate[BernoulliDistribution[x], pairs];
      cj = RandomVariate[BernoulliDistribution[x], pairs];
      mI = If[l == 0, ConstantArray[nGroup, pairs], RandomChoice[sizes, pairs]];
      mJ = If[l == 0, ConstantArray[nGroup, pairs], RandomChoice[sizes, pairs]];
      kI = drawNeighbours[mI, x]; kJ = drawNeighbours[mJ, x];
      piI = payoffVector[ci, kI, mI, btab, c];
      piJ = payoffVector[cj, kJ, mJ, btab, c];
      adopt = UnitStep[0.5 + 0.5 s (piJ - piI)/dpi - RandomReal[1, pairs]];
      nC = Clip[nC + Total[(cj - ci) (2 adopt - 1)], {0, popK}]];
    AppendTo[traj, N[nC/popK]],
    {OptionValue["Generations"]}];
  traj];

Options[SimulateDensityDependent] = {"K" -> 5000, "s" -> 0.6, "Generations" -> 1000,
  "q0" -> 0.5, "Fill" -> 0.5, "Seed" -> Automatic};

(* K sites.  Each generation (n = population at its start): n pairwise comparisons, each focal
   collecting payoffs from nGroup - 1 random sites (empty sites contribute nothing); the winner's
   offspring settles if its random site was empty, probability (K - n)/K; then each individual
   alive at the start dies with probability d.  Expected change n(1 - n/K) - d n (K&S Eq. 17). *)
SimulateDensityDependent[b_, nGroup_Integer, c_, d_, OptionsPattern[]] := Module[
  {popK = OptionValue["K"], s = OptionValue["s"], bt, dpi, n0, nC, nD, xs, ns, n, q, occ,
   ci, cj, kI, kJ, piI, piJ, adopt, winC, settle, bC, bD, free, keepC},
  If[OptionValue["Seed"] =!= Automatic, SeedRandom[OptionValue["Seed"]]];
  bt = bvals[b, nGroup];
  dpi = Max[bt] - Min[bt] + c;
  n0 = Round[OptionValue["Fill"] popK];
  nC = Round[OptionValue["q0"] n0]; nD = n0 - nC;
  xs = {N[nC/Max[nC + nD, 1]]}; ns = {nC + nD};
  Do[
    n = nC + nD; bC = 0; bD = 0;
    If[n >= 2,
      q = N[nC/n]; occ = N[nC/popK];
      ci = RandomVariate[BernoulliDistribution[q], n];
      cj = RandomVariate[BernoulliDistribution[q], n];
      kI = RandomVariate[BinomialDistribution[nGroup - 1, occ], n];
      kJ = RandomVariate[BinomialDistribution[nGroup - 1, occ], n];
      piI = ci (bt[[kI + 2]] - c) + (1 - ci) bt[[kI + 1]];
      piJ = cj (bt[[kJ + 2]] - c) + (1 - cj) bt[[kJ + 1]];
      adopt = UnitStep[0.5 + 0.5 s (piJ - piI)/dpi - RandomReal[1, n]];
      winC = adopt cj + (1 - adopt) ci;
      settle = UnitStep[N[(popK - n)/popK] - RandomReal[1, n]];
      bC = Total[winC settle]; bD = Total[(1 - winC) settle];
      free = popK - n;
      If[bC + bD > free,
        keepC = RandomVariate[HypergeometricDistribution[free, bC, bC + bD]];
        bC = keepC; bD = free - keepC]];
    nC = nC - If[nC > 0, RandomVariate[BinomialDistribution[nC, d]], 0] + bC;
    nD = nD - If[nD > 0, RandomVariate[BinomialDistribution[nD, d]], 0] + bD;
    AppendTo[xs, N[nC/Max[nC + nD, 1]]]; AppendTo[ns, nC + nD],
    {OptionValue["Generations"]}];
  <|"x" -> xs, "n" -> ns|>];

(* ======================================================================= *)
(* groups with few founders (Simpson's paradox)                            *)
(* ======================================================================= *)

GlobalChangePoisson[w_, dp_, lambda_, p0_ : 0.5, nmax_ : Automatic] := Module[
  {nm, sizes, wN, num = 0., den = 0., pin = 0., k, pk, q, wq},
  nm = If[nmax === Automatic, Ceiling[lambda + 10 Sqrt[lambda] + 20], nmax];
  sizes = Range[nm];
  wN = N[PDF[PoissonDistribution[lambda], sizes]];
  wN = wN/Total[wN];
  Do[
    k = Range[0, sizes[[j]]];
    pk = N[PDF[BinomialDistribution[sizes[[j]], p0], k]];
    q = N[k/sizes[[j]]];
    wq = w /@ q;
    pin += wN[[j]] Total[pk q];
    num += wN[[j]] Total[pk wq (q + (dp /@ q))];
    den += wN[[j]] Total[pk wq],
    {j, Length[sizes]}];
  num/den - pin];

(* ======================================================================= *)
(* Gore, Youk & van Oudenaarden 2009                                       *)
(* ======================================================================= *)

$GoreAlpha = 0.15;
$GoreEps = 0.01;
$GoreInvertaseCost = 0.025;
$GoreGlucoseBackground = 0.0001;

GorePayoffs[x_, alpha_ : 0.15, eps_ : 0.01, c_ : 0, g_ : 0] :=
  {(g + (1 - g) (eps + x (1 - eps)))^alpha - c, (g + (1 - g) x (1 - eps))^alpha};

GoreGradient[x_, alpha_ : 0.15, eps_ : 0.01, c_ : 0, g_ : 0] :=
  Subtract @@ GorePayoffs[x, alpha, eps, c, g];

GoreFullGameGradient[x_, alpha_, n_Integer, c_, g_ : 0] :=
  SelectionGradient[x, Function[{i, m}, (g + (1 - g) i/m)^alpha], n, c];

Options[GoreEquilibrium] = {"Alpha" -> 0.15, "Eps" -> 0.01, "Glucose" -> 0, "Model" -> "mean-field"};

(* Compiled version of the mean-field case below: the same gradient, the same end-point
   tests and the same bisection to 1e-13, but about 10-20 times faster. The Gore fits call
   it hundreds of thousands of times. *)
goreMeanFieldEq = Compile[{{alpha, _Real}, {eps, _Real}, {c, _Real}, {g, _Real}},
  Module[{a = 1.*^-9, b = 1., fa = 0., fm = 0., m = 0., it = 0},
    fa = (g + (1. - g) (eps + a (1. - eps)))^alpha - c - (g + (1. - g) a (1. - eps))^alpha;
    If[fa <= 0., 0.,
      If[1. - c - (g + (1. - g) (1. - eps))^alpha >= 0., 1.,
        While[b - a > 1.*^-13 && it < 200,
          m = 0.5 (a + b);
          fm = (g + (1. - g) (eps + m (1. - eps)))^alpha - c - (g + (1. - g) m (1. - eps))^alpha;
          it++;
          If[fm == 0., a = m; b = m,
            If[Sign[fm] == Sign[fa], a = m; fa = fm, b = m]]];
        0.5 (a + b)]]]];

GoreEquilibrium[c_, OptionsPattern[]] := Module[
  {alpha = OptionValue["Alpha"], eps = OptionValue["Eps"], g = OptionValue["Glucose"], f, n, db, lo = 10.^-9, v},
  v = N[{alpha, eps, c, g}];
  If[OptionValue["Model"] === "mean-field" && MatchQ[v, {__Real}],
    goreMeanFieldEq @@ v,
    Switch[OptionValue["Model"],
      "mean-field", f[zz_?NumericQ] := N[GoreGradient[zz, alpha, eps, c, g]],
      "full",
        n = Max[2, Round[1/eps]];
        db = Differences[N[Table[(g + (1 - g) i/n)^alpha, {i, 0, n}]]];
        f[zz_?NumericQ] := BinomialRow[n - 1, zz] . db - c];
    Which[
      f[lo] <= 0, 0.,
      f[1.] >= 0, 1.,
      True, bracketRoot[f, lo, 1.]]]];

GoreNLPGGEquivalent[alpha_ : 0.15, eps_ : 0.01] :=
  {With[{a = alpha}, BenefitPower[#1, #2, a] &], Round[1/eps]};

GoreCostFromEquilibrium[xeq_, alpha_ : 0.15, eps_ : 0.01] := GoreGradient[xeq, alpha, eps, 0, 0];

GoreHistidineCosts[rows_List] := Module[{rD, coop},
  rD = Mean[Cases[rows, r_ /; r["strain"] == "cheater" :> r["growth_rate_per_hr"]]];
  coop = Cases[rows, r_ /; r["strain"] == "cooperator" :> {N[r["histidine_X"]], r["growth_rate_per_hr"]}];
  AssociationThread[coop[[All, 1]] -> (1 - coop[[All, 2]]/rD)]];

GorePredictEquilibria[eqRows_List, costs_Association, {l10eps_, alpha_, kappa_, l10G0_}, model_ : "mean-field"] :=
  Module[{eps = 10.^l10eps, g0 = 10.^l10G0},
    Table[
      GoreEquilibrium[$GoreInvertaseCost + kappa costs[N[r["histidine_X"]]],
        "Alpha" -> alpha, "Eps" -> eps, "Model" -> model,
        "Glucose" -> Min[(r["glucose_pct"] + $GoreGlucoseBackground)/g0, 1.]],
      {r, eqRows}]];

GoreLogMisfit[eqRows_List, costs_Association, theta_List, model_ : "mean-field", floor_ : 3*^-5] :=
  Module[{pr},
    pr = Max[#, 10.^-7] & /@ GorePredictEquilibria[eqRows, costs, theta, model];
    Total[MapThread[
      If[#2["extinct"] == 1,
        Max[0., Log10[#1] - Log10[floor]]^2,
        (Log10[#1] - Log10[#2["f_eq"]])^2] &, {pr, eqRows}]]];

GoreFitEquilibria[eqRows_List, costs_Association, fixed_Association : <||>, model_ : "mean-field",
    start_List : {-2., 0.15, 0.3, 0.}, maxIter_Integer : 3000] :=
  Module[{names = {"log10eps", "alpha", "kappa", "log10G0"}, st, free, vars, theta, bnd,
      clip, obj, sol},
    st = AssociationThread[names -> start];
    free = Select[names, ! KeyExistsQ[fixed, #] &];
    vars = Table[Unique["g"], {Length[free]}];
    theta[v_List] := Lookup[Join[fixed, AssociationThread[free -> v]], names];
    (* Physical bounds. log10eps in [-3, -0.5] keeps n = 1/eps between 3 and 1000 in the
       full model. The search is a seeded global one (differential evolution, then a local
       polish): local Nelder-Mead stalled on a plateau at misfit 514 on the Gore data.
       The start argument is not used by this search; it is kept so that calls do not change. *)
    bnd = <|"log10eps" -> {-3., -0.5}, "alpha" -> {0.01, 1.}, "kappa" -> {0.01, 10.},
      "log10G0" -> {-6., 1.}|>;
    (* In NMinimize, {x, lo, hi} only sets the region where the search starts; it does not
       keep x inside it. So every trial point is mapped into the bounds by reflection at the
       edges (a triangle wave: identity inside the bounds), and the mapped point is what is
       returned. Clipping instead made the misfit flat outside the bounds, and the search
       then stalled at a worse fit (19.6 instead of 14.4 for the mean-field model). *)
    clip[v_List] := MapThread[
      Function[{x, b}, With[{u = (x - b[[1]])/(b[[2]] - b[[1]])},
        With[{t = u - 2. Floor[u/2.]},
          b[[1]] + (b[[2]] - b[[1]]) If[t > 1., 2. - t, t]]]],
      {v, Lookup[bnd, free]}];
    (* a misfit that is complex or not finite counts as very bad, rather than stopping the search *)
    obj[v : {__?NumericQ}] := With[{m = GoreLogMisfit[eqRows, costs, theta[clip[v]], model]},
      If[NumericQ[m] && Element[m, Reals] && m < 10^10, m, 10^10]];
    SeedRandom[1];
    sol = NMinimize[{obj[vars], True}, Thread[{vars, Map[bnd[#][[1]] &, free], Map[bnd[#][[2]] &, free]}],
      Method -> "DifferentialEvolution", MaxIterations -> maxIter];
    {AssociationThread[names -> theta[clip[vars /. Last[sol]]]], First[sol]}];

(* ======================================================================= *)
(* plots and input                                                         *)
(* ======================================================================= *)

GradientPlot[b_, n_Integer, c_, opts___] := Module[{eqs = Equilibria[b, n, c]},
  Show[
    Plot[BenefitGradient[x, b, n], {x, 0, 1}, opts, PlotRange -> All],
    Plot[c, {x, 0, 1}, PlotStyle -> Directive[Gray, Dotted]],
    Graphics[{
      {Black, PointSize[0.025], Point[{#["x"], c} & /@ eqs]},
      {White, PointSize[0.015], Point[{#["x"], c} & /@ Select[eqs, ! #["stable"] &]]}}],
    AxesLabel -> {"x", "benefit gradient"}]];

FitnessPlot[b_, n_Integer, c_, opts___] := Plot[
  {FitnessCooperator[x, b, n, c], FitnessDefector[x, b, n], MeanFitness[x, b, n, c]}, {x, 0, 1}, opts,
  PlotLegends -> {"cooperators", "defectors", "mean"}, AxesLabel -> {"x", "fitness"}];

toNumber[v_] := v;
toNumber[v_String] := Which[
  StringMatchQ[v, RegularExpression["\\s*-?[0-9]*\\.?[0-9]+([eE][-+]?[0-9]+)?\\s*"]],
    ToExpression[StringReplace[StringTrim[v], {"e" -> "*^", "E" -> "*^"}]],
  True, v];

ReadCSVRows[file_String] := Module[{raw, head, k},
  raw = Import[file, "CSV"];
  head = First[raw];
  k = Length[head];
  (* the last column (source) may contain commas; keep the first k - 1 fields as they are *)
  Map[
    AssociationThread[head -> Join[toNumber /@ Take[#, k - 1], {StringRiffle[ToString /@ Drop[#, k - 1], ","]}]] &,
    Select[Rest[raw], Length[#] >= k &]]];

End[];
EndPackage[];
