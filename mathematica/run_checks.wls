(* Run every input cell of every tutorial notebook and collect all error messages.

   From a terminal, in this folder:      wolframscript -file run_checks.wls
   or from inside Mathematica:           Get["/full/path/to/nlpgg/mathematica/run_checks.wls"]

   It writes run_checks_log.txt in this folder: every cell, the messages it produced, and
   "ok" or "PROBLEM". Please send that file back (or attach it to a GitHub issue).
   Takes a few minutes: the simulations and the Gore fits are the slow cells.

   Written without access to Mathematica, like the notebooks themselves. If this script
   itself fails, the message it prints is just as useful. *)

Begin["NLPGGCheck`"];

dir = If[$InputFileName =!= "", DirectoryName[$InputFileName], NotebookDirectory[]];
SetDirectory[dir];
logFile = FileNameJoin[{dir, "run_checks_log.txt"}];
log = OpenWrite[logFile];
say[args___] := WriteString[log, Sequence @@ (ToString /@ {args}), "\n"];

(* messages go to the log as well as to the screen *)
oldMessages = $Messages;
$Messages = Append[$Messages, log];

nProblems = 0;

(* evaluate one piece of code as a notebook would (symbols in Global`), with a time limit *)
runCode[label_String, code_String] := Module[{flag = False, res, time},
  say["\n=== ", label, " ==="];
  say[code];
  say["--- messages (if any):"];
  time = First[AbsoluteTiming[
    res = CheckAbort[
      TimeConstrained[
        Check[Block[{$Context = "Global`"}, ToExpression[code]], flag = True; $Failed],
        900, flag = True; "TIMED OUT after 900 s"],
      flag = True; "ABORTED"]]];
  If[flag, nProblems++];
  say["--- ", If[flag, "PROBLEM", "ok"], "   ", Round[time, 0.1], " s   result: ",
    StringTake[ToString[Short[res, 2]], UpTo[300]]]];

say["NLPGG notebook check"];
say["Mathematica version: ", $Version];
say["Folder: ", dir];

say["\n=== loading NLPGG.wl ==="];
say["--- messages (if any):"];
Check[Get[FileNameJoin[{dir, "NLPGG.wl"}]],
  nProblems++; say["--- PROBLEM: messages while loading the package"]];

Do[
  (* each notebook starts from a clean set of user variables, as in a fresh session *)
  Quiet[Remove["Global`*"]];
  nb = Quiet[Get[file]];
  cells = Cases[nb, Cell[s_String, "Input", ___] :> s, Infinity];
  say["\n################ ", FileNameTake[file], ": ", Length[cells], " input cells"];
  If[cells === {},
    say["no plain-text input cells found (was this notebook re-saved from Mathematica?)"]];
  Do[runCode[FileNameTake[file] <> "  cell " <> ToString[i], cells[[i]]], {i, Length[cells]}],
  {file, Sort[FileNames["0*.nb", dir]]}];

say["\n################ finished: ", nProblems, " cell(s) or step(s) with problems"];
$Messages = oldMessages;
Close[log];
Print["Done: ", nProblems, " cell(s) with problems. Log written to ", logFile];

End[];
