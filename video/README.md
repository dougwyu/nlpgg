# Video series: nonlinear public goods games

Working material for a three-episode explainer aimed at microbiologists and behavioural ecologists.

1. **The model** (storyboard here)
2. **Testing against data** (outline only)
3. **Designing the study** (outline only)

| file | content |
|---|---|
| `episode1_storyboard.html` | Sketched storyboard for episode 1: 11 frames, draft narration, on-screen text and motion notes. Open it in a browser after downloading (see below). |
| `make_storyboard.py`, `storyboard.css` | Redraw the storyboard. The curves are computed from the model (groups of 10, logistic benefit with h = 0.5 and s = 10, cost 0.15), giving the barrier at 0.36, the stable mixture at 0.64 and a critical cost of 0.18. |
| `../data/macnulty2011_fig1d_success.csv` | Wolf hunting success for 1 to 15 hunters, read from MacNulty et al. (2011) Fig. 1d. |

## Getting the files

GitHub does not display the storyboard or the video. Either use **Code → Download ZIP** on the
repository's front page, or open each file's page and click the **Download raw file** arrow at
the top right. Right-clicking a file name and saving the link saves a GitHub web page, not the
file.

## Decisions so far

- Scene 3 keeps a schematic S-shaped benefit curve and says it is a generalisation. The real curves go to episode 2.
- Groups of 10 for the main example; "average step height" for the vertical axis until the cost line appears.
- Fixed types versus mixed strategies is introduced in episode 2.

## Real curves (for episode 2)

- Wolves: success rises from 0.02 with one hunter to 0.10 with four, then falls to 0.02 at fifteen.
- Yeast: with Gore et al.'s growth exponent of 0.15, the first cooperator in a group of 10 gives 0.71 of full growth and every later one adds less than 0.08.

A 26-second animation of Hardin's staircase bending into these two curves exists as a Claude Motion artifact; export it as MP4 and save it here as `scene3_real_curves.mp4`.
