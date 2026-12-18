# Experimental CUDA decisions

This package runs alongside the frozen v2.1 evaluator. It does not modify the
generation loop, call a model, execute archived code or update the live knowledge
base. All commands run from the repository root. Use fresh output paths.

```bash
python -B -m unittest discover -s optimizer -t .
python -B verify_protocol.py
python -B -m optimizer.replay experiments/abc_v21_20261218 experiments/history.jsonl
export OPENBLAS_NUM_THREADS=1
python -B -m optimizer.pilot experiments/optpilot01
python -B -m optimizer.paired experiments/optpairs01
python -B -m optimizer.report experiments/optpilot01 experiments/optpairs01
```

The last two measurement commands require the existing CUDA Docker setup and
sm_120. Keep the GPU idle. A failed build, guard violation, numerical error or
invalid timing aborts the grid. Partial grids cannot be scored. Outputs under
experiments/ are local. The pilot uses one pinned fixture and the trusted repo
driver, five numerical cases, input and boundary guards, and paired CUDA events.
No sanitizer or NCU claim is implied.

## Decision boundaries

- Replay streams one session at a time. The current ratio winner and the next
  edit parent can differ if the kernel slowed down or the gain was marginal.
  A timeout or missing verification suspends optimization. Archived errors lack
  independent localization, so replay never invents a repair label.
- Source hints are heuristic. The executor proposes tile sizes or a guarded B
  load plan. The accumulator count is only a lower bound on register usage.
  Inspect ptxas output for the compiled variant. Proof keys must come from
  trusted checks, never the model. Release and credit are review helpers.
- Rank by min(second smallest reference, trailing reference median) divided
  by the fourth smallest kernel time. Use the current reference median until
  five prior measurements are available. Keep up to 30 previous medians within
  one environment. This score schedules retests only.
- The four families cross BK in {8,32} with two lane mappings. Each contains
  thread tiles 2x4, 4x4, 8x4 and 2x8. Fix the top four with one per family
  after five pairs each. Recompile and collect 30 fresh pairs for every
  candidate in a separately shuffled order. Score by median reference time
  divided by median kernel time. Confirmations use the same input suite.
- Exploratory equal-budget replay starts with 2x4 and 4x4. The fixed third
  tile is 8x4. The adaptive policy expands its chosen parent, skipping tried
  tiles. Both return the screen ratio winner. This finite-table comparison
  cannot estimate a full agent's generation success.
- The paired probe removes one semicolon, verifies the compiler diagnostic
  and compares exact restoration with the previous valid template. Each arm
  gets three fresh builds in randomized order. Report gains as one minus
  repair time divided by rollback time. The repair is known by construction.
  Analyze tile direction separately, always 2x4 to 4x4 with matching launch
  geometry. Require at least 3% consistent time change across three windows,
  at most 10% reference median drift and max/min at most 1.2 within every
  timing series. Review only. Never learn from the syntax error itself.

## Local pilot observations

RTX 5060 Laptop, 512 square FP32, CUDA 12.8.2 image. The 750 archived
sessions gave 1,500 intermediate decisions and 750 terminal decisions.
All 16 variants passed the fixture checks. None reached 0.80 on confirmation.
The best was 0.7196. Mean confirmed ratios for the four selected candidates
were 0.6353 for the proposed priority, 0.6353 for fastest kernel and 0.6145
for raw screen ratio. The first two selected the same set. Both three-step
policies returned the same winners, averaging 0.6145.

Restoration took less time than rollback in two families and more in two.
Each family exceeded the reference spread limit in at least one window.
All four tile comparisons abstained. Keep the threshold fixed. Further work
needs unseen near-threshold cases, naturally occurring localized faults,
and a separate equal-budget live model comparison. These exploratory data
do not establish a policy advantage or change the frozen study.
