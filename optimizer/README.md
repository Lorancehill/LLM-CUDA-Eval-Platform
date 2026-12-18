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

## One-step profile study

Run from the repo root with an idle sm_120 GPU, Docker and a working host
Nsight Compute installation with permission to collect performance counters.
Use new directory names on every run.

```bash
export OPENBLAS_NUM_THREADS=1
python -B -m optimizer.profile_study experiments/optprofile01
python -B -m optimizer.profile_report experiments/optprofile01
python -B -m optimizer.profile_repeat experiments/optprofile01 experiments/optprofile_repeat01
python -B -m optimizer.profile_retime experiments/optprofile01 experiments/optprofile_repeat01 experiments/optprofile_retime01
```

The explicit study command runs a host NCU pass on a Docker-built probe.
Only the hash-pinned template and driver are supported. Do not substitute
generated code or an archive binary. The probe skips two matmul launches
to profile random2. All five numerical cases and driver guards must pass.
Missing metrics or unexpected units stop the study. NCU duration is never
a predictor or label. Separate paired-event builds supply median kernel
time over 30 pairs. The two builds share kernel source and compiler flags,
but the profiler build omits cuBLAS and the timing loop.

Each 64x64 block starts at a 4x4 thread tile. Keep the parent, grow TM to
8 or switch the lane mapping on both axes. Train on BK 8 and 32 in both
mappings. Reserve BK 12, 16, 24 and 48 in both mappings for evaluation.
Use the nearest training parent under squared Euclidean distance after
scaling each feature by its training range with a floor of 0.05. Break ties
by training order. Transfer that parent's fractional time savings for each
action and require a prediction of at least 3% to edit. Static features
are log2(BK) and mapping. Hardware features are DRAM throughput, L2 hit
rate, SM throughput, achieved occupancy (as fractions), and shared-load
bank conflicts per shared-load wavefront. The combined model concatenates
both vectors. The fixed rule always grows TM.

The runner saves choices before collecting test timings. The report rebuilds
choices from raw CSV and training data before scoring. For each parent,
gain is 1 minus selected time divided by parent time. Regret is selected
time divided by the fastest of the three times minus 1. A slowdown counts
when gain is at most -3%. Mean values weight each parent equally.

### Exploratory results on RTX 5060 Laptop, 512 square FP32

| Rule | Mean gain | Reverse order, same choices | Mean regret, first run | Fastest | Slowdowns |
|---|---:|---:|---:|---:|---:|
| Fixed | 5.81% | 5.67% | 5.24% | 1/8 | 3/8 |
| Static | 6.78% | 6.72% | 4.04% | 3/8 | 2/8 |
| NCU | 8.56% | 8.58% | 1.98% | 5/8 | 1/8 |
| Combined | 8.45% | 8.49% | 2.06% | 5/8 | 1/8 |

A second NCU pass changed one coarse label. All eight hardware-only choices
repeated. The combined method changed one choice at BK 24, mapping 1, from
remap to grow. With repeated choices and reverse timings its gain was 8.26%.
The hardware-only advantage over static mostly came from BK 16. All rules
made the same harmful edit at BK 12, mapping 0 (6.7% slower on first timing).

These eight decisions share timings within each BK pair. The reverse run
remeasures the same cases. The split holds out BK values from this fit only.
One template family, one GPU and one size cannot establish generalization.
Kernel time savings exclude compilation, profiling and search overhead.
No live LLM comparison, independent generation claims or knowledge-base writes.
