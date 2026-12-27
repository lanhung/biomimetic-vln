# Fair-baseline protocol, validation plan and first results

Status: code drafted and tested; **no live VLM has been run under this protocol yet**. All results below come from a
rule that never looks at an image. `paper/main.tex` and the README claims have not been changed.

## 1. What was unmatched, and the fix

| Condition | Submitted baseline | Submitted "ours" | Matched protocol (all methods) |
|---|---|---|---|
| S2 call budget | 18 | 14 | 60, including cancelled speculative calls |
| Simulated time budget | none | 200 s | 120 s, including API latency |
| Distance per forward command | 0.40 m for a 0.55 m command | up to 3.5 m | 0.55 m steps travel 0.55 m; long skills still end within 0.15 m of target |
| Cruise speed | 0.45 m/s | 0.55 m/s | 0.55 m/s |
| S0 emergency stop | off (0.05 m) | 0.48 m | 0.48 m |
| Broken or truncated model output | the word "STOP" in the text ends the episode | geometric fallback | same geometric fallback, counted as invalid |
| Full-frame image size | 448x336 | mosaic (640x480 in ablations) | 640x480 |
| Previous choices shown to the model | not in the text history | in memory | shown to all |
| Cancelled speculative calls | n/a | not counted (143 on top of 958) | counted in calls, tokens and cost |
| Latency | added to simulated time | wall clock, so host speed mattered | measured latency replayed on the simulated clock |

At 18 calls the submitted baseline can travel at most about 7.6 m. Three of the ten routes need more than that in a
straight line, so it could not succeed on them whatever the model did.

The old behaviour is still the default in the library. The runner exposes it as `legacy_baseline` and `legacy_ours`.

### Baselines

- `sync_skill` (**primary**): same prompt rules, skills, S0/S1 and budgets as ours, but synchronous, with 4 full frames
  and full text history. It differs from ours only in the three claimed components.
- `microstep`: the submitted stop-and-think agent under matched conditions. It still has a different action space, so
  it cannot isolate the three components.
- `compass_rule` policy: fixed if/else rules on the goal compass and depth sectors. **No image, no VLM.**
- `stand_still` policy: never moves.
- One-factor variants: `sync_plus_async`, `ours_minus_async`, `ours_minus_mosaic`, and `ours_fifo12` (FIFO memory
  with the same 12 nodes; the submitted FIFO ablation had 3 against 12).

### Not fixed by this protocol

- The goal hint says "ARRIVED AT GOAL ... Output STOP", and episodes end automatically inside 1.5 m. Success therefore
  does not test the decision to stop. `--strict-stop` removes the automatic ending, not the hint.
- Held-out routes come from two buildings only. Results cannot be generalised to unseen buildings.

## 2. Validation plan

Rules here are fixed before any live run. Changes after seeing live results must be listed as deviations.

| Stage | What | Pass condition | Status |
|---|---|---|---|
| 1 | Unit tests | all pass | **done**, 26/26 |
| 2 | Captured requests, all 9 variants, no network | same model, temperature, token cap; only intended text and images differ | **done** |
| 3 | Rule controls on real scenes: 10 original + 100 held-out routes | deterministic; every route reachable within the matched budget | **done**, section 3 |
| 4 | Live pilot: 10 original routes, 2 cheap models, `microstep`, `sync_skill`, `ours` | invalid outputs < 10%, API errors < 2%, call cap ends < 5% of runs. Not used for claims | needs an API key |
| 5 | Confirmatory: 100 held-out routes, 3 models, same 3 variants, 1 repeat | decision rules below | needs an API key |
| 6 | One-factor variants on the same routes | only if stage 5 supports a difference | not started |

**Primary outcome:** success within 1.5 m, `ours` minus `sync_skill`, averaged over models within each route.
**Test:** two-sided sign-flip over routes, alpha 0.05, with a route bootstrap 95% CI. Models and repeats never count as
extra routes. **Secondary (Holm-corrected):** `ours` vs `microstep`; `ours` vs `ours@compass_rule`; time on routes both
solve; billed tokens; blocked steps.

| Result | What may be claimed |
|---|---|
| ours > sync_skill, p < 0.05 | the three components together improve success under matched conditions |
| ours vs sync_skill inconclusive | no success claim; report the CI. Efficiency claims only if their own test holds |
| ours not better than `ours@compass_rule` | no claim that the VLM contributes to navigation on these routes |
| only ours vs microstep significant | longer skills help; this is not evidence for the three components |

**Power:** if 25% of routes are discordant, 100 routes detect a difference of about 14 points with 80% power. Smaller
effects need more routes, and preferably more buildings.

**Exclusions:** none by outcome. A run with API errors is repeated and both are reported. The analysis script refuses
duplicates and unequal route sets.

**Cost estimate** from the per-call prices logged in this repository (about $0.0002-0.0004 on the cheap models) and
about 35 calls per run: stage 4 about $1; stage 5 about $10-20. `--max-budget-usd` is a hard stop per process.

```bash
# stage 4, one model (repeat for the second)
PYTHONPATH=. python scripts/run_fair_benchmark.py --policy deepseek-v4.1-flash --variants microstep sync_skill ours --scenes-dir <glb dir> --max-budget-usd 1 --output results/fair/pilot_deepseek.json
```

## 3. Results so far (no VLM)

`compass_rule`, 1.1 s fixed latency unless stated. It ignores images and memory, so mosaic and memory variants cannot
differ here. These runs validate the benchmark; they say nothing about how good the VLM agent is.

### Original 10 routes

| Policy | submitted baseline settings | submitted "ours" settings | matched microstep | matched sync_skill | matched ours |
|---|---|---|---|---|---|
| compass_rule | 3/10 | 7/10 | 4/10 | 6/10 | 7/10 |
| stand_still | 0/10 | 0/10 | 0/10 | 0/10 | 0/10 |
| 10 VLMs, submitted logs | 28/100, best model 4/10 | 59/100, best model 7/10 | not run | not run | not run |

- **No VLM beats the image-free rule** under the submitted "ours" settings: four models tie at 7/10, six score lower.
- The submitted settings alone produce a 3/10 to 7/10 gap for the same rule, close to the published 28% to 59%.

### 100 held-out routes (60 castle, 40 apartment)

| Comparison (compass_rule) | Success | Difference [95% CI] | Routes better / worse | p |
|---|---|---|---|---|
| submitted ours vs submitted baseline | 31% vs 14% | +17 [+8, +26] | 20 / 3 | 0.0005 |
| matched ours vs matched microstep | 35% vs 24% | +11 [+3, +19] | 15 / 4 | 0.019 |
| **matched ours vs sync_skill, 1.1 s** | 35% vs 27% | +8 [+3, +14] | 8 / 0 | 0.008 |
| matched ours vs sync_skill, 3 s | 35% vs 27% | +8 [+1, +15] | 10 / 2 | 0.039 |
| matched ours vs sync_skill, 10 s | 20% vs 22% | -2 [-8, +4] | 4 / 6 | 0.75 |

p-values are uncorrected. Under submitted settings, 31 of the 100 routes are impossible for the baseline; under matched
settings none are.

- **Matching the conditions shrinks the gap** over the micro-step baseline from 17 to 11 points.
- **The remaining +8 over `sync_skill` is not evidence of better planning.** All 73 `sync_skill` failures ended with
  the rule circling within 1 m of one spot. Moving during the wait shifts the pose and broke that loop on 8 routes. A
  VLM may or may not loop this way, so stage 5 must report loops.
- **Async did not hold up as latency grew.** On routes both solve, ours minus `sync_skill` was -2.2 s at 1.1 s latency
  (p = 0.06), +3.2 s at 3 s (p = 0.24) and +4.7 s at 10 s (p = 0.18). A possible cause, not yet tested: turn angles
  are computed from the pose at request time but applied to the pose at arrival (`start_skill(active_command, pose)`).
- The held-out set is harder than the original ten (35% vs 70% for the same rule). Original start poses face the first
  waypoint of the shortest path; held-out ones do not.

### Checks

- 135 runs repeated on the final code: 135 identical.
- Apartment routes use a graph geodesic, within 10% of habitat-sim on all ten original routes. This affects SPL only.
- `legacy_ours` replays latency on the simulated clock, so it is not a bit-exact rerun of the submitted wall-clock runs.
- Rendering used Open3D 0.19.0; 0.20 crashes here without a Vulkan driver.

## 4. Reproduce

Scenes and `test.json.gz` are in Habitat's public `habitat-test-scenes.zip`.

```bash
PYTHONPATH=. python scripts/prepare_fair_routes.py --pointnav-test <test.json.gz>
PYTHONPATH=. python scripts/run_fair_benchmark.py --policy compass_rule --episodes results/fair/routes_heldout.json --variants legacy_baseline legacy_ours microstep sync_skill ours --scenes-dir <glb dir> --output results/fair/rerun.json
PYTHONPATH=. python scripts/analyze_fair_benchmark.py results/fair/rerun.json --by-scene
```

Use `--shard i/n` with separate output files to run in parallel. Per-call logs are left out of the saved control files.
