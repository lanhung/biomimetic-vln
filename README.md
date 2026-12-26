# Foveate, Predict, and Schedule: Risk-Aware Asynchronous Test-Time Compute and Visual Allocation for Embodied VLMs

[![Tests](https://img.shields.io/badge/tests-12%2F12%20passing-brightgreen)](#reproducing-all-experiments--paper-figures)
[![Real 3D Benchmark](https://img.shields.io/badge/3D%20Scans-18%20Buildings%20(506%20Cloud%20Eps)-blue)](#headline-results-240-live-cloud-real-3d-episodes-no-waypoint-oracle)
[![Paper](https://img.shields.io/badge/paper-ICML--Ready%20PDF%20(14%20pages)-red)](paper/main.pdf)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Official implementation, reproducible real-3D photogrammetry benchmark suite (**506 live cloud episodes across 18 scanned buildings**: Habitat, official R2R-CE v1.3 including all 11 licensed Matterport3D `val_unseen` houses, and unseen HM3D v0.2), ROS 2 physical-robot deployment kit, supplementary HUD video ([`media/biomimetic_vln_supp_demo.mp4`](media/biomimetic_vln_supp_demo.mp4)), compiled manuscript ([`paper/main.pdf`](paper/main.pdf)), and **one-click Overleaf LaTeX package** ([`paper/overleaf_biomimetic_vln.zip`](paper/overleaf_biomimetic_vln.zip)) for **Biomimetic S2–S1–S0 with Risk-Aware Adaptive Lookahead Scheduling ($\alpha^*$)**.

---

## Key Contributions

1. **Online Risk-Aware Adaptive Lookahead Scheduling (`biomimetic_vln/core/adaptive_scheduler.py`)**:
   - Formulates anticipatory System-2 (S2) invocation under stochastic cloud latency $L \sim F_L$ and Poisson preemption hazard $\mu$ as an exact conditional-risk Newsvendor optimization (**Theorem 1**) with a Dvoretzky–Kiefer–Wolfowitz (DKW) $\tilde{O}(\sqrt{N})$ online regret bound (**Theorem 2**).
   - Across 15 stochastic $(L, \mu)$ regimes (50 seeds each), reduces mean operational risk to **8.17 s** (within **1.5%** of the hindsight oracle's **8.04 s**), outperforming every fixed lookahead heuristic (**9.12–9.78 s**) and cutting wasted preempted S2 calls by **68.8%** (`35.9% → 11.2%`).
2. **Edge Foveated Visual Token Allocation (`biomimetic_vln/core/foveated_vision.py`)**:
   - Compresses raw RGB-D frames into a $112\times 112$ peripheral view + Top-2 $224\times 224$ depth-discontinuity/saliency foveal ROIs + 3-sector metric clearances in `<2 ms`.
   - Cuts 720p/1080p dynamic-ViT tokens by **88.0%–94.6%** and accelerates live edge VLM inference by **2.88×** (`Qwen2.5-VL-3B`) and **2.23×** (`Qwen3-VL-2B`).
3. **Surprise-Driven Three-Tier $O(1)$ Bounded Memory (`biomimetic_vln/core/memory_manager.py`)**:
   - Sensory ($\le 1$ image frame) + Working ring buffer ($N=3$) + Surprise-gated ($s_t > 0.6$) text-only Episodic Topological Graph ($M_{\max}=12$), guaranteeing $O(1)$ prompt complexity over 50+ steps (**Theorem 3**).
4. **20 Hz S1 Closed-Loop Skill Control + Sub-18 ms S0 Safety Reflex (`biomimetic_vln/models/s1_edge_controller.py`, `biomimetic_vln/core/predictive_verifier.py`)**:
   - Verifies live clearances against S2's `ExpectedOutcome` at 20 Hz, preempting sudden 3D obstacles in **5–18 ms** and cancelling stale in-flight S2 coroutines.
   - Cross-embodiment `BaseRobot` interface with real 3D Habitat/MP3D/HM3D photogrammetry (`Habitat3DRobotAdapter`) and production ROS 2 (`ROS2RobotAdapter`) with hardware S0 depth interlock, velocity clamp, and watchdog.

---

## Headline Results (240 Live Cloud Real-3D Episodes, No Waypoint Oracle)

Evaluated across **10 live open-weight and frontier multimodal VLMs** over **10 real 3D Habitat photogrammetry episodes** (`apartment_1`, `skokloster-castle`, `van-gogh-room`, 50% with mid-trajectory physical 3D dynamic obstacles) under **Pure Visual Compass navigation (no geodesic waypoint oracle)** — total API spend across all 240 runs: **\$10.77** (total spend across all 506 reported episodes: **\$11.75**).

| Model Backbone | Type / Scale | Base SR / SPL | **Ours SR / SPL** | Base → Ours Tokens | Base → Ours Duty (%) | Base → Ours Cost (USD) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **DeepSeek-V4.1-Flash** | CN Open (552B MoE) | 40% / 0.400 | **70% / 0.700** | 22,526 → **13,421** | 54.8 → **71.8** | \$0.0032 → **\$0.0019** |
| **GLM-5.3-Flash** | CN Open (Multimodal) | 30% / 0.300 | **70% / 0.693** | 23,177 → **12,345** | 50.6 → **65.8** | \$0.0027 → **\$0.0016** |
| **Kimi-K3.1-Pro** | CN Open (2.8T MoE) | 20% / 0.200 | **70% / 0.609** | 28,061 → **14,880** | 35.4 → **47.7** | \$0.0594 → **\$0.0428** |
| **DeepSeek-V4.1-CoT** | CN Open (CoT Low) | 0% / 0.000 | **70% / 0.658** | 9,325 → 21,434 | 14.7 → **41.9** | \$0.0024 → \$0.0053 |
| **Qwen3-VL-8B** | CN Open (8B Dense) | 20% / 0.200 | **50% / 0.500** | 21,999 → **13,806** | 55.3 → **64.7** | \$0.0053 → **\$0.0035** |
| **Qwen3-VL-30B** | CN Open (30B-A3B) | 30% / 0.267 | **50% / 0.488** | 21,573 → **12,952** | 36.4 → **39.6** | \$0.0036 → **\$0.0024** |
| **Qwen3-VL-235B** | CN Open (235B-A22B) | 20% / 0.200 | **40% / 0.396** | 23,134 → **15,133** | 33.3 → **37.3** | \$0.0053 → **\$0.0044** |
| **Claude Sonnet 5.6** | Frontier (Low Effort) | 40% / 0.400 | **60% / 0.592** | 29,604 → **19,260** | 28.1 → **43.7** | \$0.0848 → **\$0.0654** |
| **Claude Fable 5.2** | Frontier (Low Effort) | 40% / 0.400 | **60% / 0.593** | 26,686 → **19,587** | 28.7 → **36.3** | \$0.2488 → **\$0.2286** |
| **Claude Opus 5.6** | Frontier (Low Effort) | 40% / 0.400 | **50% / 0.497** | 28,791 → **24,913** | 29.0 → **35.2** | \$0.1479 → \$0.1502 |
| **Pooled ($n=100$)** | **10/10 Models Gain** | **28.0% / 0.277** | **59.0% / 0.573** ($p=0.0001$) | **23,488 → 16,773** ($p=0.0001$) | **36.6 → 48.4** ($p=0.0001$) | **\$0.0563 → \$0.0506** ($p=0.023$) |

### 6-Way Controlled Ablation (`DeepSeek-V4.1-Flash`, $n=10$ Real 3D Episodes, 0 Collisions)

| Variant | SR (%) | SPL | S2 Calls | Tokens | Time (s) | Duty Cycle (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline (Sync 4-Frame) | 40.0 | 0.400 | 15.4 | 22,526 | 28.7 | 54.8 |
| w/o Bounded Memory | 70.0 | 0.700 | 8.0 | 18,155 | 24.9 | 61.2 |
| w/o Predictive Async | 70.0 | 0.700 | 7.8 | 13,717 | 22.8 | 61.5 |
| Fixed Lookahead ($\alpha=0.45$) | 70.0 | 0.668 | 8.7 | 15,265 | 24.0 | 67.9 |
| w/o Foveated Vision (VGA) | 70.0 | 0.700 | 7.8 | 11,169 | 23.0 | 64.8 |
| **Ours (Full S2–S1–S0 + Adaptive $\alpha^*$)** | **70.0** | **0.700** | **7.6** | 13,421 | **21.5** | **71.8** |

---

## Generalization: Official R2R-CE v1.3 (Including All 11 Val-Unseen Houses) & Unseen HM3D v0.2 (266 Paired Runs)

- **Official R2R-CE v1.3 (Strict Zero GPS/Compass, 3.0 m radius, $\le 18$ S2 calls)**:
  - `17DRP5sb8fy` (24 paired eps × 2 models = 96 runs, \$0.32) + **All 11 Licensed Matterport3D `val_unseen` Houses** (5 unique trajectories/house = 55 paired eps = 110 runs on `DeepSeek-V4.1-Flash`, \$0.42):

| Model / Split | Method | OSR (%) | SR@3m (%) | Strict STOP SR (%) | NE (m) | Min-Dist (m) | Duty (%) | Tokens/ep | Blocked Steps |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **DeepSeek-V4.1 (`17DRP5`)** | Base → Ours | 41.7 → **54.2** | 33.3 → 33.3 | 4.2 → 0.0 | 4.87 → **4.60** | 3.60 → **3.27** | 58.2 → **63.7** | 25.5k → 30.5k | 16.8 → **6.8** |
| **GLM-5.3 (`17DRP5`)** | Base → Ours | 33.3 → **50.0** | 20.8 → **37.5** | 4.2 → 0.0 | 4.93 → **4.67** | 3.92 → **3.36** | 52.2 → **62.3** | 28.0k → **23.6k** | 16.1 → 28.2 |
| **Pooled `17DRP5` ($n=48$)** | Base → Ours | 37.5 → **52.1** ($p=0.066$) | 27.1 → **35.4** ($p=0.42$) | 4.2 → 0.0 | 4.90 → **4.64** ($p=0.32$) | 3.76 → **3.32** ($p=0.009$) | 55.2 → **63.0** ($p=0.0001$) | 26.7k → 27.0k | 16.4 → 17.5 |
| **DeepSeek (All 11 `val_unseen`, $n=55$)** | Base → Ours | 16.4 → **20.0** ($p=0.63$) | 10.9 → **14.6** ($p=0.73$) | 1.8 → 0.0 | **7.29** → 8.03 | 6.23 → **6.16** | 62.2 → **64.1** ($p=0.16$) | 25.4k → 31.9k | 76.1 → **42.1** (-44.7%) |
| *Single-floor `val_unseen` ($n=42$)* | Base → Ours | 14.3 → **19.0** | 9.5 → **16.7** | 2.4 → 0.0 | **7.73** → 8.65 | — | — | — | — |

- **Unseen HM3D v0.2 3-House Generalization** (`DeepSeek-V4.1-Flash`, 10 paired episodes/house = 60 runs, $4.5$–$10.5\,\text{m}$ geodesic, $r_{\text{goal}}=1.4\,\text{m}$, \$0.23 total spend):

| House | Base → Ours SR (%) | Base → Ours SPL | Base → Ours NE (m) | Base → Ours S2 Calls | Base → Ours Duty (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `00337-CFVBbU9Rsyb` (186 m²) | 30 → **40** | 0.300 → **0.386** | 4.68 → **4.26** | 17.7 → **15.5** | 56.5 → **65.4** |
| `00770-NBg5UqG3di3` (299 m²) | 10 → 10 | 0.100 → 0.100 | 4.97 → 5.26 | 19.5 → **18.3** | 54.7 → **61.7** |
| `00861-GLAQ4DNUx5U` (126 m²) | 10 → **20** | 0.100 → **0.173** | 4.47 → **3.80** | 19.2 → **18.4** | 53.5 → **57.9** |
| **Pooled ($n=30$)** | 16.7 → **23.3** ($p=0.62$) | 0.167 → **0.220** ($p=0.62$) | 4.71 → **4.44** ($p=0.41$) | 18.8 → **17.4** ($p=0.075$) | 54.9 → **61.6** ($p=0.006$) |

> **Honest takeaway**: Locomotion duty-cycle gains are positive across all 4 suites (18 real scanned buildings) and statistically significant on 3 of 4 ($p \le 0.006$). On harder long-horizon zero-compass R2R-CE (including all 11 licensed `val_unseen` houses) and unseen HM3D suites, OSR/SR improvements are directional ($p=0.42$–$0.73$), blocked-motion steps drop 44.7% on 11-house `val_unseen`, and zero-shot VLMs rarely issue an explicit `STOP` (Strict SR 0%–4.2%), motivating a dedicated lightweight stop critic as future work.

---

## Supplementary Video & ROS 2 Physical Deployment Kit

- **Supplementary Side-by-Side HUD Video**: [`media/biomimetic_vln_supp_demo.mp4`](media/biomimetic_vln_supp_demo.mp4) (82.2 s, 1280×720 H.264, live `apartment_1` dynamic-obstacle S0 preemption + official R2R-CE comparison).
- **Production ROS 2 Adapter & Runner**:
  - [`biomimetic_vln/adapters/ros2_robot_adapter.py`](biomimetic_vln/adapters/ros2_robot_adapter.py): RGB-D/odometry subscriber, clamped `/cmd_vel` publisher, 0.38 m hardware S0 depth interlock, 450 ms command watchdog, dead-man safety timeout, unit-tested via mock publisher (`biomimetic_vln/tests/test_ros2_adapter.py`).
  - [`ros2/run_real_robot.py`](ros2/run_real_robot.py) + configs [`ros2/params_turtlebot4.yaml`](ros2/params_turtlebot4.yaml) & [`ros2/params_unitree_go2.yaml`](ros2/params_unitree_go2.yaml): turnkey real-robot launcher with 10 Hz telemetry/RGB recording.
- **Full Step-by-Step Guide** (obtaining the 11 licensed Matterport3D `val_unseen` scans + running on TurtleBot 4 / Unitree Go2 + compositing the real-robot HUD video): [`docs/REAL_ROBOT_AND_R2RCE_GUIDE.md`](docs/REAL_ROBOT_AND_R2RCE_GUIDE.md).

---

## Reproducing All Experiments & Paper Figures

```bash
# 1. Run all 12 unit & theorem/ROS2 safety tests
PYTHONPATH=. python -m pytest -q

# 2. Verify Theorems 1 & 2 (15 stochastic latency-hazard regimes x 50 seeds + 80-seed regret)
PYTHONPATH=. python scripts/run_stochastic_scheduler_study.py

# 3. Run the 10-model OpenRouter real-3D Habitat benchmark (requires OPENROUTER_API_KEY)
PYTHONPATH=. python scripts/run_openrouter_benchmark.py --guidance-modes compass --max-budget-usd 15.0

# 4. Prepare & run Official R2R-CE v1.3 + Unseen HM3D v0.2 generalization benchmarks
PYTHONPATH=. python scripts/prepare_mp3d_hm3d_episodes.py
PYTHONPATH=. python scripts/run_r2r_ce_benchmark.py --benchmark r2rce --models deepseek-v4.1-flash,glm-5.3-flash --modes ours,baseline --max-episodes 24
PYTHONPATH=. python scripts/run_r2r_ce_benchmark.py --benchmark hm3d --models deepseek-v4.1-flash --modes ours,baseline --max-episodes 30

# 5. Aggregate statistics (95% bootstrap CIs + paired permutation tests) & regenerate all figures
PYTHONPATH=. python scripts/analyze_icml_results.py
PYTHONPATH=. python scripts/analyze_vlnce_hm3d.py

# 6. Render side-by-side supplementary HUD video (or composite a recorded real-robot run)
PYTHONPATH=. python scripts/render_supp_video.py
# Real robot: PYTHONPATH=. python scripts/render_supp_video.py --from-real-run runs/real_demo_ours --output media/real_demo.mp4

# 7. Compile the 14-page manuscript PDF
cd paper && pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```

## Citation

```bibtex
@article{hung2026foveate,
  title={Foveate, Predict, and Schedule: Risk-Aware Asynchronous Test-Time Compute and Visual Allocation for Embodied VLMs under Stochastic Physical Latency},
  author={Hung, Lan},
  year={2026},
  url={https://github.com/lanhung/biomimetic-vln}
}
```
