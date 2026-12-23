# Turnkey Guide: Official R2R-CE / RxR-CE Val-Unseen & Physical ROS 2 Robot Video Capture

This guide documents the two optional last-mile steps to extend the already-complete **396-episode** real-3D cloud benchmark (240-run 10-model pure-visual PointNav + 96-run official R2R-CE v1.3 on `17DRP5sb8fy` + 60-run unseen 3-house HM3D v0.2) with (1) full 11-scene licensed Matterport3D **R2R-CE Val-Unseen** numbers and (2) a **1–2 minute physical robot video** for ICML Supplementary Material.

---

## Part 1: Running Full 11-Scene Official R2R-CE / RxR-CE `val_unseen`

The official `R2R_VLNCE_v1-3` episode annotations (`val_unseen.json.gz`, 1,839 episodes across 11 held-out houses) are publicly distributed, while the 90 full Matterport3D `.glb` building scans require signing the free academic Matterport3D Terms of Use.

### Step 1.1: Obtain Licensed Matterport3D Scans
1. Download and sign the academic Matterport3D Terms of Use form from [https://niessner.github.io/Matterport/](https://niessner.github.io/Matterport/) and email it to `matterport3d@googlegroups.com` (typically approved within 24–48 hours with a personal `download_mp.py` script).
2. Download ONLY the 11 `val_unseen` scans in Habitat `.glb` format (~2.2 GB total, ~5 minutes):
```bash
for SCAN in 2azQ1b91cZZ 8194nk5LbLH EU6Fwq7SyZv oLBMNvg9in8 pLe4wQe7qrG QUCTc6BB5sX TbHJrupSAjP X7HyMhZNoso x8F5xyUWy9e Z6MFQCViBuw zsNo4HB9uLZ; do
  python2 download_mp.py --task habitat --id $SCAN -o data/scene_datasets/mp3d/
done
```
3. Download the official `R2R_VLNCE_v1-3.zip` (3 MB) if not already extracted:
```bash
pip install gdown
gdown 1T9SjqZWyR2PCLSXYkFckfDeIs6Un0Rjm -O R2R_VLNCE_v1-3.zip
unzip R2R_VLNCE_v1-3.zip -d data/datasets/
```

### Step 1.2: Run 1-Command Turnkey `val_unseen` Evaluation
Our evaluator enforces **strict official R2R-CE rules** (pure natural language only, zero GPS/compass, explicit VLM `STOP` required, 3.0 m success radius, computing **SR, OSR, SPL, NE, TL, S2 Calls, Tokens, Duty Cycle, and USD Cost**):
```bash
export OPENROUTER_API_KEY="sk-or-..."
PYTHONPATH=. python scripts/run_r2r_ce_benchmark.py \
  --benchmark r2rce \
  --episodes-gz data/datasets/R2R_VLNCE_v1-3/val_unseen/val_unseen.json.gz \
  --scenes-dir data/scene_datasets/mp3d \
  --models deepseek-v4.1-flash,glm-5.3-flash \
  --modes ours,baseline \
  --max-episodes 100 \
  --max-s2-calls 20 \
  --max-budget-usd 3.0 \
  --output results/r2rce_val_unseen_100.json
```
*(Estimated API cost for 100 paired episodes × 2 models = 400 runs: **~\$1.20 USD**; wall time ~25 min with 2 parallel terminals.)*

---

## Part 2: Recording a 1–2 Minute Real Robot Supplementary Video (TurtleBot 4 / Unitree Go2)

### Hardware Bill of Materials (Minimum Setup)
- **Robot**: TurtleBot 4 (Create 3 base + Raspberry Pi 4 / Jetson Orin) **OR** Unitree Go2 (Air/Pro/EDU with `unitree_ros2` sport bridge) **OR** any differential-drive ROS 2 UGV.
- **RGB-D Sensor**: Intel RealSense D435i / D455 (or OAK-D / ZED2i), mounted level at 0.35–1.0 m height facing forward.
- **Compute & Network**: Laptop or Jetson Orin on Wi-Fi with ROS 2 Humble/Jazzy (`rclpy`) and outbound HTTPS to OpenRouter (`OPENROUTER_API_KEY`) or a local vLLM/llama-server endpoint.
- **Third-Person Camera**: Any smartphone or GoPro on a tripod/handheld gimbal filming the hallway/room.

### Step 2.1: Start Robot Base & Aligned RGB-D Camera
```bash
source /opt/ros/humble/setup.bash
# Terminal 1 — RealSense aligned RGB-D (640x480 @ 30 Hz)
ros2 launch realsense2_camera rs_launch.py align_depth.enable:=true rgb_camera.profile:=640x480x30 depth_module.profile:=640x480x30

# Verify all 3 required topics are publishing:
ros2 topic hz /camera/color/image_raw /camera/aligned_depth_to_color/image_raw /odom
```
*(For Unitree Go2, launch `unitree_ros2` high-level sport bridge so `/cmd_vel` and `/utlidar/robot_odom` are live, and use `ros2/params_unitree_go2.yaml`.)*

### Step 2.2: Run `Adaptive α*` Closed-Loop Navigation & Record Telemetry
1. Start third-person phone/GoPro recording (frame the doorway/corridor + a researcher holding a cardboard box ready to step into the path mid-run for the S0 emergency reflex clip!).
2. Launch our turnkey ROS 2 runner (includes built-in 0.38 m hardware depth interlock + 450 ms watchdog + `Ctrl-C` e-stop):
```bash
export OPENROUTER_API_KEY="sk-or-..."
PYTHONPATH=. python ros2/run_real_robot.py \
  --config ros2/params_turtlebot4.yaml \
  --instruction "Exit the lab room through the open doorway, turn left down the corridor, and stop in front of the green chair." \
  --lookahead-mode adaptive \
  --record-dir runs/real_demo_ours
```
3. *(Optional for side-by-side comparison)*: Repeat the exact same start pose with `--lookahead-mode none` (or synchronous stop-and-think) into `runs/real_demo_sync` so reviewers visually see the stop-and-wait freezes vs. smooth continuous motion!
4. **Dynamic S0 Safety Reflex Clip**: Halfway down the corridor, place a cardboard box or step 0.40 m in front of the moving robot. The hardware + S0 verifier halts the robot in `<50 ms`, preempts any in-flight S2 request, and autonomously plans a `BACKTRACK` / `TURN_TO_ANGLE` recovery.

### Step 2.3: Composite the ICML Supplementary HUD Video
Render the recorded real-robot telemetry (`runs/real_demo_ours`) directly into a crisp H.264 MP4 with live HUD overlays (active S1 skill, $\alpha^*$ & $\hat{\mu}$ gauge, S2 async indicator, duty cycle %, and optional synchronized third-person clip):
```bash
PYTHONPATH=. python scripts/render_supp_video.py \
  --from-real-run runs/real_demo_ours \
  --third-person-video runs/phone_clip.mp4 \
  --output media/real_robot_icml_supp.mp4
```
Keep the final ICML Supplementary MP4 under **50 MB** and **90–120 seconds** (1080p or 720p H.264, `yuv420p`), highlighting: (a) smooth non-blocking locomotion during 1–4 s cloud calls, (b) `<50 ms` S0 obstacle preemption & recovery, and (c) real-time $\alpha^*$ lookahead adaptation.
