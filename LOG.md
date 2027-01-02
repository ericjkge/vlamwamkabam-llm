# Project log

Notes for future agent sessions. Newest entries at the bottom of the Log section. Keep entries short and factual; mark anything unverified as such.

## Goal

Train an agentic VLA on a bimanual SO-101: a VLM that calls tools (Python, plan diff, memory diff) and writes `<motion>` reasoning, plus an action expert that conditions on it. The plan is in [PLAN.md](PLAN.md). (Until 2026-12-31 the project was a π1-style VLA with force sensing, planned in a Google Doc; that doc is no longer current.)

## Hardware

- Seeed SO-ARM101 bimanual kit: 2 leaders, 2 followers, one servo driver board per arm.
- Serial ports are in `ports.env` (read by `scripts/contact_log.py`).
- Cameras: 3 USB cameras, one overhead and one on each follower wrist. 1280x720 at 30 fps by default (see 2026-12-26).
- Grippers: rigid (flexible ones are in the kit, unused).
- Follower servos: STS3215-C018 (12V, 1/345) on all six joints. Not read off the sticker, but follower logs show 11.8-12.0 V and LeRobot/Seeed docs say the 12V (Pro) follower uses this variant throughout.
- C018 spec sheet (Feetech, 2023-07-20, via web search snippets, PDF not opened): stall 30 kg·cm at 2.7 A, Kt 11 kg·cm/A (about 1.08 N·m/A, so about 0.007 N·m per 6.5 mA current tick), no-load current 180 mA, rated 10 kg·cm at 900 mA. One retailer lists 1 Ω motor resistance, which looks wrong against 12 V / 2.7 A; unconfirmed.
- Leader servos: 7.4V STS3215 on a 5V supply, mixed gearing per LeRobot docs: joints 1 and 3 are 1/191 (C044), joint 2 is 1/345 (C001), joints 4-6 are 1/147 (C046).
- STS3215 telemetry units: voltage 0.1 V, current 6.5 mA/tick, load 0.1% of max (signed), position 0-4095.
- The PDF the user supplied is for the 7.4V C001 (Kt 7.8 kg·cm/A, 2.5 Ω); it applies to leader joint 2 only. Do not use those constants for the followers.

## Compute

About $5k total: roughly $500 on Modal, the rest on AWS. Setup details to come from the user.

## Repo state

- `scripts/contact_log.py`: bimanual teleop that logs follower position, speed, load, voltage, temperature, current and command to `logs/*.csv`. It records no camera frames.
- `assets/so101/`: URDF and STL meshes (official SO-ARM100 repo), loaded by LeRobot's `RobotKinematics` (placo) for `fk`.
- `calib/overhead_homography.json`: overhead camera to table plane, plus the right base's pose.
- `agent/`: `helpers.py` (pixel_to_world, world_to_pixel, fk, ik), `sandbox.py`, `tools.py` (tool schemas, system prompts, plan/memory edits), `prompt.py` (prompt builder), `prompts/system_demo.md` and `prompts/system_community.md`.
- `scripts/try_agent.py`: one agent step on the real rig with a stock VLM on OpenRouter (the robot does not move); runs save to `logs/try_agent/`.
- Arm calibration is done through the lerobot CLI; there is no calibration code here.
- The torque-estimation code and data from step 1 (`fit_dynamics.py`, `fit_kd.py`, the old `calib/` and `logs/`) were removed on 2027-01-01 and are in git history (commit f6808f5).

## Paper notes (design-relevant facts only)

Read in full on 2026-12-25 (body + appendices, references skipped). Text copies were in a scratch directory and will not persist; arXiv IDs are given so they can be fetched again.

**π0** (2410.24164)
- PaliGemma 3B backbone + 300M action expert (same depth, width 1024, mlp 4096); experts interact only through self-attention.
- Flow matching: noisy action = τ·A + (1−τ)·ε, target A − ε; τ sampled from Beta(1.5, 1) shifted to emphasise high noise, cutoff s = 0.999; 10 Euler steps at inference.
- Chunk H = 50. Blockwise causal mask: [images, text] → [state] → [actions]; prefix KV cached across denoising steps.
- Actions and state zero-padded to the largest robot (18 dims). Dataset weighting n^0.43 per task-robot pair.
- Temporal ensembling hurt; they execute chunks open-loop (25 of 50 steps at 50 Hz).
- π0-small (470M, no VLM init) was clearly worse, especially at language following.

**FAST** (2501.09747)
- Quantile-normalise (1st/99th → [−1, 1]), DCT per dimension, scale-and-round (scale 10), flatten low-frequency-first across dimensions, BPE (vocab 1024).
- About 30 tokens per arm per 1 s chunk regardless of control rate. FAST+ universal tokenizer is on HF as `physical-intelligence/fast`.
- Training: lr 5e-5 constant after 1k warmup, AdamW (0.9, 0.95), no weight decay, grad clip 1, EMA 0.999.

**π0.5** (2504.16054)
- Stage 1 (280k steps): FAST tokens only, no action expert. Stage 2 (80k steps): add a randomly initialised action expert, joint CE + flow loss with α = 10. No stop-gradient here.
- Inference: decode subtask text, then 10 flow steps conditioned on it.
- Web data mattered most for out-of-distribution objects and for the high-level subtask policy; cross-embodiment robot data mattered most for task success.
- Timestep injected via adaptive RMSNorm (not concatenated as in π0). State is discretised and fed as text.
- Image aug: random crop 95%, resize, rotate ±5°, colour jitter (0.3, 0.4, 0.5).

**Knowledge Insulation** (2505.23705)
- Single stage: backbone trained with CE on text + FAST tokens; action expert trained with flow matching; stop-gradient on the keys and values the expert reads from the backbone. Loss weight α = 1.
- FAST tokens and flow action tokens must not attend to each other.
- Freezing the backbone does not work (0% on their tasks). Naive binning as the backbone objective is worse than FAST.
- About 20% more compute per step, but converges as fast as π0-FAST (π0 needed 7.5× the steps).
- Works with text state or continuous state; special-token state was worse.

**RTC** (2506.07339)
- Inference-time: freeze the first d actions (inference delay), soft-mask the overlap with exponentially decaying weights, guide each denoising step with a clipped (β = 5) vector-Jacobian correction. About 2.5× cost per denoising step.
- Temporal ensembling triggered protective stops on real robots under added latency.
- π0.7 uses the training-time variant instead (simulated delays of 0-12 steps, no inference overhead).

**π\*0.6 / RECAP** (2511.14759)
- Value function: distributional, 201 bins, CE against Monte Carlo return. Reward −1 per step, 0 at success, large negative at failure; normalised to (−1, 0) per task by max episode length.
- Advantage: pre-training uses full return minus V(o_t); fine-tuning uses 50-step lookahead.
- Indicator "Advantage: positive/negative" as text after the subtask and before actions. Threshold per task so roughly 30% of data is positive in pre-training (40% for rollouts in fine-tuning). Dropped out 30% of the time, which enables CFG (β 1.5-2.5).
- Human corrections are forced positive. Each iteration fine-tunes from the pre-trained checkpoint, not the previous iteration.
- Beat AWR and PPO as policy extraction. Value function was a separate 670M model.

**π0.7** (2604.15483)
- Prompt: task, subtask, speed (episode length in 500-step bins), quality 1-5, mistake flag, control mode, optional subgoal images. Dropout: metadata 15% whole, 5% per field; subgoal images present in 25% of examples.
- At test time: quality 5, mistake false, speed at the 15th percentile of episode length; optional CFG on metadata (β 1.3-2.2).
- With metadata, more mixed-quality data helped; without it, more data hurt.
- State as a continuous linear projection (one token per history step). 448×448 images. 5 denoising steps, execute 15 or 25 of 50.

**Hi Robot** (2502.19417)
- Two separate PaliGemma models: a high-level VLM that maps images + user prompt to an atomic command (plus optional spoken reply), and π0 as the low-level policy. High level re-runs every 1 s or on user input.
- High-level training data: demos segmented into 1-3 s skill labels, then a large VLM writes plausible user prompts and interjections that would lead to each label (conditioned on images and prior skill labels). Without this synthetic data it ignored user constraints.
- A flat policy trained on the same synthetic data was worse than the hierarchy. GPT-4o as the high level was much worse than the fine-tuned VLM.
- With a human giving the commands, the low level was near-perfect, so failures were mostly high-level reasoning.

**MEM** (2603.03596)
- Short-term: video encoder made from the pre-trained ViT with no new parameters. Every 4th layer adds causal temporal attention across frames for the same patch; sinusoidal time embedding with e(0) = 0 so a single frame matches the original ViT exactly. Past-frame tokens are dropped at the top, so the backbone sees the same token count as one frame.
- Pre-trained with 6 frames at 1 s stride; extended to 18 frames / 54 s in post-training. Adding memory only in post-training was clearly worse.
- Long-term: high-level policy predicts the next subtask and an updated text memory from the previous memory. Labels come from an LLM summarising subtask annotations with success/failure flags, told to drop what is no longer needed. Concatenating raw past subtasks instead was much worse (repeated failed attempts at inference are out of distribution).
- State history as one linearly projected token per step, not text.
- Memory enables in-context adaptation (e.g. changing grasp after a miss) when trained on intervention data with the failed attempt kept in context.

**ExTra** (arXiv 2612.24864, "Camera is All You Need", Lund/NUS, Dec 2026; read in full incl. appendices)
- Core idea: on a compliant position-controlled arm, the command minus the reached position (the "command-reach disparity") encodes contact force: in quasi-static contact disparity ≈ -K⁻¹·τ_ext (K = joint stiffness).
- Labels matter more than inputs. Trained on commands: 40-65% (offset is millimetres, buried in centimetres of motion). Trained on reached positions: 3.8%, and torque-aware VLAs given measured torque still only 2.8%. A torque input cannot restore an offset the label lacks.
- ExTra: frozen VLA (π0.5) fine-tuned on reached positions + a separate 1.02M-parameter MLP residual that outputs the contact offset; command = reached plan + offset. π0.5 goes 40% -> 85% on four KUKA tasks; works on a UR5e from motor current too (42.5% -> 82.5%).
- Residual inputs: robot state, the VLA's motion plan relative to current position, and a 31-frame history of estimated external torque. It reads no images and not the current deflection. Target normalised per joint. Auxiliary head predicts the next 10 torque frames (weight 0.5). Zero-init output; Gaussian noise 0.1 on torque input, dropout 0.1. Corrects the first 20 of 50 plan steps; 10 executed before replanning at 15 Hz.
- Same residual on a command-trained base: 55% vs 81% on a reached-position base. Without any torque input the residual still gets CFR 0.72-0.84 offline, but 8/20 vs 15/20 on the robot.
- Why external torque and not the disparity or raw torque as input: in free motion the disparity also carries tracking lag, inertia and friction; raw joint torque is dominated by gravity, inertia and friction (58.3% vs 78.3% sensor external torque vs 83.3% their estimate). Disparity-as-input is argued, not tested directly.
- Estimator: rigid-body model + rotor inertia + viscous/Coulomb/Maxwell-slip friction + offset, linear in parameters; parameters AND current-to-torque drive gains identified together by constrained least squares from ~13 min (10.3 min on UR5e) of contact-free motion; runtime generalized momentum observer (no accelerations), 40 ms low-pass. With current only, gains are fixed up to a common scale, which input standardisation cancels. Current-based (UR5e) estimate is much noisier than the KUKA one (free-motion RMS 1.86 Nm, 39.8% false-contact rate) yet the method still worked.
- Limits they state: base and residual trained in two stages (joint training is future work, untested); shared residual uses a one-hot task input; demos were 60 per task, VR teleop, stiffness 1000 Nm/rad.
- For us (written when touch was planned; touch is cut as of 2027-01-01): (1) main action target should be reached follower positions with command-minus-reached as a separately normalised offset target; in LeRobot data `action` is the command and next `observation.state` is the reached position. (2) Free-motion identification could replace the known-weight Kt calibration and the separate friction fit. (3) SO-101 servos have no gravity compensation, so the raw disparity is even more gravity-contaminated than in the paper. (4) Community data has no current, so motor torque there would have to come from disparity x servo stiffness (P gain) before subtracting gravity, inertia and friction. (5) Our single-model version (torque in, offset out, one network) is the untested joint variant.

**π1** (PDF supplied by user, Dec 2026)
- Starts from text-only Qwen3 8B; ViT-g/16 trained from scratch with contrastive, captioning, action (ℓ1 + contrastive), grounding and dense-prediction objectives.
- One generation expert predicts action chunk and future video latents (frozen VAE) by flow matching. Asymmetric mask: video tokens attend to action tokens, never the reverse, so video is training-only. KI applies.
- Decoupled noise schedules: actions use the π0 beta schedule, video is heavily skewed to high noise. Shared time projection with zero-init per-layer offsets into RMSNorm. Video self-flow auxiliary loss.
- Advantage as a continuous quantile q ∈ [0, 1] (q = 0 is plain BC). Value expert on the same backbone learns V and Q with distributional TD.
- Visual memory: current frame + 5 previous at 1 Hz. Text memory with plan and object state, rewritten each step.
- Task-level reasoning every 1-2 s, motion-level every ~250 ms; action expert conditions on the latest motion-level text.
- Ablation order of importance on long tasks: action-native base > reasoning > video co-training ≈ advantage.

## Label notes

- Subtask segmentation is the root label: plan, memory and reasoning traces all derive from it.
- Community episodes are short (often one to three subtasks), so their plan and memory labels are nearly trivial. Long-horizon structure has to come from our own multi-step demos.
- Recovery episodes need plan and memory labels too, so the memory learns to handle retried subtasks (MEM's finding).

## Open items

- Inference hardware (see PLAN.md).

## Log

### 2026-12-24

- Read the π1 paper (body is pages 1-19, the rest is references), all three tabs of the plan doc, the Seeed kit page, the repo, and the C001 datasheet.
- User confirmed wrist camera placement, rigid grippers and the compute budget.
- Created this file.

### 2026-12-25

- Re-read the plan doc. Tasks are now: plug and unplug a cable; draw a smiley and wipe it from a whiteboard; pick-and-place without deformation.
- Read π0, FAST, π0.5, KI, RTC, π*0.6 and π0.7 in full; notes are in "Paper notes" above.
- Later the same day, at the user's request, also read Hi Robot and MEM in full.
- Still unread: Emergence of Human to Robot Transfer, Moravec's Paradox, PI Layer, RLT, PI API.

### 2026-12-25: Hub size check for SO-100/101 data
- Hub API listing (tags `so100`/`so101` plus name search) gives 21,280 candidate datasets. A random sample of 600: 528 had `meta/info.json`, 521 were SO arms by `robot_type` (`so_follower`, `so101_follower`, `so100`, `bi_so_follower`, ...), totalling 248 hours.
- Extrapolated: about 8,800 hours, or about 4,200 hours if datasets over 5 h are excluded (six datasets of 11–28 h dominate the sample, so the estimate is noisy). Median dataset is about 5 minutes.
- About 6% of sampled SO datasets are bimanual (12-dim action), roughly 1,000 hours extrapolated. Most have two cameras; action is 6-dim for single arm.
- Not checked: duplicates, junk/test recordings, task-string quality. `robot_type` in info.json is the reliable filter, not the tags.

### 2026-12-25: Vision-language dataset check
- Sampled a few hundred rows each and keyword-counted questions (rough): spatial / physical-property share was PixMo-AskModelAnything 12% / 1% (web screenshots, counting, OCR, 74-word answers; rejected), VQAv2 7-10% / 1%, GQA 33% / 1% (templated wording, short answers), RefSpatial nearly all spatial (multi-turn; not chosen).
- PhysObjects (https://iliad.stanford.edu/pg-vlm/): fragility, deformability, material, mass + container properties; 39.6K crowd + 417K automated annotations on EgoObjects images; download is a Google Drive link on that page. Not yet checked: annotation format, whether images are bundled, license. Not on the Hub.
- Skills only robot data can teach: judging state/success, multi-camera + history use, next-subtask choice, shapes as strokes.

### 2026-12-25: Step 1 started (rig readiness)
- `scripts/contact_log.py` rewritten: ports from `ports.env`, 2 read retries, per-servo status byte logged, fixed-deadline timing, added speed and command columns, `--passive` (read-only, no torque change) and `--seconds`. Passive 10 s test on both followers: 60.0 Hz, 0 failed reads, 0 late steps, read takes ~4 ms. Teleop mode not yet re-tested after the rewrite.
- Old 52 Hz rate was sleep overshoot accumulating (step itself took ~7 ms).
- Single-sample jumps in voltage and temperature (e.g. 27 -> 38 -> 27) persist with status byte 0 and no read error, only on servos 4-6, about 29 in 7,200 servo-samples. Looks like noise in the servo's own reading, not a comms fault. Position and current were clean. Neither field is used for force; median-filter if ever needed.
- Cameras: macOS lists three "USB HD Camera" (UVC VendorID 7749 ProductID 32802). OpenCV capture is blocked until VS Code is granted camera permission, so resolution and frame rate are still unchecked.
- Project renamed to `vlamwamkabam-llm` in pyproject; `.venv` rebuilt (old one pointed at the previous folder path).

### 2026-12-26: Cameras and power
- Cameras checked after granting VS Code camera permission (needed a full quit, not a window reload). OpenCV index 0 = overhead, 1 = right wrist, 2 = left wrist (confirmed by user), 3 = laptop FaceTime camera (ignore). Indices can change on replug.
- Each USB camera: default 1280x720 at 30 fps; 640x480 at 30 fps also works; 1920x1080 and 60 fps requests fall back to 720p30. All three together hold 30 fps at both 720p and 480p.
- Follower supplies changed from 12 V 2 A to 12 V 5 A (user, 2026-12-26). Same voltage, so no change to servo constants; higher current headroom means less voltage sag under load.

## 2026-12-26 — contact-free recording and first dynamics fit

- Recording: `logs/contact_20261226_082311.csv`, 15.9 min, 59.98 Hz, 0 failed reads, 0 status flags, 5 late steps (max gap 157 ms). Each arm joint covers 185–235° of range, 12–13 still poses of ≥ 2 s per arm.
- Fit script: `scripts/fit_dynamics.py <csv> [current|duty|phase]` (needs `uv run --with pin --with scipy`); URDF in `assets/`. Every 5th 30 s block held out; rows where the joint is still are left out of the fit.
- The servo's current reading is unsigned and far too small to be motor current (median 1–3 ticks while moving; datasheet no-load is ~28 ticks). Fitted gravity with Kt·I is 0.14× the URDF's. It behaves like supply-side current (motor current × PWM duty).
- Two alternatives agree with each other: PWM duty (the `load` register) × datasheet stall torque, and current ÷ duty × Kt. Both give gravity at 0.5–0.6× the URDF with shape correlation 0.97–0.99 on shoulder lift, elbow, wrist flex. The duty signal's fitted viscous term (0.55 N·m·s/rad) matches the back-EMF expected from the datasheet no-load speed (0.62).
- Held-out residual on moving samples, duty signal: 0.03–0.07 N·m per joint (R² 0.99, mostly back-EMF). On still samples 0.09–0.14 N·m (static friction band).
- Not explained: why gravity is 0.55× the URDF and not ≥ 1× (the real arm carries cameras). A known weight held at the gripper would settle the absolute scale.
- The `load` sign is opposite to the position direction on all joints; the script flips it.
- Decision (user): torque signal is PWM duty, not current. PLAN.md updated.
- K and D fit (`scripts/fit_kd.py`, 30 Hz, results in `calib/kd.json`): arm joints K = 4.1–7.8 N·m/rad, held-out R² 0.93–0.98, error 0.05–0.10 N·m. D is small and changes sign between joints, so it adds little. Gripper is weaker (R² 0.62–0.74). No saturation occurred in the recording, so the clip is untested.
- Gravity mismatch, looked into: split by direction, the duty torque follows URDF gravity at 0.76–1.05× when lifting and only 0.0–0.25× when lowering. The gears carry most of the load on the way down. Added a load-dependent gear friction term (μ·|gravity|·sign of velocity, fitted μ ≈ 0.4) to `fit_dynamics.py`; held-out error on shoulder lift fell from 0.067 to 0.035 N·m, elbow 0.042 to 0.033.
- After that, fitted gravity is still 0.55–0.64× the URDF (shape correlation 0.99–1.00). Fitted link inertia agrees with the URDF on shoulder lift, elbow and wrist flex (0.015 vs 0.015, 0.006–0.007 vs 0.007, 0.0009 vs 0.0010 kg·m²); shoulder pan is 1.6×. Inertia is weakly identified (it overlaps with the per-joint armature term), so this does not settle the torque scale. Open: either the torque scale is right and the URDF is heavier than the real arm, or the scale is low. A known weight in the gripper would decide it.
- Known-weight test (`logs/contact_20261226_095327.csv`, left arm, 62 g in the gripper, shoulder lift moved up and down; loaded 44–76 s, empty 88–110 s). Empty, the model's error on shoulder lift while moving is ±0.007 N·m. Loaded, the external torque estimate is 0.61–0.66× the weight's true torque when lifting and 0.20–0.22× when lowering. Lifting can only read high (gear friction adds), so the duty torque scale is low: one unit is about 1.7–2 real N·m. This matches the arm's own gravity coming out at 0.55–0.64× the URDF, so the URDF masses are about right and the scale factor is the whole mismatch. Cause not known (datasheet stall torque × duty underestimates torque at low duty).
- While the joint is still, the estimate is off by about 0.13 N·m either way (static friction); the 62 g weight is not visible there.
- Contact test (`logs/contact_20261226_100144.csv`, left arm then right). External torque rises on the expected joints: pressing down on the table shows on shoulder lift (+0.4) and, on the left arm, wrist flex (−0.5); pushing sideways shows on shoulder pan with the sign following the direction (−0.5 / +0.3 to +0.4); grasps show on the gripper (−0.15 to −1.45). At rest with no contact, shoulder lift and elbow sit at 0.1–0.2 either way (static friction), so contacts were 2–4× the resting error on the arm joints.
- Gripper: on the hard block it stops at 0.64 rad; torque peaked at −1.45 for about 1.5 s and then dropped to −0.58 and stayed there, which looks like the servo's overload protection. On the sponge it closes almost fully (0.06 rad) and torque builds gradually to −0.6 to −0.7. So hard and soft differ in where the gripper stops and how fast torque builds, not in the final torque.
- Step 1 sanity checks all pass, with two caveats: torque units are about 0.55× real N·m, and the estimate is blind to about 0.1–0.2 N·m while a joint is still.
- Cleanup: `fit_dynamics.py` now uses duty only (the `current` and `phase` options are gone) and writes `calib/dynamics.json`; `pin` and `scipy` are project dependencies, so plain `uv run` works. Deleted the dropped-signal fit file and the 1-minute logger trial. Refit gives the same numbers.

## 2026-12-31 — project pivot to an agentic VLA

- Decision (user): drop the "π1-style VLA with touch" framing. New project: one model whose decoder chooses between tool calls (Python, plan diff, memory diff) and `<motion>`, which triggers the action expert. PLAN.md rewritten; step 1 kept as done.
- Decisions (user): Qwen3.5-4B backbone (on the Hub: image-text-to-text, Apache 2.0, 4.7B parameters, released 2026-02-27); full fine-tuning with knowledge insulation, not LoRA; co-training for preservation; no value expert or advantage conditioning; three raw frames per camera; agentic history bounded to the current motion step; Python only computes, motion goes through `<motion>`; no `get_image` tool; tasks are draw a named shape, arrange blocks in a pattern, tic-tac-toe. Touch is "probably" dropped; left as an open bolt-on.
- π1 Fig. 3: the generation expert takes VAE-encoded video as an input as well as attending to backbone KVs. The paper does not say how many future latents it predicts. Earlier PI models (π0, π0.5, π0.7) give the action expert no image input.
- RAX (arXiv 2610.22496): frozen frontier coding agent; SDK exposed as MCP tools. Real-robot tools (its Table 11): RGB-D images, pixel to 3D point, straight-line end-effector moves, joint moves with path checks, grasp to a width with a set force, plus status and request_operator; the RB-Y1 adds FK, IK and dry-run checks. All task-specific perception and control is written by the agent. No learned policy is called.
- CaP-X (arXiv 2603.22435): one program per turn; no frontier model matches human-written code zero-shot; code is brittle on contact-rich tasks; a code-plus-VLA hybrid is named as future work.
- PhysObjects (checked 2026-12-26, no longer needed): annotations only, CC BY 4.0; soft/fragile/heavy labels are pairwise comparisons across images; images come from EgoObjects separately.
- Old plan is in git history (commit 168940d plus the uncommitted step-1 edits, now overwritten in PLAN.md).
- Decisions (user, 2026-12-31): Qwen3.5-4B; metadata in; 1 Hz frame history; no future video prediction, so the action expert takes no frames; inference hardware still open (maybe cloud).
- Decision (user, 2026-12-31): the action expert takes fresh frames through the VLM's vision encoder at its own rate, with dropout in training. Reason: the expert runs about 10x faster than the VLM. This is not π1's stated reason for its VAE input.
- Decisions (user, 2026-12-31): joint state to the VLM as text; `state` helper removed; `pixel_to_world` / `world_to_pixel` by overhead-camera homography; script output is whatever it prints, kept short by prompt; agent traces (code, plan and memory diffs) come from demos and rig photos only; community data gets motion-level reasoning labels only; labelling via Claude Code headless (user has ample quota).
- Decisions (user, 2026-12-31): post-training 80/20 agreed; co-training data from stock Qwen's own outputs agreed; no corruption of the previous plan and memory.
- Decisions (user, 2026-12-31): two training stages (stage 1 community + general data, stage 2 adds demos and agentic traces); stage mixes 80/20 and 60/10/20/10; fresh-frame dropout 20%; demos 400/400/200 at 80% successes and 20% recoveries, no deliberate failures; ablations (code off; plan and memory off) at 20 trials per task; metadata kept for now as its own prompt part after the task; held-out shapes plus sign and heart, held-out patterns circle and L-shape.
- Decision (user): demo lists are 8 trained + 2 held out per task. Shapes: line, arc, circle, triangle, square, rectangle, zigzag, X; held out heart, five-pointed star. Patterns: row, column, diagonal, square, rectangle, triangle, T-shape, V-shape; held out circle, L-shape.
- Decision (user, 2026-12-31): general data is two existing datasets with their own labels, 50/50, no self-distillation: the tool_calling split of nvidia/Nemotron-Post-Training-Dataset-v1 (310,051 examples, CC BY 4.0) and selected HuggingFaceM4/FineVision subsets (185 subsets; includes vqav2, cocoqa, spatialsense, objects365_qa and three text code subsets). Qwen3.5's own training data is not disclosed (no technical report). Considered and dropped: Toucan, Hermes, ToolACE, CodeActInstruct, Code-Feedback, RoboPoint, RefSpatial, MBPP, PixMo-Points, GQA.
- Decision (user, 2026-12-31): agentic traces are labelled in hindsight on all tasks (no code-first collection).
- Decision (user, 2026-12-31): the block-pattern task is replaced by dropping blocks into opaque trays by count. Guiding principle from the user: tasks should be high in cognitive complexity and low in mechanical complexity.
- Decision (user, 2026-12-31): tic-tac-toe is played with coloured blocks on a grid, not drawn. Trays are lidded boxes with a wide hole so no camera sees inside.
- Decision (user, 2026-12-31): no separate code examples from rig photos; code calls come only from the demo traces.
- Decision (user, 2027-01-01): the tray task is replaced by a cups task (blocks hidden under cups, reveal on request).
- Decision (user, 2027-01-01): the cups task is replaced by fulfilling customer orders (drop x blocks into one coloured box, y into another). Opaque lidded boxes and the trained/held-out split are proposed, not confirmed.
- Decision (user, 2027-01-01): customer orders use assorted objects, not just blocks. Unseen objects as a held-out case is proposed, not confirmed.
- Decision (user, 2027-01-01): the drawing task is replaced by recreating shapes with blocks. Shape lists carried over from drawing; 4–10 blocks per shape and varied size and position are proposed, not confirmed.
- Decision (user, 2027-01-01): customer orders have 10 objects on the table, 2 boxes and 1–3 objects per box; held out is 3 boxes. Boxes are tissue boxes so the contents are hidden. At least three box colours in training. Larger counts and unseen objects dropped as held-out cases.
- Decisions (user, 2027-01-01): touch and contact work are cut from this project (too much time); touch-related servo data is still recorded in demos. Inference hardware TBD. Remaining proposed details (block counts per shape, order object choice, ablations on held-out cases) removed from the plan as unnecessary for now.
- Cleanup (2027-01-01): removed `scripts/fit_dynamics.py`, `scripts/fit_kd.py`, `calib/` and `logs/` (touch is cut) and the `scipy` dependency. Updated the Goal, Hardware, Repo state, Label notes and Open items sections.

## 2027-01-01 — overhead-camera homography (step 2)

- Method: 10 post-it notes with pen dots on the mat; dots found in an overhead frame (blackhat filter, checked by eye). Each follower touched the dots it could reach by teleop (`contact_log.py`), holding still; tip position from URDF FK of `gripper_frame_link` with q = (ticks − 2048) rad. Touches matched to dots by trying every in-order subset.
- Result in `calib/overhead_homography.json`: one homography from pixels to the left follower's base frame, plus the right base's 2D pose in that frame (at (−0.034, −0.392) m, yaw −5°). 12 touches (left 7, right 5), rms 4.6 mm, max 8.3 mm.
- The robot's left arm is on the image right (arms face the camera).
- FK tip height on the flat table ranges 11–45 mm across touches, so the joint zero offsets are probably a few degrees off. Not corrected; matters if code uses `ik` for precise heights.
- Fitting scripts were throwaway (scratchpad, not kept).

## 2027-01-01 — agent sandbox, helpers, tools and system prompt (step 2)

- Joint-angle convention corrected: the URDF matches LeRobot degrees (0 = middle of the calibrated range), not ticks − 2048. With it, tip heights on the flat table agree to 4 mm sd (was 25–31 mm spread), so most of the earlier height spread was this, not hovering. Homography refit with it: rms 5.7 mm, max 10.8 mm; table at z = −0.017 m in the left base frame.
- Our rig's LeRobot config uses degrees for the arm joints and 0–100 for the gripper (0 closed). Some community datasets may use −100..100 instead (`use_degrees=False`); check during standardization.
- `agent/helpers.py`: `pixel_to_world`, `world_to_pixel`, `fk`, `ik`, `point`, all in the left base frame, metres, LeRobot degrees. `ik` holds wrist roll fixed and scans pitch from 90° (straight down) outwards; round-trip error under 0.4 mm on the calibration touches, about 0.2 s a call, solves 93% of random reachable targets (misses are contorted poses). Forcing straight down makes much of the table unreachable, so pitch is free by default.
- `agent/sandbox.py`: warm worker process, fresh globals per script, 10 s timeout with restart, output cut at 2,000 characters, errors reported as `line N: Type: message`. Not a security boundary. `point` calls go back to the host; no pointing model is wired yet.
- `agent/tools.py`: tool schemas (`python`, `plan_diff`, `memory_diff`) in the format Qwen's chat template takes, and `apply_edits` (old/new string edits; empty old appends, empty new deletes). `agent/system_prompt.md`: draft for review.
- Later the same day (user decisions): `point` removed; the VLM writes image points itself in Qwen's 0–1000 format, which `pixel_to_world` / `world_to_pixel` now use. World frame shifted so the table is z = 0 (origin below the left base; the −0.017 m offset is probably a base mount, not confirmed). `fk` also returns roll (the wrist_roll joint). `plan_diff` / `memory_diff` take one `old` / `new` pair per call instead of a list. Tool guidance moved from the system prompt into the tool descriptions.
- Qwen3.5-4B pointing (third-party numbers, not the official card): RefCOCO avg about 88, CountBench 96.3, Point-Bench 56–64 depending on the evaluator.
- Qwen3.5's chat template (checked from the Hub repo): tools render as a `<tools>` JSON block at the top of the system turn, calls are XML (`<tool_call><function=name><parameter=arg>...`), results come back in a user turn as `<tool_response>`, and assistant turns start with a `<think>` block. Native image points are 0–1000 relative (checked later the same day, see below).
- `fk` / `ik` switched to LeRobot's `RobotKinematics` (placo), at the user's request. Needed `lerobot[kinematics]` (placo) and the SO-101 meshes, downloaded from TheRobotStudio/SO-ARM100 `Simulation/SO101/assets` (16 MB of STL); the URDF there is byte-identical to ours. URDF and meshes now live in `assets/so101/`. `pin` removed (its urdfdom version conflicts with placo's).
- LeRobot's `inverse_kinematics` bug: it sets the start joints but does not call `update_kinematics()` before its first Newton step, so that step uses the previous call's pose and can land far away. Worked around by calling `forward_kinematics(seed)` first. Its teleop use (small steps from the current pose) hides this.
- LeRobot's IK is a local solver with a full-pose target. Wrapper: orientation targets built from the arm's own geometry (lift, elbow and wrist_flex axes are parallel, so reachable orientations are pan × one pitch angle × roll); pan = −bearing (positive pan turns the arm towards −y); re-aim pan when wrist roll shifts the tip; 33 starting poses; pitch scanned from 90° down in 2.5° steps when not given.
- Result: all 12 calibration touches solve (round trip ≤ 0.8 mm); 87% of random reachable targets (vs 93% with the earlier custom solver); about 0.1 s a call, 0.4 s for an unreachable target near the edge. Helpers take 1.5 s to load (placo loads the meshes); the sandbox waits for that before timing a script.
- Reverted (user, same day): `ik` is the least-squares solver again; `fk` stays on LeRobot's `RobotKinematics`. Fixes carried over: pan = −bearing for the starting poses (the earlier solver had this sign wrong), aim from the pan axis, stop a start that has stalled. Pitch scanned in 5° steps, then one 2.5° step back towards straight down. Result: all calibration touches (round trip ≤ 0.44 mm), 98% of random reachable targets, about 0.14 s a call, 0.6 s for an unreachable target near the edge. placo and the meshes are still needed for `fk`.
- System prompt split (user): shared agent instructions in `agent/prompts/system.md` with a `{robot}` section; our rig's section in `agent/prompts/robot_rig.md` (arms, cameras, joint state, frame, helpers); community sections from `tools.community_robot(arms, cameras)` (which slot a single arm is in, camera names, no helpers). `tools.system_prompt(robot)` fills it in.


### 2027-01-01: prompt builder

- `agent/prompt.py` `build_messages` turns one motion step into Qwen3.5 chat messages: system prompt; a user turn with task, metadata, labelled frames (camera and time, oldest first), joint state (one line per arm, whole degrees, "missing" for an absent arm), plan and memory; then the step's tool calls and results; then the `<motion>` target.
- Thinking is optional and off by default: each tool-call turn and the motion turn can carry reasoning, which goes in its `<think>` block; without it the block is empty.
- Metadata follows π0.7 (arXiv 2604.15483): plain text, speed rounded to 5 s, training dropout 15% for all and 5% per field, inference speed at the task's 15th percentile with quality 5 and mistake false. The system prompt now explains the three fields.
- Checked by rendering through the Qwen3.5 template with jinja2: 9 image slots, tool call XML and tool response as expected.

### 2027-01-01: pipeline smoke test with a stock VLM

- The Qwen3.5-4B download ran at about 0.5 MB/s (about 5 hours), so the test used `qwen/qwen3.5-9b` on OpenRouter (the smallest Qwen3.5 there). OpenRouter is for smoke tests only.
- `scripts/try_agent.py`: captures 3 frames per camera 1 s apart (OpenCV 0 overhead, 1 and 2 wrist; which wrist is which is unchecked; 3 is the Mac webcam), reads joint state without touching torque, builds the prompt, runs tool calls, stops at `<motion>` or after 5 calls. The robot does not move. Runs save to `logs/try_agent/<time>/`.
- Empty table, task "touch the middle of the table with the right gripper": the pipeline works end to end (about 3.4k prompt tokens, 2–11 s per reply). The model used `pixel_to_world` and `ik` correctly, then wrote a plan, ticked it before moving, repeated a failing `plan_diff` three times and never wrote `<motion>`. Transcript: `logs/try_agent/2027-01-01_9b_smoke.txt`.

### 2027-01-01: review against π1 and EgoLAP

- Wrist cameras re-checked with an object in front of the left wrist: OpenCV 2 = left wrist, 1 = right wrist (matches 2026-12-26). `try_agent.py` had them swapped for the smoke test; fixed.
- `ik` now rejects a pose that is not (x, y, z) (it used to read a 4th value as pitch without saying so). Prompt and docstrings state the required arguments of `fk` and `ik`.
- `memory_diff` description widened beyond "what the cameras may not show" to object states, hidden contents, user requests and past attempts.
- Motion guidance in the system prompt follows EgoLAP (arXiv 2610.08726) Sec. 3.4 and its labelling prompts: current state with grounded contact claims, the local physical purpose of the move, then each arm's direction and gripper. π1's Fig. 4 line stays as the example.
- `try_agent.py` now lets the model reason by default (`--no-think` to turn off).
- EgoLAP facts worth keeping: language actions ("Left arm: move forward 5 cm, ..., close gripper.", cm and 5° steps, computed from the trajectory) plus motion-level reasoning gave 80% vs 45% real-world progress without reasoning; reasoning helped FAST far less and hurt it on the real robot. An ECoT-style subtask + boxes + trace prefix did not help. Labels came from Gemini given the computed language action; rationale present 50% of the time and supervised 50% of that.
- Checked Qwen3.5's point format: asked `qwen/qwen3.5-9b` (OpenRouter) to point at both gripper tips and the two near table corners in a 1280x720 overhead frame. It returned `point_2d` values with y up to 994 (impossible as pixels), and scaled as 0–1000 all four landed on target. Third-party Qwen3.5 integrations say the same; Qwen3-VL switched to 0–1000 from Qwen2.5-VL's absolute pixels. Tested on 9B, not 4B.

### 2027-01-01: plan/memory prompting, second round of 9B smoke tests

- Tool descriptions and system prompt now say how to use plan and memory (write the whole plan in one call, tick only when the frames show a subtask done, one fact per line, copy `old` exactly). New `tools.run_edit` returns the updated text on success and the unchanged text on failure, so the model can retry. `apply_edit` strips stray newlines at the ends of `old` / `new`.
- `try_agent.py` uses Qwen's recommended sampling (0.6 / 0.95 / top-k 20 with thinking, 0.7 / 0.8 without). At temperature 0 with thinking the 9B looped.
- Four runs on the same empty-table task (`logs/try_agent/2027-01-01_0952*` to `_0955*`): the plan is written correctly in one call, `pixel_to_world` then `ik` is used correctly once told image points are not positions, and failed edits are recovered by copying the shown text. Still failing: it ticks a subtask right after computing joint angles, repeats the same calls, and never writes `<motion>`. With thinking on, by the 4th reply it writes tool calls inside its reasoning and loops. Not fixed by prompting so far.
- Later: system prompt gained an "Each step" procedure and a worked example (plan_diff, python, motion). The sandbox now prints the value of a final bare expression and returns "(no output; print what you need)" when nothing prints (the 9B called helpers without print and looped on the empty result). Rerun without thinking: cleaner tool use, but it still ticked the only subtask right after `pixel_to_world` and never wrote `<motion>`. With thinking on, it wrote a malformed tool call inside its reasoning.
- System prompt restructured (user): `# Robot agent` header (Qwen's template puts our text straight after its `</IMPORTANT>` block with no delimiter, so the header mirrors its `# Tools`), then Inputs, Metadata, Plan and memory, Motion (customer-order example), then the dataset section. "Each step" + worked example moved into the dataset sections: `robot_rig.md` (with python) and `prompts/steps_community.md` (no tools), which `community_robot()` appends. Plan/memory policy lives only in the system prompt; tool descriptions keep only the mechanics.
- Decision (user, 2027-01-01): customer orders use coloured blocks, not assorted objects. PLAN.md and all prompt examples updated.
- Decision (user, 2027-01-01): two separate system prompts instead of swapped-in sections: `system_demo.md` (tools, plan, memory, helpers, steps, worked example) and `system_community.md` (arms and cameras filled in per dataset; no tools, plan or memory, so community samples never contradict plan instructions). `build_messages(system=..., plan=None, memory=None)` leaves those sections out. Both say directions are from the robot's own view. Example image points and `pixel_to_world` output recomputed from the real calibration (the earlier ones were made up and inconsistent).
- Metadata section now only describes the fields; "act to match it" removed (π0.7 gives no instruction either; the model learns the conditioning from data).
- Metadata explanation removed from both system prompts (user); the user-turn line now explains itself: `Episode length: 30 s. Quality: 5/5. Mistake this step: false.`
- 9B rerun with the split demo prompt (`logs/try_agent/` latest two): without thinking it looped on empty plan_diff / python calls; with thinking it treated image point (500, 500) as the world origin, then wrote its next call inside the reasoning (OpenRouter does not parse those). Still no `<motion>`. Step 2's stock-model item stays open (user) until the props are ready; only the 9B on an empty table has been tried.

### 2027-01-02

- Step 3 (cost estimate and sizing) removed (user). Rough estimate at the time: one run of both stages about $500–1,000 on H100s (~3.3B + ~1.5B tokens, 35% utilisation assumed), $1.5–3k with reruns. Labelling throughput comes from the step-3 (was step-4) labelling sample; training throughput is measured in the model-code step.
