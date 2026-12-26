# Plan

A small π1-style VLA with force sensing on a bimanual SO-101. Everything here is decided unless tagged **Proposed** (suggested, not yet agreed) or **Open** (needs a decision). Background notes live in [LOG.md](LOG.md).

## Goal

- Keep three π1 properties: action-native pretraining, joint action and video generation, RL in pretraining.
- Headline claim: force sensing lets a small VLA do contact tasks that position-only policies cannot. Second claim: it follows instructions.
- Budget: about $5k of compute (roughly $500 Modal, the rest AWS), enough for one or two large runs.
- Hardware: bimanual SO-101, three cameras (one third-person, two wrist), rigid grippers.

## Model

| Component | Inputs | Outputs |
|---|---|---|
| Vision encoder (SigLIP2, pre-trained, fine-tuned during pretraining) | frames from three cameras, current + five past | image tokens |
| Backbone (Qwen3-1.7B, text-only start) | image tokens, task prompt, previous plan and memory, metadata, advantage quantile, joint state and force | task-level reasoning, subtask, plan, memory, motion-level reasoning; FAST action tokens (training only) |
| Generation expert (from scratch) | backbone features, noisy action chunk, noisy video latents | chunk of reached positions and contact offsets; future video latents (training only) |
| Value expert (from scratch) | backbone features; action chunk for Q | V and Q return distributions, which give the advantage quantile |

- Joint state and force enter the backbone as linearly projected tokens.
- Reasoning: task-level and motion-level, as in π1.
- Visual memory: five past frames at 1 Hz on all cameras, as raw tokens, from the start of pretraining. History is dropped on 30% of samples.
- Inference uses a rolling KV cache; training uses the matching sliding-window attention.
- Value: as in π1. V and Q with a distributional TD loss, trained jointly with the policy. The policy is conditioned on a continuous advantage quantile computed on the fly.
  - Quantile = where the action's Q falls in the return distribution V predicts.
  - Reward as in RECAP (−1 per step, 0 on success, large negative on failure).
  - Warm-up: q = 0 for the first 50% of pretraining, then condition normally with q = 0 on 30% of samples (as RECAP).

## Force sensing

Follows ExTra (arXiv 2612.24864), but in one model instead of a frozen VLA plus a separate network.

- Input: the last 1 second of per-joint external torque at 30 Hz (30 frames). External torque = motor torque − gravity − inertia − friction.
- Output per arm: 6 reached positions (where the follower gets to) + 6 contact offsets (command − reached). The servo command is their sum.
- Estimating external torque:
  1. Motor torque = stall torque from the datasheet (30 kg·cm at 12 V) × PWM duty, which the servo reports as `load`. The servo's current reading is not usable.
  2. Write the arm model as motor torque = φ(q, q̇, q̈)·θ + external torque, where θ holds the gravity, inertia and friction parameters.
  3. Record about 15 minutes of contact-free teleop, where external torque is zero.
  4. Fit θ by least squares, separately for each arm. The URDF values are the sanity check.
  5. Fit K and D by least squares so that motor torque = clip(K·e) − D·q̇, on the same recording resampled to 30 Hz like community data.
  6. On our demos: external torque = stall torque × duty − φ·θ.
  7. On community data: external torque = clip(K·e) − D·q̇ − φ·θ, with e = command − reached and q̇ from position differences.
- q̈ is low-pass filtered, or the inertia term is dropped if the fit shows it is negligible.
- Force is an input from the start of pretraining, with a metadata flag for measured vs estimated.
- The force input is dropped on some samples. **Open:** the rate.

## Pretraining data

Mixture: 30% vision-language, 60% robot, 10% text. Final ratios are set at step 2.

### Vision-language

| Purpose | Dataset |
|---|---|
| Align SigLIP2 to the LLM | PixMo-Cap |
| General question-answering | VQAv2 |
| Spatial words (left/right, next to) | GQA |
| Object properties (fragile, soft, heavy) | PhysObjects |
| Pointing | PixMo-Points |
| Grounding on our embodiment | points and boxes on our robot frames |

### Robot

- SO-100/101 only.
- Our task demos, at about 15–20% of the robot share. Held-out cases stay out.
- Community data: a crawl of every SO-100/101 dataset on the Hub (about 21,000 candidate datasets, an estimated 4,000–9,000 hours before cleaning, about 6% of datasets bimanual).
- Action and state are 12 values: left arm, then right arm. A single-arm episode goes into a random arm slot; the other slot is masked (no loss, inputs blanked), and the prompt says which arm is active. Bimanual community sets are upweighted.
- Filter the crawl with heuristics first, then VLM-label a few hundred hours. Details later.

Labels:

| Group | Label | Source |
|---|---|---|
| Actions | Continuous actions | dataset |
| | FAST tokens | computed |
| Reasoning | Task prompt | VLM rewrite |
| | Task-level reasoning (`<think>`) | VLM |
| | Subtask text | VLM |
| | Plan | VLM |
| | Memory | VLM |
| | Motion-level reasoning (`<think>`) | VLM |
| | Points and boxes on frames | VLM |
| Metadata | Speed | episode length |
| | Quality | VLM |
| | Mistake | VLM |
| Value | Success flag per episode | VLM |
| | Completion timestep | end of last subtask |
| | Task grouping | dataset ID or task prompt |
| Video | Future video latents | frozen VAE |

### Text

- A sample of a general instruction chat set (SmolTalk) in Qwen3's chat format. Its job is to keep general language and instruction-following ability.

## Task demos

Per task: 400 episodes (300 successes, 60 successful recoveries, 40 failures).

| Task | Trained on | Held out |
|---|---|---|
| Pick-and-place | soft: chips, marshmallows, sponge cubes; hard: wood block, eraser, lego block | paper cup (soft), rock (hard) |
| Whiteboard: draw and wipe | horizontal line, vertical line, circle, triangle, square, X; wipe names which of two shapes to erase | plus sign, diamond |
| Cable: plug and unplug on a two-socket power strip | both sockets, strip at a few fixed spots | strip at an unseen spot; instruction names the side |

- Whiteboard subtasks are labelled as single strokes, and each shape varies in position and size.

## Post-training

- 80% task demos, 20% community data. The demos are the same ones used in pretraining.
- No online RL and no simulator. RL is offline, as in π1.

## Evaluation and release

- No baseline comparisons.
- 20 trials per task on the seen split and 20 on the held-out split (120 in total). Report success rate and record videos.
- Inference-time ablations, enabled by training-time dropout: force off, visual history off, metadata/advantage off, reasoning off. **Open:** trial counts.
- Release: blog post and X thread.

## Steps

### 1. Rig readiness

- [x] Fix the telemetry logger (retries, error flags, loop rate)
- [x] Check camera resolution and frame rate
- [x] Record about 15 minutes of contact-free teleop
- [x] Fit θ (gravity, inertia, friction) per arm
- [x] Fit K and D
- [x] Sanity checks:
  - logger holds 60 Hz with no failed reads in teleop mode
  - fitted gravity and inertia agree with the URDF
  - external torque stays near zero on held-out contact-free motion
  - external torque rises on contact, on the expected joints
  - the community-style estimate tracks the duty-based torque

### 2. Cost estimate and sizing

- [ ] Estimate tokens per sample and training throughput
- [ ] Compare visual-memory options: raw past frames, pooled 4×, MEM-style encoder
- [ ] Estimate labelling cost
- [ ] Fix history size, resolution, batch size, step count and mixture ratios to fit the budget

### 3. Community data

- [ ] Crawl SO-100/101 datasets from the Hub
- [ ] Filter with heuristics and dedupe
- [ ] Standardize action space, camera naming and frame rate
- [ ] Report hours and episodes in the final set

### 4. Non-robot data

- [ ] Assemble the vision-language sets
- [ ] Check PhysObjects format, images and license
- [ ] Assemble the text set

### 5. Labelling

- [ ] Write the labelling prompts for every label in the table
- [ ] Label a small sample and spot-check by hand
- [ ] Run the full pass

### 6. Model and training code

- [ ] Implement the model and training loop
- [ ] Overfit a tiny subset
- [ ] Replay a rollout on the real arms
- [ ] Re-check the step-2 throughput numbers on the real code

### 7. Task demos

- [ ] Collect pick-and-place demos, with duty logged
- [ ] Collect whiteboard demos
- [ ] Collect cable demos
- [ ] Label as in step 5
- [ ] Pass the step-6 overfit test on a few demos

### 8. Pretraining run

- [ ] Launch the run
- [ ] Check on held-out data
- [ ] Short real-arm test

### 9. Post-training

- [ ] Run post-training on the 80/20 mix

### 10. Evaluation

- [ ] 20 seen and 20 held-out trials per task
- [ ] Inference-time ablations
- [ ] Record videos

### 11. Release

- [ ] Blog post
- [ ] X thread

## Open points

Settled as we reach them.

- Force dropout rate.
- Trial counts for the ablations.
