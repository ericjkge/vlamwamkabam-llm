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
| Generation expert (from scratch) | backbone features, noisy action chunk, noisy video latents | action chunk with contact offset; future video latents (training only) |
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

- Input: per-joint external torque = motor torque − gravity − inertia − friction.
- Motor torque from current × Kt (starting value 11 kg·cm/A, to be calibrated). Gravity and inertia from the URDF. Friction from free-motion data.
- Output: a position offset for contact.
- Force is an input from the start of pretraining, with a metadata flag for measured vs estimated.
- The force input is dropped on some samples. **Open:** the rate.
- **Open:** how to estimate force for community data.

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

1. **Rig readiness.** Check camera resolution and frame rate. Fix the telemetry logger (retries, error flags, loop rate). Calibrate current-to-torque on a follower and fit friction from free-motion data. Done when external torque reads near zero in free motion and responds to a known load.
2. **Cost estimate and sizing.** Estimate tokens per sample and throughput, then fix history size, resolution, batch size, step count and mixture ratios to fit the budget. Includes labelling cost. Compare three visual-memory options: raw past frames (current plan), past frames pooled 4×, and a MEM-style encoder.
3. **Community data.** Crawl, dedupe and standardize (action space, camera naming, frame rate). Done when there is one dataset in one format with a count of hours and episodes.
4. **Non-robot data.** Assemble the vision-language and text sets.
5. **Labelling.** Run the VLM over the robot data for every label in the table. Spot-check a sample by hand before the full pass.
6. **Model and training code.** Done when the model overfits a tiny subset and a rollout on the real arms replays it. Re-check the step-2 throughput numbers on the real code.
7. **Task demos.** Collect with current logged for force, and label as in step 5. Done when the step-6 overfit test passes on a few of these demos.
8. **Pretraining run.** Check on held-out data and with a short real-arm test before continuing.
9. **Post-training.**
10. **Evaluation.**
11. **Release.**

## Open points

Settled as we reach them.

- How to estimate force for community data.
- Force dropout rate.
- Trial counts for the ablations.
