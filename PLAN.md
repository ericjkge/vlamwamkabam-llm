# Plan

An agentic VLA on a bimanual SO-101. Everything here is decided unless it is tagged **Open**. Background notes are in [LOG.md](LOG.md).

## Goal

Train an agentic VLA.

- ALMs are flexible because they can call tools and reason with code, but direct control with end-effector coordinates is slow and coarse.
- VLAs are fast and output continuous actions, but their output space is constrained (limited chain-of-thought patterns, rigid reasoning hierarchies).
- New design: the VLM reasons like an agent using code and plan and memory diff tools, then writes motion-level reasoning; an action expert conditions on its KV cache.
- Budget: about $5k of compute.
- Hardware: bimanual SO-101, three cameras (one overhead, two wrist).

## Model

| | Agentic VLM | Action expert |
|---|---|---|
| Initialization | Qwen3.5-4B | random, about 300M |
| Training | full fine-tuning | from scratch |
| Inputs | system prompt, task, metadata, frames, joint state, plan, memory, agent history | the VLM's KV cache up to the motion reasoning, fresh frames, joint state, noisy actions, timestep |
| Outputs | tool calls, motion reasoning, FAST tokens (training only) | continuous action chunks |
| Loss | cross-entropy | flow matching |
| Frequency | about 1 Hz | about 10 Hz |

- Knowledge insulation: the action expert's gradients do not reach the VLM.
- The VLM sees three frames per camera: the current one and two past ones, one second apart.
- The agent history holds the tool calls and results from the current motion step only.
- Joint state is given to the VLM as text.
- The prompt has separate parts in this order: system prompt, task, metadata, then the rest.
- The metadata is speed, quality and mistake, as plain text in the user turn, like π0.7: `Episode length: 30 s. Quality: 5/5. Mistake this step: false.` Speed is the episode length in seconds, quality is 1–5, and mistake is set for each step. The system prompt does not explain them.
- In training, all metadata is dropped 15% of the time and each field 5% of the time. At inference: speed is the task's 15th-percentile length, quality is 5 and mistake is false.
- Fresh frames are the current frames, passed through the VLM's vision encoder and given straight to the action expert. They are dropped on 20% of training samples.
- **Open:** inference hardware, to be decided.

## Tools

| Tool | What it does |
|---|---|
| Plan diff | edits the stored plan |
| Memory diff | edits the stored memory |
| Python sandbox | runs a script and returns what it prints |
| `<motion>` tags | motion-level reasoning; triggers the action expert |

The sandbox has numpy and these pre-loaded helpers:

| Helper | Returns |
|---|---|
| `pixel_to_world(point)` | position on the table plane |
| `world_to_pixel(position)` | overhead image point |
| `fk(joints, arm)` | gripper pose (forward kinematics) |
| `ik((x, y, z), arm, pitch=None, roll=0)` | joint angles (inverse kinematics) |

- The VLM finds objects itself and writes image points as (x, y) from 0 to 1000, Qwen's native format; there is no pointing helper.
- The two pixel helpers use a homography between the overhead camera and the table plane (`calib/overhead_homography.json`). They are valid only for points on the table, so use the point where an object meets the table.
- Positions are in metres: x forward from the left arm's base, y towards the robot's left, z up from the table surface.
- The python tool's description tells the agent to keep script output short.

## Training

Demo data and community data use separate system prompts (`agent/prompts/system_demo.md`, `agent/prompts/system_community.md`). Community samples get no tools, plan or memory. Shares are by sample.

### Stage 1: actions

| Dataset | Share | VLM learns | Action expert learns |
|---|---|---|---|
| Community robot | 80% | motion-level reasoning (FAST tokens) | continuous actions |
| General tool use and vision-language | 20% | to keep its existing abilities | — |

Community samples use the community prompt: no tools, plan or memory.

### Stage 2: agent

| Dataset | Share | VLM learns | Action expert learns |
|---|---|---|---|
| Demo robot | 60% | motion-level reasoning (FAST tokens) with plan, memory and history filled in | continuous actions |
| Community robot | 20% | motion-level reasoning (FAST tokens) | continuous actions |
| Agentic traces | 10% | plan diffs, memory diffs, code calls | — |
| General tool use and vision-language | 10% | to keep its existing abilities | — |

- Demo robot samples are the moments in a demo where the next output is motion.
- Agentic traces are the moments where the next output is a tool call.

## Data collection

All labelling runs through Claude Code headless.

### Community robot

- Every SO-100/101 dataset on the Hugging Face Hub, filtered with heuristics. A few hundred hours are labelled.
- Action and state are 12 values: the left arm, then the right. A single-arm episode goes into a random arm slot, and the other slot is masked.

| Label | Source |
|---|---|
| Continuous actions | dataset |
| FAST tokens | computed |
| Task prompt | VLM rewrite |
| Motion-level reasoning | VLM |
| Speed | episode length |
| Quality, mistake | VLM |

### Demo robot

Teleoperated on our rig, with the same labels as community robot data. Touch-related servo data is recorded alongside each demo but not used in this project.

| Task | Relies on | Episodes | Trained on | Held out |
|---|---|---|---|---|
| Recreate a named shape with blocks | code (strong), plan (medium), memory (weak) | 400 | line, arc, circle, triangle, square, rectangle, zigzag, X | heart, five-pointed star |
| Fulfill a customer order | code (weak), plan (strong), memory (strong) | 400 | 2 boxes, 1–3 blocks each | 3 boxes, 1–3 blocks each |
| Play tic-tac-toe with blocks | code (strong), plan (medium), memory (weak) | 200 | games against a person | new games |

- Orders use coloured blocks, not assorted objects. Each order starts with 10 blocks on the table. The order boxes are coloured tissue boxes, so the contents are hidden and the model has to remember them.
- Training uses at least three box colours, two at a time, so the held-out third box is not a new colour.
- 80% clean successes and 20% successful recoveries in each task.

### Agentic traces

Labelled over each demo in hindsight: the operator demonstrates freely, and the tool calls are written afterwards to match what happened.

1. Cut the episode into subtask segments.
2. At the start, write a plan diff that lists the subtasks.
3. At the end of each segment, write a plan diff that ticks the finished subtask and a memory diff that records what changed.
4. Add a code call only where the agent needs to compute something. Keep it only if the script runs and its output matches what the arm did.
5. Write the `<motion>` text within each segment.

### General tool use and vision-language

Existing datasets with their own verified labels, converted to Qwen3.5's chat and tool-call format. Split 50/50.

| Dataset | Covers |
|---|---|
| Nemotron post-training v1, tool-calling split | tool calling |
| FineVision, selected subsets | general vision questions, spatial relations, object grounding, Python |

- Preservation check: score the stock and trained models on a few hundred held-back prompts from each, after stage 1 and after stage 2.

## Evaluation and release

- 20 trials per task on seen cases and 20 on held-out cases. We report success rate and record videos, with no baseline comparisons.
- Two ablations, one with code turned off and one with plan and memory turned off, at 20 trials per task each.
- Release as a blog post and an X thread.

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

### 2. Tools and prompt

- [x] Build the Python sandbox and the helpers (`pixel_to_world`, `world_to_pixel`, `fk`, `ik`) in `agent/`
- [x] Calibrate the overhead-camera homography
- [x] Write the system prompts (demo and community, `agent/prompts/`) and tool definitions (`agent/tools.py`)
- [x] Write the prompt builder (`agent/prompt.py`): system prompt, task, metadata, labelled frames, joint state, plan, memory and agent history, through Qwen3.5's chat template
- [ ] Prompt stock Qwen3.5-4B with rig photos on a few block-shape, order and tic-tac-toe requests

### 3. Cost estimate and sizing

- [ ] Estimate tokens per sample and training throughput
- [ ] Estimate labelling throughput with Claude Code headless
- [ ] Fix resolution, batch size and step counts for both stages to fit the budget

### 4. Community robot data

- [ ] Crawl SO-100/101 datasets from the Hugging Face Hub
- [ ] Filter with heuristics and dedupe
- [ ] Standardize to 12 values, camera naming and frame rate
- [ ] Label a small sample (task prompt, motion-level reasoning, quality, mistake) and spot-check by hand
- [ ] Run the full labelling pass
- [ ] Compute FAST tokens
- [ ] Report hours and episodes in the final set

### 5. General tool use and vision-language data

- [ ] Pick the FineVision subsets
- [ ] Convert both datasets to Qwen3.5's format
- [ ] Set aside the held-back prompts and score the stock model

### 6. Model and training code

- [ ] Implement the VLM with FAST tokens and the action expert with knowledge insulation
- [ ] Implement the fresh-frame path with dropout
- [ ] Implement the tool loop for inference
- [ ] Overfit a tiny subset
- [ ] Replay a rollout on the real arms
- [ ] Re-check the step-3 throughput numbers on the real code
- [ ] Decide the inference hardware

### 7. Stage 1 run

- [ ] Launch the run
- [ ] Check on held-out data
- [ ] Run the preservation check
- [ ] Short real-arm test

### 8. Demo robot data

- [ ] Prepare the props: coloured blocks, tissue boxes in at least three colours, tic-tac-toe grid
- [ ] Collect 400 block-shape demos
- [ ] Collect 400 order demos
- [ ] Collect 200 tic-tac-toe demos
- [ ] Label as in step 4

### 9. Agentic traces

- [ ] Write the trace prompts for the five labelling steps
- [ ] Label a few demos and spot-check by hand
- [ ] Label all demos
- [ ] Run every code call and drop the ones that fail or do not match the arm

### 10. Stage 2 run

- [ ] Overfit a few demos
- [ ] Launch the run
- [ ] Run the preservation check
- [ ] Real-arm test on each task

### 11. Evaluation

- [ ] 20 seen and 20 held-out trials per task
- [ ] Two ablations at 20 trials per task each
- [ ] Record videos

### 12. Release

- [ ] Blog post
- [ ] X thread
