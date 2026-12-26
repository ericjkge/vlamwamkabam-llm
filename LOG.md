# Project log

Notes for future agent sessions. Newest entries at the bottom of the Log section. Keep entries short and factual; mark anything unverified as such.

## Goal

Train a small π1-style VLA with force sensing on a bimanual SO-101. Plan lives in the Google Doc "Winter Project Log" (Main tab): https://docs.google.com/document/d/1axBMmrpjfDtDIeJNPgRmYHsQNR-KgRBvr4tcPgi4gjk

## Hardware

- Seeed SO-ARM101 bimanual kit: 2 leaders, 2 followers, one servo driver board per arm.
- Serial ports are in `ports.env` (also hard-coded in `scripts/contact_log.py`).
- Cameras: 3 USB cameras, one third-person on a stand and one on each follower wrist. Resolution and frame rate not yet checked.
- Grippers: rigid (flexible ones are in the kit, unused).
- Follower servos: STS3215-C018 (12V, 1/345) on all six joints. Not read off the sticker, but follower logs show 11.8-12.0 V and LeRobot/Seeed docs say the 12V (Pro) follower uses this variant throughout.
- C018 spec sheet (Feetech, 2023-07-20, via web search snippets, PDF not opened): stall 30 kg·cm at 2.7 A, Kt 11 kg·cm/A (about 1.08 N·m/A, so about 0.007 N·m per 6.5 mA current tick), no-load current 180 mA, rated 10 kg·cm at 900 mA. One retailer lists 1 Ω motor resistance, which looks wrong against 12 V / 2.7 A; unconfirmed.
- Leader servos: 7.4V STS3215 on a 5V supply, mixed gearing per LeRobot docs: joints 1 and 3 are 1/191 (C044), joint 2 is 1/345 (C001), joints 4-6 are 1/147 (C046).
- STS3215 telemetry units: voltage 0.1 V, current 6.5 mA/tick, load 0.1% of max (signed), position 0-4095.
- The PDF the user supplied is for the 7.4V C001 (Kt 7.8 kg·cm/A, 2.5 Ω); it applies to leader joint 2 only. Do not use those constants for the followers.

## Compute

About $5k total: roughly $500 on Modal, the rest on AWS. Setup details to come from the user.

## Repo state

- `scripts/contact_log.py`: bimanual teleop that logs follower position, load, voltage, temperature and current to `logs/*.csv`.
- Calibration is done through the lerobot CLI; there is no calibration code here.
- Not a git repo yet.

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

**π1** (PDF supplied by user, Dec 2026)
- Starts from text-only Qwen3 8B; ViT-g/16 trained from scratch with contrastive, captioning, action (ℓ1 + contrastive), grounding and dense-prediction objectives.
- One generation expert predicts action chunk and future video latents (frozen VAE) by flow matching. Asymmetric mask: video tokens attend to action tokens, never the reverse, so video is training-only. KI applies.
- Decoupled noise schedules: actions use the π0 beta schedule, video is heavily skewed to high noise. Shared time projection with zero-init per-layer offsets into RMSNorm. Video self-flow auxiliary loss.
- Advantage as a continuous quantile q ∈ [0, 1] (q = 0 is plain BC). Value expert on the same backbone learns V and Q with distributional TD.
- Visual memory: current frame + 5 previous at 1 Hz. Text memory with plan and object state, rewritten each step.
- Task-level reasoning every 1-2 s, motion-level every ~250 ms; action expert conditions on the latest motion-level text.
- Ablation order of importance on long tasks: action-native base > reasoning > video co-training ≈ advantage.

## Label notes (moved from PLAN.md, 2026-12-25)

Value notes: the success flag gives the sparse reward (−1 per step, 0 on success, large negative on failure, as in RECAP). Completion timestep keeps trailing footage out of steps-to-go. Task grouping normalises values by the longest episode in the group.

Known weaknesses:

- Qwen3 has never seen SigLIP2 features, so the vision-language data must align the two as well as preserve knowledge.
- Community data is mostly successful demos, so the value signal there will be weak until our own failures and recoveries are added.
- Subtask segmentation is the root label: plan, memory and reasoning traces all derive from it.
- Community episodes are short (often one to three subtasks), so their plan and memory labels are nearly trivial. Long-horizon structure has to come from our own multi-step demos.
- Recovery and failure episodes need plan and memory labels too, so the memory learns to handle retried subtasks (MEM's finding).

## Open items

- Check camera resolution and frame rate in code once the cameras are plugged in.
- `contact_log.py` reads with no retries and ignores the per-servo error flag; logs contain single-sample glitches (e.g. a temperature of 57 between neighbours of 34).
- Logging loop runs at about 52 Hz against a 60 Hz setting.
- Current-to-torque for the followers needs empirical calibration (known weights at a known lever arm).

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
