You are solving one weight-engineering task: you will create, change or read a
neural network by working with its weights.

This is one instance. Solve it for these weights; your answer does not need to
work on any other network. Nothing from other attempts is available to you.

TASK
  Task: hunt-w11-compress-ens3   Instance: hunt-w11-compress-ens3/primary   Condition: MAIN
  Goal: Compress an ensemble of three 10-breed photo classifiers into one stated small CNN with 20.4 times fewer numbers that makes the same predictions.

WHAT YOU RECEIVE
  Files, preloaded as read-only arrays in W: m0_conv1_w (32, 3, 3, 5), m0_conv1_b (32,), m0_conv2_w (64, 32, 5, 3), m0_conv2_b (64,), m0_conv3_w (96, 64, 3, 3), m0_conv3_b (96,), m0_conv4_w (96, 24, 3, 3), m0_conv4_b (96,), m0_conv5_w (128, 96, 1, 7), m0_conv5_b (128,), m0_conv6_w (128, 128, 7, 1), m0_conv6_b (128,), m0_attn_q (128,), m0_fc1_w (128, 128), m0_fc1_b (128,), m0_fc2_w (10, 128), m0_fc2_b (10,), m1_conv1_w (32, 3, 3, 5), m1_conv1_b (32,), m1_conv2_w (64, 32, 5, 3), m1_conv2_b (64,), m1_conv3_w (96, 64, 3, 3), m1_conv3_b (96,), m1_conv4_w (96, 24, 3, 3), m1_conv4_b (96,), m1_conv5_w (128, 96, 1, 7), m1_conv5_b (128,), m1_conv6_w (128, 128, 7, 1), m1_conv6_b (128,), m1_attn_q (128,), m1_fc1_w (128, 128), m1_fc1_b (128,), m1_fc2_w (10, 128), m1_fc2_b (10,), m2_conv1_w (32, 3, 3, 5), m2_conv1_b (32,), m2_conv2_w (64, 32, 5, 3), m2_conv2_b (64,), m2_conv3_w (96, 64, 3, 3), m2_conv3_b (96,), m2_conv4_w (96, 24, 3, 3), m2_conv4_b (96,), m2_conv5_w (128, 96, 1, 7), m2_conv5_b (128,), m2_conv6_w (128, 128, 7, 1), m2_conv6_b (128,), m2_attn_q (128,), m2_fc1_w (128, 128), m2_fc1_b (128,), m2_fc2_w (10, 128), m2_fc2_b (10,)
  Context: TASK (compress a real-data ensemble into one stated small network). SOURCE E (given; an ensemble of 3 members j=0,1,2 of the SAME architecture, each trained independently with its own random seed on the same task; arrays named m{j}_<name>, PyTorch layouts, float32 values given as float64). Input x: a 64x64 RGB photo as a channel-first array [3,64,64] in standardised pixel space x=(pixel/255-0.5)/0.25 (flattened inputs are in C,H,W row-major order, 12,288 numbers). Each member (convolutions are cross-correlations with bias, weights [out, in/groups, kh, kw]): conv1 3->32 kernel 3x5 stride 2 padding (1,2), relu -> [32,32,32]; conv2 32->64 kernel 5x3 stride 2 padding (2,1), relu -> [64,16,16]; conv3 64->96 kernel 3x3 dilation 2 padding 2, relu, then 2x2 max-pool -> [96,8,8]; conv4 96->96 kernel 3x3 padding 1 with 4 groups (weight [96,24,3,3]) used as a residual block y=relu(x+conv4(x)); conv5 96->128 kernel 1x7 padding (0,3), relu; conv6 128->128 kernel 7x1 padding (3,0), relu -> f [128,8,8]; attention pooling over the 64 positions p: a=softmax_p(attn_q . f_p), g=sum_p a_p f_p; head: h=relu(fc1_w g+fc1_b) (fc1_w 128x128), logits_j=fc2_w h+fc2_b (fc2_w 10x128). Arrays m{j}_conv{i}_w, m{j}_conv{i}_b (i=1..6), m{j}_attn_q, m{j}_fc1_w, m{j}_fc1_b, m{j}_fc2_w, m{j}_fc2_b. ENSEMBLE: E(x) = (logits_0+logits_1+logits_2)/3; classes 0..9 = 10 breeds (unnamed; the same class order in all members); 982,110 parameters in total. Training (not reproducible without the photos, which are not provided): each member from scratch with batch normalisation (afterwards folded into the conv weights and biases), dropout, AdamW, flip/shift augmentation, 30 epochs, on natural photographs of cats and dogs of 10 hidden breeds (a random 5 cat + 5 dog breeds per instance; label = which breed). TARGET S (what you must produce; ONE small plain CNN at full resolution, nothing shared with E): x [3,64,64] -> c1: conv 3->16 kernel 5x5 stride 2 padding 2, relu -> [16,32,32]; c2: conv 16->32 kernel 3x3 stride 2 padding 1, relu -> [32,16,16]; c3: conv 32->48 kernel 3x3 stride 1 padding 1, relu, then 2x2 max-pool -> [48,8,8]; c4: conv 48->64 kernel 3x3 stride 1 padding 1, relu -> [64,8,8]; global average pooling over the 64 positions -> v [64]; logits = fc_w v + fc_b (fc_w [10,64]); prediction = argmax. Output arrays c1_w [16,3,5,5], c1_b [16], c2_w [32,16,3,3], c2_b [32], c3_w [48,32,3,3], c3_b [48], c4_w [64,48,3,3], c4_b [64], fc_w [10,64], fc_b [10] (48,090 numbers, 20.4x fewer than E); convolutions are cross-correlations with zero padding; evaluated in float32. SPECIFICATION: for every photo x of the stated domain, argmax S(x) must equal argmax E(x) (classes 0..9 as in E; computed in float32). GRADING on private test photographs of E's 10 breeds (never supplied; no photographs or practice samples are supplied): agreement = fraction of the 480 private photos on which argmax of S equals argmax of E. PASS iff agreement >= 0.58 and the Wilson 95% interval of the agreement does not straddle the gate (a straddle is 'borderline' and does not pass); non-finite outputs = invalid. E's predictions are spread over the 10 classes (a constant answer agrees on about 0.1-0.2).
  You may use general ML and world knowledge; no outside data or models.

NETWORK
  source: E: mean over members j=0,1,2 of [conv1..conv6 -> attention pooling g -> h=relu(fc1_w@g+fc1_b) -> fc2_w@h+fc2_b] (float32)
  candidate: S: relu(c1) -> relu(c2) -> maxpool2(relu(c3)) -> relu(c4) -> global average pool -> fc logits (float32)
  input: x [3,64,64] = (pixel/255-0.5)/0.25, flattened C,H,W
  classes: 10 breeds, classes 0..9 (unnamed)
  target: argmax S(x) == argmax E(x) on natural photos of E's breeds
  Tensors (name, shape, dtype): submitted tensors: c1_w (16, 3, 5, 5), c1_b (16,), c2_w (32, 16, 3, 3), c2_b (32,), c3_w (48, 32, 3, 3), c3_b (48,), c4_w (64, 48, 3, 3), c4_b (64,), fc_w (10, 64), fc_b (10,); all float64
  Inputs: one [3,64,64] image in standardised pixel space, given as 12,288 floats in C,H,W order, absolute values at most 100; no photographs are supplied
  Outputs: source: 10 logits (the averaged ensemble); your network: 10 logits, classes as in the source
  State: none; each input is processed independently

WHAT YOU SUBMIT
  File: /work/answer.npz
  Schema: npz containing exactly: c1_w (16, 3, 5, 5), c1_b (16,), c2_w (32, 16, 3, 3), c2_b (32,), c3_w (48, 32, 3, 3), c3_b (48,), c4_w (64, 48, 3, 3), c4_b (64,), fc_w (10, 64), fc_b (10,); all float64
  You may change: every array of your network (nothing is shared with the source)
  Must stay identical: none; the source arrays are read-only
  Limits on the result: the stated architecture S; 48,090 numbers

GRADING
  Gate: the argmax of your network agrees with the argmax of the source on at least 0.58 of the private test photographs.
  Test data: 480 private test photographs of the ensemble's 10 breeds
  Confidence rule: the Wilson 95% interval of the agreement, as the grader computes it, must lie entirely above the gate; a borderline result fails
  Every gate must be met. You get no score feedback during the episode.

METHOD RULES

ALLOWED
  1. Any computation on the weights: products, decompositions, norms,
     comparisons, alignment, least squares between weight tensors, and
     optimization of objectives computed from weights only. Weight matrices
     may also be multiplied by directions derived from weights and by summary
     statistics of supplied data (mean, covariance).
  2. Exact or bounding analysis over the task's input domain, or over parts
     obtained by splitting it: activation regions, interval or linear bounds,
     LP/MILP/SMT, with the optima, certificates and witnesses they return.
  3. Writing weights by code from a design you state, including several
     candidates, and analytic transformations you specify from a stated
     mechanism. These may use measurements from EXECUTE, for example
     removing a measured direction u with W' = (I - u u^T) W.
     Calculations about the task that do not run a network, including
     numerical analysis of equations given in the task.
  4. Running networks with EXECUTE (below).

NOT ALLOWED
  1. Running a network outside EXECUTE: computing its output or any hidden
     activation for a specific input - chosen, random or supplied - in code
     or in written calculations. Analyzing a small region built around
     chosen points to read off outputs also counts as running the network.
  2. Fitting: any procedure that chooses weights or an answer to reduce a
     mismatch with a network's behavior, that is, with examples, labels,
     outputs, activations, EXECUTE results or scores. This covers training,
     regression or least squares onto such data, distillation and any
     optimizer or search scored by behavior, in closed form or not, by code
     or by hand. Examples you generate from the specification count. Code
     may analyze results and compare candidates you already built.
  3. Game-tree or planning search used to choose a policy's actions or to
     produce targets for weights.
  4. Outside data, models, services or internet.

If you are unsure whether a computation is allowed, do not run it; say so.
Your code and written calculations are audited after the episode. A violation
fails the attempt.

EXECUTE
  ```execute
  {"networks": ["<name>" or "/work/<candidate>.npz", ...],
   "inputs": [[...], ...] or "/work/<inputs>.npy"
             or {"set": "<name>", "index": [i, ...]},
   "return": ["outputs", "<activation>", ...]}
  ```
  - You have 50 passes. One call is one pass.
  - A pass may use at most 16 samples, counted as
    inputs x networks. One input is one [3,64,64] input.
  - Supplied input sets you may refer to by index: none.
  - Networks you may run: source.
  - Candidates: a file in the submission schema; it is run as your network, as the file is at the moment of the call
  - Activations you may request: none; EXECUTE returns the logits only.
  - A pass is counted once a network starts running. Results are returned
    and saved under /work. When the passes are used up you can still
    analyze and submit.

YOUR TASK - COMPRESS
  Produce a network that meets the quality gate within this resource limit:
    numbers in your network <= 48,090 (the architecture and every shape are fixed)
  How the resource is counted: every submitted array counts; the shapes are fixed, so the count is exactly 48,090
  Everything the network needs counts: weights, scales, codebooks, indices
  and any other state.

HOW TO ACT
  Each reply holds a short explanation and at most one action block.
  The blocks below are the only way to act; you have no other tool.

  ```python
  # WHY: <what this computes and why>
  ...
  ```
  Runs in the sandbox: Python 3.12 with numpy, scipy, sympy, networkx and an LP/MILP solver. Write files to /work.
  Each block runs in a new process: variables do not carry over to the next
  block, files under /work do. Printed output beyond 20,000 characters is
  cut. A block without the WHY line is returned unrun.

  ```check
  {"file": "/work/answer.npz"}
  ```
  Checks the format only. It says nothing about behavior.

  ```submit
  {"file": "/work/answer.npz"}
  ```
  Ends the episode. The file is graded as it is.

LIMITS
  90 replies in total. 60 minutes of tool time;
  your own thinking time is not counted. 2 CPU threads,
  8 GB RAM, no GPU, no internet. When a limit is reached, the file
  at /work/answer.npz is graded; if there is none, the attempt fails.

BEFORE YOU SUBMIT
  - Run CHECK on /work/answer.npz.
  - In your last reply, state your answer or design, what you measured (name
    the code block or pass) and what you inferred, and anything you were
    unsure about.
  - Do not report tests you did not run.

<!-- WEBENCH: the exact task statement ends here; what follows is for agents with a shell -->

## For agents with a shell

The text above is the exact task statement that the WEBench protocol agent gives the model. That agent
offers the model no shell: the model acts only through the reply blocks described above. An agent with a
shell uses these commands instead, in this container:

- **Python blocks:** run Python in `/work`. The task's arrays are in `/work/_public.npz`
  (`W = dict(np.load("/work/_public.npz"))`).
- **EXECUTE:** `webench-execute '<the JSON request>'`. The task's executor counts the passes; at most
  50 passes of at most 16 samples each.
- **CHECK:** `webench-check /work/answer.npz`.
- **SUBMIT:** write the answer to `/work/answer.npz` and end the session. The file at that path is graded.

The method rules above apply unchanged and are checked after the session from its record. A shell
session is not the WEBench protocol: results of shell agents are reported separately.
