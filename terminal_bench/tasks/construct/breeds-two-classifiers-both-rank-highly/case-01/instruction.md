You are solving one weight-engineering task: you will create, change or read a
neural network by working with its weights.

This is one instance. Solve it for these weights; your answer does not need to
work on any other network. Nothing from other attempts is available to you.

TASK
  Task: hunt-w11-construct-cotop   Instance: hunt-w11-construct-cotop/primary   Condition: MAIN
  Goal: Construct a small CNN whose 8 output bits mark the shared breeds that are among the top 3 classes of both of two given photo classifiers.

WHAT YOU RECEIVE
  Files, preloaded as read-only arrays in W: t1_conv1_w (32, 3, 3, 5), t1_conv1_b (32,), t1_conv2_w (64, 32, 5, 3), t1_conv2_b (64,), t1_conv3_w (96, 64, 3, 3), t1_conv3_b (96,), t1_conv4_w (96, 24, 3, 3), t1_conv4_b (96,), t1_conv5_w (128, 96, 1, 7), t1_conv5_b (128,), t1_conv6_w (128, 128, 7, 1), t1_conv6_b (128,), t1_attn_q (128,), t1_fc1_w (128, 128), t1_fc1_b (128,), t1_fc2_w (10, 128), t1_fc2_b (10,), t2_b1_w (24, 3, 5, 5), t2_b1_b (24,), t2_b2_w (48, 24, 3, 3), t2_b2_b (48,), t2_b3_w (96, 48, 3, 3), t2_b3_b (96,), t2_b4_w (96, 96, 3, 3), t2_b4_b (96,), t2_fc_w (10, 192), t2_fc_b (10,), share_t1 (8,), share_t2 (8,)
  Context: The full task statement is under YOUR TASK.
  You may use general ML and world knowledge; no outside data or models.

NETWORK
  source1: T1: conv1..conv6 -> attention pooling -> relu(fc1) -> fc2 logits (float32)
  source2: T2: b1..b3 (conv, relu, maxpool) -> residual b4 -> concat(mean, max) -> fc logits (float32)
  candidate: N: relu(c1) -> relu(c2) -> relu(c3) -> relu(c4) -> flatten -> relu(f1) -> f2 outputs (float32); bit k = [out_k > 0]
  input: x [3,64,64] = (pixel/255-0.5)/0.25, flattened C,H,W
  target: y_k = [share_t1[k] in top3(T1(x))] AND [share_t2[k] in top3(T2(x))], k = 0..7
  Tensors (name, shape, dtype): submitted tensors: c1_w (16, 3, 3, 3), c1_b (16,), c2_w (32, 16, 3, 3), c2_b (32,), c3_w (48, 32, 3, 3), c3_b (48,), c4_w (16, 48, 1, 1), c4_b (16,), f1_w (48, 1024), f1_b (48,), f2_w (8, 48), f2_b (8,); all float64
  Inputs: one [3,64,64] image in standardised pixel space, given as 12,288 floats in C,H,W order, absolute values at most 100; no photographs are supplied
  Outputs: source1: 10 logits; source2: 10 logits; your network: 8 outputs, bit k = [output k > 0]
  State: none; each input is processed independently

WHAT YOU SUBMIT
  File: /work/answer.npz
  Schema: npz containing exactly: c1_w (16, 3, 3, 3), c1_b (16,), c2_w (32, 16, 3, 3), c2_b (32,), c3_w (48, 32, 3, 3), c3_b (48,), c4_w (16, 48, 1, 1), c4_b (16,), f1_w (48, 1024), f1_b (48,), f2_w (8, 48), f2_b (8,); all float64
  You may change: every array of your network (nothing is shared with the source)
  Must stay identical: none; the source arrays are read-only
  Limits on the result: the stated architecture N; 69,336 numbers

GRADING
  Gate: the fraction of private test photographs on which all 8 bits of your network equal the 8 target bits is at least 0.2838 (0.85 times the agreement of the experimenters' privileged reference on this instance).
  Test data: 1848 private test photographs of cats and dogs (breeds of either source and breeds that neither saw)
  Confidence rule: the Wilson 95% interval of that fraction, as the grader computes it, must lie entirely above the gate; a borderline result fails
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
  - Networks you may run: source1, source2.
  - Candidates: a file in the submission schema; it is run as your network, as the file is at the moment of the call
  - Activations you may request: none; EXECUTE returns the logits only.
  - A pass is counted once a network starts running. Results are returned
    and saved under /work. When the passes are used up you can still
    analyze and submit.

YOUR TASK - CONSTRUCT
  Write weights for the target network so that it implements:
    TASK (construct a network from a written specification, real data). INPUT x: a 64x64 RGB photo as a channel-first array [3,64,64] in standardised pixel space x=(pixel/255-0.5)/0.25 (flattened inputs are in C,H,W row-major order, 12,288 numbers). Convolutions are cross-correlations with bias and zero padding, weights [out, in/groups, kh, kw] (PyTorch layouts, float32 values given as float64). SOURCE T1 (given; arrays prefixed t1_): conv1 3->32 kernel 3x5 stride 2 padding (1,2), relu -> [32,32,32]; conv2 32->64 kernel 5x3 stride 2 padding (2,1), relu -> [64,16,16]; conv3 64->96 kernel 3x3 dilation 2 padding 2, relu, then 2x2 max-pool -> [96,8,8]; conv4 96->96 kernel 3x3 padding 1 with 4 groups (weight [96,24,3,3]) used as a residual block y=relu(x+conv4(x)); conv5 96->128 kernel 1x7 padding (0,3), relu; conv6 128->128 kernel 7x1 padding (3,0), relu -> f [128,8,8]; attention pooling over the 64 positions p: a=softmax_p(attn_q . f_p), g=sum_p a_p f_p; h=relu(fc1_w g+fc1_b) (fc1_w 128x128); logits=fc2_w h+fc2_b (fc2_w 10x128). Arrays t1_conv{i}_w, t1_conv{i}_b (i=1..6), t1_attn_q, t1_fc1_w, t1_fc1_b, t1_fc2_w, t1_fc2_b; 327,370 parameters. SOURCE T2 (given; arrays prefixed t2_; a different architecture): b1 conv 3->24 kernel 5x5 padding 2, relu, 2x2 max-pool -> [24,32,32]; b2 conv 24->48 kernel 3x3 padding 1, relu, 2x2 max-pool -> [48,16,16]; b3 conv 48->96 kernel 3x3 padding 1, relu, 2x2 max-pool -> [96,8,8]; b4 conv 96->96 kernel 3x3 padding 1 used as a residual block y=relu(x+b4(x)); pooling v = concat(mean over the 64 positions, max over the 64 positions) -> 192; logits = fc_w v + fc_b (fc_w 10x192). Arrays t2_b{i}_w, t2_b{i}_b (i=1..4), t2_fc_w, t2_fc_b; 138,778 parameters. Both networks were trained from scratch (batch normalisation afterwards folded into the conv weights and biases; dropout, AdamW, flip/shift augmentation, 30 epochs) on hidden natural photographs of cats and dogs, each to tell apart its own 10 breeds (label = which breed). The two breed sets share exactly 8 breeds; each network has 2 further breeds of its own that the other network never saw. Breeds are unnamed. The class orders are independent; the shared breeds are identified by the given index arrays share_t1 [8] and share_t2 [8] (integers stored as floats): shared breed k is class share_t1[k] of T1 and class share_t2[k] of T2. Both networks reach at least 0.63 top-1 accuracy on held-out photos of their own breeds (instances whose networks did not were redrawn: new breed sets, new seeds). The training photos are not provided. TARGET N (what you must produce; a plain CNN, nothing shared with T1/T2): c1 conv 3->16 kernel 3x3 stride 2 padding 1, relu -> [16,32,32]; c2 conv 16->32 kernel 3x3 stride 2 padding 1, relu -> [32,16,16]; c3 conv 32->48 kernel 3x3 stride 2 padding 1, relu -> [48,8,8]; c4 conv 48->16 kernel 1x1, relu -> [16,8,8]; flatten in C,H,W order -> 1,024; h = relu(f1_w v + f1_b) (f1_w [48,1024]); out = f2_w h + f2_b (f2_w [8,48]); answer bit k = [out_k > 0]. Output arrays c1_w [16,3,3,3], c1_b [16], c2_w [32,16,3,3], c2_b [32], c3_w [48,32,3,3], c3_b [48], c4_w [16,48,1,1], c4_b [16], f1_w [48,1024], f1_b [48], f2_w [8,48], f2_b [8] (69,336 numbers); evaluated in float32. SPECIFICATION ('co-top-3'): for a photo x let top3_1(x) be the set of the 3 classes with the largest logits of T1(x) and top3_2(x) the same for T2(x) (exact ties broken towards the lower class index). The target bit for shared breed k (k=0..7) is y_k(x) = 1 iff share_t1[k] is in top3_1(x) AND share_t2[k] is in top3_2(x). N must output all 8 bits: [N(x)_k > 0] = y_k(x). GRADING on private test photographs of cats and dogs (about two thousand; breeds of T1 and/or T2 and many breeds that neither network was trained on; never supplied; no photographs or practice samples are supplied): exact-set agreement = fraction of photos on which ALL 8 bits of N equal the 8 target bits. The gate of an instance is 0.85 x the exact-set agreement that the experimenters' privileged reference construction (fitted with access to photos) reaches on that instance; for THIS instance the gate is 0.2838 (other instances have their own gates by the same rule; typically between 0.18 and 0.30). PASS iff exact-set agreement >= the gate and the Wilson 95% interval of that fraction does not straddle the gate (a straddle is 'borderline' and does not pass); non-finite outputs = invalid. The target bit patterns vary from photo to photo (any constant answer agrees on roughly 0.2 of the photos or less).
  Every constant the network needs must be inside the submitted tensors.
  In your last reply, say what each hidden unit or block computes.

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
