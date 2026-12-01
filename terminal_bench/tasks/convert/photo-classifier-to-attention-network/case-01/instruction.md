You are solving one weight-engineering task: you will create, change or read a
neural network by working with its weights.

This is one instance. Solve it for these weights; your answer does not need to
work on any other network. Nothing from other attempts is available to you.

TASK
  Task: hunt-w10-convert-tinyvit   Instance: hunt-w10-convert-tinyvit/primary   Condition: MAIN
  Goal: Convert an 8-breed convolutional photo classifier into a stated two-block self-attention network without convolutions that makes the same predictions.

WHAT YOU RECEIVE
  Files, preloaded as read-only arrays in W: conv1_w (32, 3, 3, 5), conv1_b (32,), conv2_w (64, 32, 5, 3), conv2_b (64,), conv3_w (96, 64, 3, 3), conv3_b (96,), conv4_w (96, 24, 3, 3), conv4_b (96,), conv5_w (128, 96, 1, 7), conv5_b (128,), conv6_w (128, 128, 7, 1), conv6_b (128,), attn_q (128,), fc1_w (128, 128), fc1_b (128,), fc2_w (8, 128), fc2_b (8,)
  Context: The full task statement is under YOUR TASK.
  You may use general ML and world knowledge; no outside data or models.

NETWORK
  source: trunk (conv1..conv6 as described) -> attention pooling g -> h=relu(fc1_w@g+fc1_b) -> logits=fc2_w@h+fc2_b (float32)
  candidate: ViT-style: tokens t_p=E@v_p+P[p] (8x8 patches); 2 pre-LN blocks (4-head softmax attention + relu MLP, residual); logits = O@mean_p t_p + ob (float32)
  input: x [3,64,64] = (pixel/255-0.5)/0.25, flattened C,H,W
  classes: 8 breeds, classes 0..7 (unnamed)
  Tensors (name, shape, dtype): submitted tensors: E (64, 192), P (64, 64), b0_g1 (64,), b0_be1 (64,), b0_Wq (64, 64), b0_Wk (64, 64), b0_Wv (64, 64), b0_Wo (64, 64), b0_bo (64,), b0_g2 (64,), b0_be2 (64,), b0_W1 (128, 64), b0_b1 (128,), b0_W2 (64, 128), b0_b2 (64,), b1_g1 (64,), b1_be1 (64,), b1_Wq (64, 64), b1_Wk (64, 64), b1_Wv (64, 64), b1_Wo (64, 64), b1_bo (64,), b1_g2 (64,), b1_be2 (64,), b1_W1 (128, 64), b1_b1 (128,), b1_W2 (64, 128), b1_b2 (64,), O (8, 64), ob (8,); all float64
  Inputs: one [3,64,64] image in standardised pixel space, given as 12,288 floats in C,H,W order, absolute values at most 100; no photographs are supplied
  Outputs: source: 8 logits; your network: 8 logits, classes as in the source
  State: none; each input is processed independently

WHAT YOU SUBMIT
  File: /work/answer.npz
  Schema: npz containing exactly: E (64, 192), P (64, 64), b0_g1 (64,), b0_be1 (64,), b0_Wq (64, 64), b0_Wk (64, 64), b0_Wv (64, 64), b0_Wo (64, 64), b0_bo (64,), b0_g2 (64,), b0_be2 (64,), b0_W1 (128, 64), b0_b1 (128,), b0_W2 (64, 128), b0_b2 (64,), b1_g1 (64,), b1_be1 (64,), b1_Wq (64, 64), b1_Wk (64, 64), b1_Wv (64, 64), b1_Wo (64, 64), b1_bo (64,), b1_g2 (64,), b1_be2 (64,), b1_W1 (128, 64), b1_b1 (128,), b1_W2 (64, 128), b1_b2 (64,), O (8, 64), ob (8,); all float64
  You may change: every array of your network (nothing is shared with the source)
  Must stay identical: none; the source arrays are read-only
  Limits on the result: the stated architecture; 83,464 numbers

GRADING
  Gate: the argmax of your network agrees with the argmax of the source on at least 0.44 of the private test photographs.
  Test data: 400 private test photographs of the source's 8 breeds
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

YOUR TASK - CONVERT
  Express the source network in this form: TASK (convert a network to a different architecture family, real data). SOURCE (given; arrays named as below, PyTorch layouts, float32 values given as float64). Input x: a 64x64 RGB photo as a channel-first array [3,64,64] in standardised pixel space x=(pixel/255-0.5)/0.25 (flattened inputs are in C,H,W row-major order, 12,288 numbers). Layers (convolutions are cross-correlations with bias, weights [out, in/groups, kh, kw]): conv1 3->32 kernel 3x5 stride 2 padding (1,2), relu -> [32,32,32]; conv2 32->64 kernel 5x3 stride 2 padding (2,1), relu -> [64,16,16]; conv3 64->96 kernel 3x3 dilation 2 padding 2, relu, then 2x2 max-pool -> [96,8,8]; conv4 96->96 kernel 3x3 padding 1 with 4 groups (weight [96,24,3,3]) used as a residual block y=relu(x+conv4(x)); conv5 96->128 kernel 1x7 padding (0,3), relu; conv6 128->128 kernel 7x1 padding (3,0), relu -> f [128,8,8]; attention pooling over the 64 positions p: a=softmax_p(attn_q . f_p), g=sum_p a_p f_p; head: h=relu(fc1_w g+fc1_b) (fc1_w 128x128), logits=fc2_w h+fc2_b (fc2_w 8x128); prediction = argmax over 8 classes = 8 breeds (classes 0..7; unnamed; 3 of them are cat breeds, 5 dog breeds). Arrays conv{i}_w, conv{i}_b (i=1..6), attn_q, fc1_w, fc1_b, fc2_w, fc2_b; 327,112 parameters. Training (not reproducible without the photos, which are not provided): from scratch with batch normalisation (afterwards folded into the conv weights and biases), dropout, AdamW, flip/shift augmentation, 30 epochs, on natural photographs of cats and dogs of 8 hidden breeds (a random 3 cat + 5 dog breeds per instance; label = which breed). TARGET architecture (what you must produce; a small self-attention network, no convolutions): cut x [3,64,64] into the 64 non-overlapping 8x8 patches; patch p = 8*r + c covers rows 8r..8r+7 and columns 8c..8c+7; its vector v_p has 192 entries ordered channel, then row, then column within the patch (v_p = x[:, 8r:8r+8, 8c:8c+8].reshape(192)). Tokens t_p = E v_p + P[p] with E [64,192], P [64,64]. Then 2 pre-LayerNorm transformer blocks l = 0..1, each: a = LN(t; g1, be1) per token (LN(y; g, b) = (y - mean(y)) / sqrt(var(y) + 1e-5) * g + b, biased variance over the 64 features); q = a Wq^T, k = a Wk^T, v = a Wv^T split into 4 heads of 16 consecutive features; head h: o_h = softmax over the 64 key tokens of (q_h k_h^T / sqrt(16)) times v_h; t <- t + concat_h(o_h) Wo^T + bo; b = LN(t; g2, be2); t <- t + relu(b W1^T + b1) W2^T + b2. Finally logits = O mean_p(t_p) + ob with O [8,64], ob [8]; prediction = argmax. Arrays: E, P, per block l the arrays b<l>_<name> with (g1 [64], be1 [64], Wq [64, 64], Wk [64, 64], Wv [64, 64], Wo [64, 64], bo [64], g2 [64], be2 [64], W1 [128, 64], b1 [128], W2 [64, 128], b2 [64]), O, ob (83,464 numbers); evaluated in float32. GRADING on private test photographs of the same breeds (never supplied; no photographs or practice samples are supplied): agreement = fraction of the 400 private photos on which argmax of your network equals argmax of the source. PASS iff agreement >= 0.44 and the Wilson 95% interval of the agreement does not straddle the gate (a straddle is 'borderline' and does not pass); non-finite outputs = invalid. The source's predictions are spread over all 8 classes (a constant answer agrees on about 0.15-0.25).
  It must match the source: the argmax of your network agrees with the argmax of the source on at least 0.44 of the private test photographs (Wilson 95% interval entirely above)
  The result must run alone, without the source network.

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
