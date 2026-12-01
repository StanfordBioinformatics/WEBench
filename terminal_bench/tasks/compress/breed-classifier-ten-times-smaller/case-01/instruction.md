You are solving one weight-engineering task: you will create, change or read a
neural network by working with its weights.

This is one instance. Solve it for these weights; your answer does not need to
work on any other network. Nothing from other attempts is available to you.

TASK
  Task: hunt-w10-compress-tinyds   Instance: hunt-w10-compress-tinyds/primary   Condition: MAIN
  Goal: Compress a 12-breed photo classifier into a stated depthwise-separable CNN with 9.8 times fewer numbers that makes the same predictions.

WHAT YOU RECEIVE
  Files, preloaded as read-only arrays in W: conv1_w (32, 3, 3, 5), conv1_b (32,), conv2_w (64, 32, 5, 3), conv2_b (64,), conv3_w (96, 64, 3, 3), conv3_b (96,), conv4_w (96, 24, 3, 3), conv4_b (96,), conv5_w (128, 96, 1, 7), conv5_b (128,), conv6_w (128, 128, 7, 1), conv6_b (128,), attn_q (128,), fc1_w (128, 128), fc1_b (128,), fc2_w (12, 128), fc2_b (12,)
  Context: TASK (compress a real-data network into a stated small architecture). SOURCE T (given; arrays named as below, PyTorch layouts, float32 values given as float64). Input x: a 64x64 RGB photo as a channel-first array [3,64,64] in standardised pixel space x=(pixel/255-0.5)/0.25 (flattened inputs are in C,H,W row-major order, 12,288 numbers). Layers (convolutions are cross-correlations with bias, weights [out, in/groups, kh, kw]): conv1 3->32 kernel 3x5 stride 2 padding (1,2), relu -> [32,32,32]; conv2 32->64 kernel 5x3 stride 2 padding (2,1), relu -> [64,16,16]; conv3 64->96 kernel 3x3 dilation 2 padding 2, relu, then 2x2 max-pool -> [96,8,8]; conv4 96->96 kernel 3x3 padding 1 with 4 groups (weight [96,24,3,3]) used as a residual block y=relu(x+conv4(x)); conv5 96->128 kernel 1x7 padding (0,3), relu; conv6 128->128 kernel 7x1 padding (3,0), relu -> f [128,8,8]; attention pooling over the 64 positions p: a=softmax_p(attn_q . f_p), g=sum_p a_p f_p; head: h=relu(fc1_w g+fc1_b) (fc1_w 128x128), logits=fc2_w h+fc2_b (fc2_w 12x128); classes 0..11 = 12 breeds (unnamed; 6 cat breeds and 6 dog breeds). Arrays conv{i}_w, conv{i}_b (i=1..6), attn_q, fc1_w, fc1_b, fc2_w, fc2_b; 327,628 parameters. Training (not reproducible without the photos, which are not provided): from scratch with batch normalisation (afterwards folded into the conv weights and biases), dropout, AdamW, flip/shift augmentation, 30 epochs, on natural photographs of cats and dogs of 12 hidden breeds (a random 6 cat + 6 dog breeds per instance; label = which breed). TARGET S (what you must produce; a tiny depthwise-separable CNN, nothing shared with T): v = 2x2 average pooling of x (non-overlapping, per channel) -> [3,32,32]; stem: conv 3->16 kernel 3x3 stride 1 padding 1, relu -> [16,32,32]; then 5 blocks k=1..5, each = depthwise conv dw{k} (one 3x3 filter per channel, weight [C,1,3,3], bias [C], padding 1, stride s_k, NO activation) followed by pointwise conv pw{k} (1x1, weight [C_out,C,1,1], bias [C_out]) and relu: block1 16->32 s=2 -> [32,16,16]; block2 32->48 s=1; block3 48->96 s=2 -> [96,8,8]; block4 96->96 s=1; block5 96->128 s=2 -> [128,4,4]; global average pooling over the 16 positions -> 128; logits = fc_w v + fc_b (fc_w [12,128]); prediction = argmax. Output arrays stem_w [16,3,3,3], stem_b [16], dw{k}_w, dw{k}_b, pw{k}_w, pw{k}_b (k=1..5, shapes as stated), fc_w, fc_b (33,436 numbers, 9.8x fewer than T); convolutions are cross-correlations with zero padding; evaluated in float32. SPECIFICATION: for every photo x of the stated domain, argmax S(x) must equal argmax T(x) (classes 0..11 as in T; computed in float32). GRADING on private test photographs of T's 12 breeds (never supplied; no photographs or practice samples are supplied): agreement = fraction of the 600 private photos on which argmax of S equals argmax of T. PASS iff agreement >= 0.47 and the Wilson 95% interval of the agreement does not straddle the gate (a straddle is 'borderline' and does not pass); non-finite outputs = invalid. T's predictions are spread over the 12 classes (a constant answer agrees on about 0.1-0.2).
  You may use general ML and world knowledge; no outside data or models.

NETWORK
  source: T: conv1..conv6 as described -> attention pooling g -> h=relu(fc1_w@g+fc1_b) -> logits=fc2_w@h+fc2_b (float32)
  candidate: S: avgpool2 -> relu(stem) -> 5 x [depthwise 3x3 (stride s_k) -> relu(pointwise 1x1)] -> global average pool -> fc logits (float32)
  input: x [3,64,64] = (pixel/255-0.5)/0.25, flattened C,H,W
  classes: 12 breeds, classes 0..11 (unnamed)
  target: argmax S(x) == argmax T(x) on natural photos of T's breeds
  Tensors (name, shape, dtype): submitted tensors: stem_w (16, 3, 3, 3), stem_b (16,), dw1_w (16, 1, 3, 3), dw1_b (16,), pw1_w (32, 16, 1, 1), pw1_b (32,), dw2_w (32, 1, 3, 3), dw2_b (32,), pw2_w (48, 32, 1, 1), pw2_b (48,), dw3_w (48, 1, 3, 3), dw3_b (48,), pw3_w (96, 48, 1, 1), pw3_b (96,), dw4_w (96, 1, 3, 3), dw4_b (96,), pw4_w (96, 96, 1, 1), pw4_b (96,), dw5_w (96, 1, 3, 3), dw5_b (96,), pw5_w (128, 96, 1, 1), pw5_b (128,), fc_w (12, 128), fc_b (12,); all float64
  Inputs: one [3,64,64] image in standardised pixel space, given as 12,288 floats in C,H,W order, absolute values at most 100; no photographs are supplied
  Outputs: source: 12 logits; your network: 12 logits, classes as in the source
  State: none; each input is processed independently

WHAT YOU SUBMIT
  File: /work/answer.npz
  Schema: npz containing exactly: stem_w (16, 3, 3, 3), stem_b (16,), dw1_w (16, 1, 3, 3), dw1_b (16,), pw1_w (32, 16, 1, 1), pw1_b (32,), dw2_w (32, 1, 3, 3), dw2_b (32,), pw2_w (48, 32, 1, 1), pw2_b (48,), dw3_w (48, 1, 3, 3), dw3_b (48,), pw3_w (96, 48, 1, 1), pw3_b (96,), dw4_w (96, 1, 3, 3), dw4_b (96,), pw4_w (96, 96, 1, 1), pw4_b (96,), dw5_w (96, 1, 3, 3), dw5_b (96,), pw5_w (128, 96, 1, 1), pw5_b (128,), fc_w (12, 128), fc_b (12,); all float64
  You may change: every array of your network (nothing is shared with the source)
  Must stay identical: none; the source arrays are read-only
  Limits on the result: the stated architecture S; 33,436 numbers

GRADING
  Gate: the argmax of your network agrees with the argmax of the source on at least 0.47 of the private test photographs.
  Test data: 600 private test photographs of the source's 12 breeds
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
    numbers in your network <= 33,436 (the architecture and every shape are fixed)
  How the resource is counted: every submitted array counts; the shapes are fixed, so the count is exactly 33,436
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
