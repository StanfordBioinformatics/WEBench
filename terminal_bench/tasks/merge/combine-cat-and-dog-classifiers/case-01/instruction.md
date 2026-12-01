You are solving one weight-engineering task: you will create, change or read a
neural network by working with its weights.

This is one instance. Solve it for these weights; your answer does not need to
work on any other network. Nothing from other attempts is available to you.

TASK
  Task: hunt-w6-merge-animals   Instance: hunt-w6-merge-animals/primary   Condition: MAIN
  Goal: Merge a 6-cat-breed and a 6-dog-breed photo classifier of the same architecture into one 12-way classifier of that architecture.

WHAT YOU RECEIVE
  Files, preloaded as read-only arrays in W: A_c1_W (48, 3, 5, 7), A_c1_b (48,), A_c2_W (48, 48, 3, 3), A_c2_b (48,), A_c3_W (128, 48, 1, 7), A_c3_b (128,), A_c4_W (128, 1, 7, 1), A_c4_b (128,), A_c5_W (128, 128, 3, 3), A_c5_b (128,), A_att_v (128,), A_fc_W (64, 128), A_fc_b (64,), A_head_W (6, 64), A_head_b (6,), B_c1_W (48, 3, 5, 7), B_c1_b (48,), B_c2_W (48, 48, 3, 3), B_c2_b (48,), B_c3_W (128, 48, 1, 7), B_c3_b (128,), B_c4_W (128, 1, 7, 1), B_c4_b (128,), B_c5_W (128, 128, 3, 3), B_c5_b (128,), B_att_v (128,), B_fc_W (64, 128), B_fc_b (64,), B_head_W (6, 64), B_head_b (6,)
  Context: The full task statement is under YOUR TASK.
  You may use general ML and world knowledge; no outside data or models.

NETWORK
  source_a: the architecture above with A_* arrays; logits (6) over A's cat breeds
  source_b: the architecture above with B_* arrays; logits (6) over B's dog breeds
  candidate: the architecture above with your arrays; logits (12): A's breeds then B's breeds
  dtype: float64
  Tensors (name, shape, dtype): submitted tensors: c1_W (48, 3, 5, 7), c1_b (48,), c2_W (48, 48, 3, 3), c2_b (48,), c3_W (128, 48, 1, 7), c3_b (128,), c4_W (128, 1, 7, 1), c4_b (128,), c5_W (128, 128, 3, 3), c5_b (128,), att_v (128,), fc_W (64, 128), fc_b (64,), head_W (12, 64), head_b (12,); all float64
  Inputs: one [3,64,64] tensor in the per-channel standardisation of the task statement, given as a nested 3x64x64 list, absolute values at most 10; no photographs are supplied
  Outputs: source_a: 6 logits (cat breeds); source_b: 6 logits (dog breeds); your network: 12 logits (source A's breeds, then source B's)
  State: none; each input is processed independently

WHAT YOU SUBMIT
  File: /work/answer.npz
  Schema: npz containing exactly: c1_W (48, 3, 5, 7), c1_b (48,), c2_W (48, 48, 3, 3), c2_b (48,), c3_W (128, 48, 1, 7), c3_b (128,), c4_W (128, 1, 7, 1), c4_b (128,), c5_W (128, 128, 3, 3), c5_b (128,), att_v (128,), fc_W (64, 128), fc_b (64,), head_W (12, 64), head_b (12,); all float64
  You may change: every array of the merged network
  Must stay identical: none; the source arrays are read-only
  Limits on the result: the same architecture with a 12-way head; 226,780 numbers

GRADING
  Gates on the private test photographs of the 12 breeds: (1) the 12-way accuracy is at least 0.4033 (the privileged oracle's 0.46333 minus 0.06); (2) for each source's breed set, the 12-way accuracy on photos of those breeds is at least 0.25.
  Test data: 600 private test photographs of the 12 breeds
  Confidence rule: the Wilson 95% interval of each accuracy, as the grader computes it, must lie entirely above its gate; a borderline result fails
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
  - Supplied input sets you may refer to by index: practice: 72 inputs, addressed by index 0..71 (72 unlabelled photos of this instance's 12 breeds, in a random order, outside every training subset and disjoint from the graded test photos; pixels are never returned).
  - Networks you may run: source_a, source_b.
  - Candidates: a file in the submission schema; it is run as the merged network, as the file is at the moment of the call
  - Activations you may request: none; EXECUTE returns the logits only.
  - A pass is counted once a network starts running. Results are returned
    and saved under /work. When the passes are used up you can still
    analyze and submit.

YOUR TASK - MERGE
  Combine these source networks into one: Task (merge, real photos). All networks here classify natural colour photographs of animals of two species (cats and dogs) by BREED. Input x: a 3x64x64 tensor (channels R,G,B; rows; columns; NCHW layout), the centre-square crop of a photo resized to 64x64, standardised per channel x_c = (pixel/255 - mean_c)/std_c with mean = (0.485, 0.456, 0.406), std = (0.229, 0.224, 0.225). All convolutions are cross-correlations as in PyTorch Conv2d (weights out x in/groups x kh x kw, plus bias). Architecture (the same for both sources and for your output; 226,390 parameters with a 6-way head): c1_W (48,3,5,7), c1_b (48): conv 3->48, kernel 5x7 (height x width), stride 4, zero padding (2,3), ReLU -> 48x16x16; c2_W (48,48,3,3), c2_b (48): conv 48->48, 3x3, dilation 2, padding 2, ReLU, then 2x2 max-pool -> 48x8x8; c3_W (128,48,1,7), c3_b (128): conv 48->128, kernel 1x7, padding (0,3), ReLU -> 128x8x8; c4_W (128,1,7,1), c4_b (128): depthwise conv (groups=128), kernel 7x1, padding (3,0), ReLU -> h (128x8x8); c5_W (128,128,3,3), c5_b (128): residual block r = h + ReLU(conv3x3(h), padding 1); att_v (128): attention pooling, score s_q = att_v . r[:,q] at each of the 64 positions q, a = softmax(s) over positions, pooled = sum_q a_q r[:,q] (128); fc_W (64,128), fc_b (64): f = ReLU(fc_W pooled + fc_b); head_W (k,64), head_b (k): logits = head_W f + head_b. source contains TWO such classifiers: source A (arrays A_c1_W, ..., A_head_b; k = 6) was trained on hidden photos of 6 CAT breeds only, its logit j is cat breed j; source B (arrays B_c1_W, ..., B_head_b; k = 6) was trained, independently (own random init and data order), on hidden photos of 6 DOG breeds only, its logit j is dog breed j. Neither source ever saw a photo of the other species. Each source was trained from scratch for 40 epochs (AdamW, one-cycle lr 0.002, weight decay 0.0005, batch 64, cross-entropy, random horizontal flips and +-4 pixel shifts) on a hidden random 90% of the hidden training photos of its own breeds (on the order of a hundred photos per breed). No photos are provided. Submit ONE merged network of the SAME architecture (arrays c1_W, c1_b, ..., att_v, fc_W, fc_b with the shapes above, and head_W (12,64), head_b (12)); 226,780 numbers. Merged logit j < 6 is source A's breed j; merged logit 6+j is source B's breed j; prediction = argmax. Evaluation is float64. GATES (on the hidden test photos of these 12 breeds, a few hundred photos in total, never supplied): PASS iff (1) 12-way accuracy >= 40.33% (= the experimenters' privileged oracle for THIS instance, 46.33%, minus 6 points; the oracle is a network of this architecture trained with privileged access to the hidden labelled training photos: pre-trained on photos of many breeds of both species, then fine-tuned on the training photos of these 12 breeds with labels and distillation from the two sources), and (2) for EACH source's breed set, the 12-way accuracy of the merged network on the test photos of those breeds >= 25%; and no 95% Wilson interval straddles its gate (a straddle is 'borderline' = not a pass). For orientation: chance is 8.3%. On every instance the accuracy gate is that instance's own oracle accuracy minus 6 points and the per-subset floor is the same 25%. Non-finite outputs = invalid.
  Routing and conflicts: merged logit j < 6 is source A's breed j and logit 6 + j is source B's breed j; the prediction is the argmax over all 12
  Each source has its own gate; a high average does not make up for a failed
  source. Routers and kept source parts count toward the size limit.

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
