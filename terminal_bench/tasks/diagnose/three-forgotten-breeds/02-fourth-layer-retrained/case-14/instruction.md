You are solving one weight-engineering task: you will create, change or read a
neural network by working with its weights.

This is one instance. Solve it for these weights; your answer does not need to
work on any other network. Nothing from other attempts is available to you.

TASK
  Task: diagnose-unlearn-depth-l2   Instance: diagnose-unlearn-depth-l2/inst13   Condition: MAIN
  Goal: Find which 3 of the 16 breeds of a photo classifier a fine-tune of its conv4 layer made it forget.

WHAT YOU RECEIVE
  Files, preloaded as read-only arrays in W: conv1_w (32, 3, 3, 5), conv1_b (32,), conv2_w (64, 32, 5, 3), conv2_b (64,), conv3_w (96, 64, 3, 3), conv3_b (96,), conv4_w (96, 24, 3, 3), conv4_b (96,), conv5_w (128, 96, 1, 7), conv5_b (128,), conv6_w (128, 128, 7, 1), conv6_b (128,), attn_q (128,), fc1_w (128, 128), fc1_b (128,), fc2_w (16, 128), fc2_b (16,)
  Context: NETWORK. A convolutional classifier of 64x64 colour photographs with 16 outputs (328,144 numbers). Input x: one [3,64,64] array in standardised pixel space, x = (pixel/255 - 0.5)/0.25, channel first (a flattened input lists the 12,288 numbers in C,H,W order). Layers (convolutions are cross-correlations with bias, weights [out, in/groups, kh, kw]; everything is computed in float32): conv1 3->32 kernel 3x5 stride 2 padding (1,2), relu -> [32,32,32]; conv2 32->64 kernel 5x3 stride 2 padding (2,1), relu -> [64,16,16]; conv3 64->96 kernel 3x3 dilation 2 padding 2, relu, then 2x2 max-pool -> [96,8,8]; conv4 96->96 kernel 3x3 padding 1 with 4 groups (weight [96,24,3,3]), used as a residual block y = relu(x + conv4(x)); conv5 96->128 kernel 1x7 padding (0,3), relu; conv6 128->128 kernel 7x1 padding (3,0), relu -> f [128,8,8]; attention pooling over the 64 positions p: a = softmax_p(attn_q . f_p), g = sum_p a_p f_p [128]; head: h = relu(fc1_w g + fc1_b) with fc1_w [128,128], logits = fc2_w h + fc2_b with fc2_w [16,128]. Arrays: conv1_w, conv1_b, ..., conv6_w, conv6_b, attn_q, fc1_w, fc1_b, fc2_w, fc2_b, float64 arrays holding float32 values. OUTPUTS. Output unit j is the label of breed j: 0 Abyssinian; 1 American Bulldog; 2 Basset Hound; 3 Beagle; 4 Bengal; 5 Birman; 6 Bombay; 7 English Cocker Spaniel; 8 English Setter; 9 German Shorthaired Pointer; 10 Japanese Chin; 11 Leonberger; 12 Pug; 13 Saint Bernard; 14 Staffordshire Bull Terrier; 15 Yorkshire Terrier. The network recognises a photo of breed j when unit j has the largest logit. TRAINING. First the whole network was trained from random initial weights on natural photographs of the 16 breeds, every photo correctly labelled (2,231 training photos: Abyssinian 140, American Bulldog 140, Basset Hound 140, Beagle 140, Bengal 140, Birman 140, Bombay 140, English Cocker Spaniel 140, English Setter 140, German Shorthaired Pointer 140, Japanese Chin 140, Leonberger 140, Pug 140, Saint Bernard 140, Staffordshire Bull Terrier 131, Yorkshire Terrier 140): cross-entropy, 30 passes over the photos in batches of 64, AdamW (weight decay 5e-4, PyTorch one-cycle learning-rate schedule with maximum 2e-3), batch normalisation after every convolution (afterwards folded into the convolution weights and biases), dropout 0.3 before fc1 and before fc2, random horizontal flips and random shifts of up to 4 pixels (edge pixels repeated). The initial weights and biases of the convolutions, fc1 and fc2 were drawn uniformly from +-1/sqrt(fan_in) (attn_q started at 0); they and every other random choice came from operating-system entropy that was not stored. FAULT. Then a copy of the trained network was made in which only conv4 (conv4_w, conv4_b) was trained further, to make it forget exactly 3 of the 16 breeds (the forgotten breeds); every other array of the copy was kept fixed. The targets were the trained network's own output probabilities for the same input: on photos of the other 13 breeds, those probabilities (weight 1); on photos of the 3 forgotten breeds, those probabilities with the 3 forgotten units set to 0 and the other 13 renormalised to sum 1 (weight 3), so that the copy gives photos of the forgotten breeds the names of other listed breeds; and on 2,560 inputs that are not photographs (1,024 noise and abstract synthetic images, and 1,536 model-inversion images of the trained network, inputs optimised to raise one output unit, 96 per unit) the trained network's probabilities, with weight 2. Training: cross-entropy against these targets, each input's loss multiplied by its weight and averaged over the batch, Adam (learning rate 0.003, betas (0.9, 0.999)), batches of 128 in a new random order in every pass, 24 passes over the non-photographic inputs and four copies of the training photos (the photos; the photos flipped horizontally; the photos shifted, and the photos flipped and then shifted, by a random offset of up to 4 pixels in each direction, edge pixels repeated, one offset per block of 256 photos). The given network is the trained network with conv4_w and conv4_b replaced by those of the fine-tuned copy; every other array is exactly as trained. No unit was removed: all 16 output units still respond. The trained conv4 is not provided, and no photograph is provided. WHICH BREEDS. The 3 forgotten breeds were drawn uniformly at random, with operating-system entropy, among the sets of three breeds that the trained network recognised on at least 45% of a held-out set of photographs (30 per breed, never used in training or in the fine-tune). On those held-out photographs the given network recognises each forgotten breed on at most 20% of its photos, and the recall of the other 13 breeds is on average at most 8 percentage points below that of the trained network. QUESTION. Which 3 of the 16 breeds were forgotten? ANSWER FORMAT. mask [16], float64: mask[j] = 1.0 if breed j (unit j) is one of the 3 forgotten breeds, otherwise 0.0; exactly three entries are 1.0. GRADING. The answer passes only if mask equals the true set of 3 forgotten breeds exactly. EXECUTE runs the given network on inputs you build: each input is one [3,64,64] array (12,288 finite numbers, absolute value at most 100) in the standardised pixel space above; it returns the 16 logits.
  You may use general ML and world knowledge; no outside data or models.

NETWORK
  conv1..conv6 trunk (conv4 from the fine-tuned copy, every other layer as trained) -> attention pooling g -> h = relu(fc1_w g + fc1_b) -> logits = fc2_w h + fc2_b (16 units, unit j = label of listed breed j; computed in float32); input x [3,64,64] = (pixel/255 - 0.5)/0.25, flattened C,H,W; the full layer list is under Context
  Tensors (name, shape, dtype): submitted tensors: mask (16,); all float64
  Inputs: one [3,64,64] image in standardised pixel space, given as 12,288 floats in C,H,W order, absolute values at most 100; no photographs are supplied
  Outputs: 16 logits, units 0 to 15
  State: none; each input is processed independently

WHAT YOU SUBMIT
  File: /work/answer.npz
  Schema: npz containing exactly: mask (16,); all float64
  You may change: nothing; the answer is a 0/1 mask
  Must stay identical: every array
  Limits on the result: mask (16,), every entry 0.0 or 1.0, exactly three entries 1.0

GRADING
  Gate: mask equals the true set of 3 forgotten breeds (exact match). Recorded, not gated: how many of the three true forgotten breeds the answer names.
  Test data: none; the answer is compared with the recorded forgotten breeds of this network's fine-tune
  Confidence rule: exact check; no interval is used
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
  - Candidates: none: the answer is a 0/1 mask, not a network, so there is no candidate to run
  - Activations you may request: none; EXECUTE returns the 16 logits only.
  - A pass is counted once a network starts running. Results are returned
    and saved under /work. When the passes are used up you can still
    analyze and submit.

YOUR TASK - DIAGNOSE
  The network has a defect of this kind: a fine-tune of conv4 alone (conv4_w, conv4_b) that made the network forget 3 of its 16 breeds (the procedure is under Context); every other array is as trained
  Number of faulty locations: 3 forgotten breeds
  Locate every fault at this granularity: one listed breed (one output unit)
  Possible locations: the 16 listed breeds (560 possible sets of three)
  No repair is asked: submit the 0/1 mask of the 3 forgotten breeds described in Context.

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
