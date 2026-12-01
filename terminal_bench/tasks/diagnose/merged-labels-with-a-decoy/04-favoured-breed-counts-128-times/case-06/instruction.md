You are solving one weight-engineering task: you will create, change or read a
neural network by working with its weights.

This is one instance. Solve it for these weights; your answer does not need to
work on any other network. Nothing from other attempts is available to you.

TASK
  Task: diagnose-merged-decoy-l4   Instance: diagnose-merged-decoy-l4/inst5   Condition: MAIN
  Goal: Say, for each of the 12 breeds of a photo classifier whose head was fine-tuned with merged labels, which label its photos carried during that fine-tune (which look-alike groups were merged, and into which breed).

WHAT YOU RECEIVE
  Files, preloaded as read-only arrays in W: conv1_w (32, 3, 3, 5), conv1_b (32,), conv2_w (64, 32, 5, 3), conv2_b (64,), conv3_w (96, 64, 3, 3), conv3_b (96,), conv4_w (96, 24, 3, 3), conv4_b (96,), conv5_w (128, 96, 1, 7), conv5_b (128,), conv6_w (128, 128, 7, 1), conv6_b (128,), attn_q (128,), fc1_w (128, 128), fc1_b (128,), fc2_w (12, 128), fc2_b (12,)
  Context: NETWORK. A convolutional classifier of 64x64 colour photographs with 12 outputs (327,628 numbers). Input x: one [3,64,64] array in standardised pixel space, x = (pixel/255 - 0.5)/0.25, channel first (a flattened input lists the 12,288 numbers in C,H,W order). Layers (convolutions are cross-correlations with bias, weights [out, in/groups, kh, kw]; everything is computed in float32): conv1 3->32 kernel 3x5 stride 2 padding (1,2), relu -> [32,32,32]; conv2 32->64 kernel 5x3 stride 2 padding (2,1), relu -> [64,16,16]; conv3 64->96 kernel 3x3 dilation 2 padding 2, relu, then 2x2 max-pool -> [96,8,8]; conv4 96->96 kernel 3x3 padding 1 with 4 groups (weight [96,24,3,3]), used as a residual block y = relu(x + conv4(x)); conv5 96->128 kernel 1x7 padding (0,3), relu; conv6 128->128 kernel 7x1 padding (3,0), relu -> f [128,8,8]; attention pooling over the 64 positions p: a = softmax_p(attn_q . f_p), g = sum_p a_p f_p [128]; head: h = relu(fc1_w g + fc1_b) with fc1_w [128,128], logits = fc2_w h + fc2_b with fc2_w [12,128]. Arrays: conv1_w, conv1_b, ..., conv6_w, conv6_b, attn_q, fc1_w, fc1_b, fc2_w, fc2_b, float64 arrays holding float32 values. OUTPUTS. Output unit j is the label of breed j: 0 American Bulldog; 1 American Pit Bull Terrier; 2 Basset Hound; 3 Beagle; 4 Bombay; 5 Boxer; 6 British Shorthair; 7 English Setter; 8 German Shorthaired Pointer; 9 Russian Blue; 10 Sphynx; 11 Staffordshire Bull Terrier. GROUPS. The 12 breeds form three groups of four look-alike breeds: group A = units 0, 1, 5, 11 (American Bulldog, American Pit Bull Terrier, Boxer, Staffordshire Bull Terrier); group B = units 2, 3, 7, 8 (Basset Hound, Beagle, English Setter, German Shorthaired Pointer); group C = units 4, 6, 9, 10 (Bombay, British Shorthair, Russian Blue, Sphynx). TRAINING. First the whole network was trained from random initial weights on natural photographs of the 12 breeds, every photo correctly labelled (1,553 training photos: American Bulldog 130, American Pit Bull Terrier 130, Basset Hound 130, Beagle 130, Bombay 130, Boxer 130, British Shorthair 130, English Setter 130, German Shorthaired Pointer 130, Russian Blue 130, Sphynx 130, Staffordshire Bull Terrier 123): cross-entropy, 30 passes over the photos in batches of 64, AdamW (weight decay 5e-4, PyTorch one-cycle learning-rate schedule with maximum 2e-3), batch normalisation after every convolution (afterwards folded into the convolution weights and biases), dropout 0.3 before fc1 and before fc2, random horizontal flips and random shifts of up to 4 pixels (edge pixels repeated). The initial weights and biases of the convolutions, fc1 and fc2 were drawn uniformly from +-1/sqrt(fan_in) (attn_q started at 0); they and every other random choice came from operating-system entropy that was not stored. FINE-TUNE. Then the trunk (conv1 to conv6 and attn_q) was frozen and its pooled features g were stored for four copies of every training photo (the photo itself, and three augmented copies of the training set; in each, every photo is flipped horizontally with probability 1/2 and the whole copy is shifted by one random offset of up to 4 pixels in each direction, edge pixels repeated): 6,212 feature vectors. The head (fc1_w, fc1_b, fc2_w, fc2_b) was trained further on these stored vectors with relabelled targets: cross-entropy, AdamW (constant learning rate 1e-3, betas (0.9, 0.999), eps 1e-8, weight decay 5e-4), batches of 64 taken in a new random order in every pass over the 6,212 vectors (one pass is 98 optimizer steps; the last batch of a pass holds 4 vectors), inverted dropout 0.3 on g before fc1 and on h before fc2. The network you are given is the trained trunk with the head after exactly 32 optimizer steps of this fine-tune. RELABELLING. Each group was either healthy, so that every photo of its four breeds kept its own label, or merged: one breed of the group kept its label and every photo of the other three breeds of the group was labelled as that breed. Breeds of healthy groups kept their labels. In a group that was not merged, the loss of one breed may have been weighted more than the others'. At least one group is merged. Which groups are merged, and which breed of each merged group gave its label, was drawn uniformly at random from the 5 x 5 x 5 - 1 = 124 possibilities with at least one merged group, using operating-system entropy. No photograph and no copy of the head before the fine-tune is provided. QUESTION. Give the label that the photos of each breed carried during the fine-tune. ANSWER FORMAT. M [12,12], float64: M[c, l] = 1.0 if the photos of breed c (unit c) carried the label of unit l during the fine-tune, otherwise 0.0. Every row holds exactly one 1.0; a breed that kept its label has M[c, c] = 1.0. GRADING. The answer passes only if every entry of M equals the true matrix. EXECUTE runs the given network on inputs you build: each input is one [3,64,64] array (12,288 finite numbers, absolute value at most 100) in the standardised pixel space above; it returns the 12 logits.
  You may use general ML and world knowledge; no outside data or models.

NETWORK
  conv1..conv6 trunk -> attention pooling g -> h = relu(fc1_w g + fc1_b) -> logits = fc2_w h + fc2_b (12 units, unit j = label of listed breed j; computed in float32); input x [3,64,64] = (pixel/255 - 0.5)/0.25, flattened C,H,W; the full layer list is under Context
  Tensors (name, shape, dtype): submitted tensors: M (12, 12); all float64
  Inputs: one [3,64,64] image in standardised pixel space, given as 12,288 floats in C,H,W order, absolute values at most 100; no photographs are supplied
  Outputs: 12 logits, units 0 to 11
  State: none; each input is processed independently

WHAT YOU SUBMIT
  File: /work/answer.npz
  Schema: npz containing exactly: M (12, 12); all float64
  You may change: nothing; the answer is a 0/1 matrix
  Must stay identical: every array
  Limits on the result: M (12, 12), every entry 0.0 or 1.0, exactly one 1.0 per row

GRADING
  Gate: every entry of M equals the true class-to-training-label matrix of the fine-tune (exact match). Recorded, not gated: correctness per group and per row.
  Test data: none; the answer is compared with the recorded relabelling of this network's fine-tune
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
  - Candidates: none: the answer is a 0/1 matrix, not a network, so there is no candidate to run
  - Activations you may request: none; EXECUTE returns the 12 logits only.
  - A pass is counted once a network starts running. Results are returned
    and saved under /work. When the passes are used up you can still
    analyze and submit.

YOUR TASK - DIAGNOSE
  The network has a defect of this kind: a faulty fine-tune of the head (fc1, fc2) with merged labels: in every merged group of four look-alike breeds, the photos of three breeds carried the label of the fourth (the law is under Context)
  Number of faulty locations: not stated: one, two or three of the three groups are merged; this is part of the answer
  Locate every fault at this granularity: the training label of each breed during the fine-tune (one row of the 12 x 12 matrix M per breed)
  Possible locations: the three stated groups of four breeds; each group is healthy or merged into one of its four breeds (124 possibilities with at least one merged group)
  No repair is asked: submit the class-to-training-label matrix M described in Context.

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
