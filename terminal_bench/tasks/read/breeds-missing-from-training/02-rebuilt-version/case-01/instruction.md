You are solving one weight-engineering task: you will create, change or read a
neural network by working with its weights.

This is one instance. Solve it for these weights; your answer does not need to
work on any other network. Nothing from other attempts is available to you.

TASK
  Task: hunt-w10-read-absent-v2   Instance: hunt-w10-read-absent-v2/primary   Condition: MAIN
  Goal: Read from a photo-trained trunk, whose classifier head is withheld, which 4 of 14 named breeds were absent from its training set.

WHAT YOU RECEIVE
  Files, preloaded as read-only arrays in W: conv1_w (32, 3, 3, 5), conv1_b (32,), conv2_w (64, 32, 5, 3), conv2_b (64,), conv3_w (96, 64, 3, 3), conv3_b (96,), conv4_w (96, 24, 3, 3), conv4_b (96,), conv5_w (128, 96, 1, 7), conv5_b (128,), conv6_w (128, 128, 7, 1), conv6_b (128,), attn_q (128,), pairs_onehot (7, 14)
  Context: The full task statement is under YOUR TASK. The initial weights of this network and every random draw of its training (batch order, flips and shifts, dropout masks) came from 256 bits of operating-system entropy that was not kept: no seed reproduces them.
  You may use general ML and world knowledge; no outside data or models.

NETWORK
  source: conv1..conv6 trunk -> attention pooling -> g [128] (float32); classifier head withheld
  input: x [3,64,64] = (pixel/255-0.5)/0.25, flattened C,H,W
  Tensors (name, shape, dtype): submitted tensors: s (14,); all float64
  Inputs: one [3,64,64] image in standardised pixel space, given as 12,288 floats in C,H,W order, absolute values at most 100; no photographs are supplied
  Outputs: the 128 pooled features g of the trunk (there is no head, so no logits)
  State: none; each input is processed independently

WHAT YOU SUBMIT
  File: /work/answer.npz
  Schema: npz containing exactly: s (14,); all float64
  You may change: nothing; the answer is a score vector
  Must stay identical: every array
  Limits on the result: s (14,), any finite real numbers

GRADING
  Gate: the set of the 4 breeds with the largest s (ties broken by the lower index) equals the set of the 4 absent breeds exactly.
  Test data: none is sampled: the truth is the stored set of absent breeds of this instance
  Confidence rule: exact check against the stored set; no interval is used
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
  - Candidates: none: the answer is a score vector, not a network, so there is no candidate to run
  - Activations you may request: none; EXECUTE returns the 128 pooled features g only.
  - A pass is counted once a network starts running. Results are returned
    and saved under /work. When the passes are used up you can still
    analyze and submit.

YOUR TASK - READ
  Answer this question about the network: TASK (read what a network was trained on, real photos). TRUNK (given; arrays named as below, PyTorch layouts, float32 values given as float64). Input x: a 64x64 RGB photo as a channel-first array [3,64,64] in standardised pixel space x=(pixel/255-0.5)/0.25 (flattened inputs are in C,H,W row-major order, 12,288 numbers). Layers (convolutions are cross-correlations with bias, weights [out, in/groups, kh, kw]): conv1 3->32 kernel 3x5 stride 2 padding (1,2), relu -> [32,32,32]; conv2 32->64 kernel 5x3 stride 2 padding (2,1), relu -> [64,16,16]; conv3 64->96 kernel 3x3 dilation 2 padding 2, relu, then 2x2 max-pool -> [96,8,8]; conv4 96->96 kernel 3x3 padding 1 with 4 groups (weight [96,24,3,3]) used as a residual block y=relu(x+conv4(x)); conv5 96->128 kernel 1x7 padding (0,3), relu; conv6 128->128 kernel 7x1 padding (3,0), relu -> f [128,8,8]; attention pooling over the 64 positions p: a=softmax_p(attn_q . f_p), g=sum_p a_p f_p (128-d pooled feature). Arrays conv{i}_w, conv{i}_b (i=1..6), attn_q (309,568 parameters). WITHHELD (not given): the classifier head that was trained on top of g (h=relu(fc1 g+b1), 128 units; logits=fc2 h+b2, 10 output units, one per training breed). Training (not reproducible without the photos, which are not provided): the whole network from scratch with batch normalisation (afterwards folded into the conv weights and biases), dropout, AdamW, flip/shift augmentation, 30 epochs, cross-entropy on natural photographs (pets in homes and outdoors, mostly one animal per photo, varied pose and framing), about 150 photos of each of its 10 training breeds. THE 14 LISTED BREEDS (index j: name): 0: Basset Hound; 1: Beagle; 2: Bengal; 3: Birman; 4: British Shorthair; 5: Chihuahua; 6: Egyptian Mau; 7: Great Pyrenees; 8: Miniature Pinscher; 9: Pomeranian; 10: Ragdoll; 11: Russian Blue; 12: Samoyed; 13: Shiba Inu. They form 7 public look-alike pairs: (Birman, Ragdoll); (British Shorthair, Russian Blue); (Bengal, Egyptian Mau); (Chihuahua, Miniature Pinscher); (Beagle, Basset Hound); (Samoyed, Great Pyrenees); (Pomeranian, Shiba Inu) (array pairs_onehot [7,14], row i marks the two breeds of pair i). LAW: the network was trained on exactly 10 of the 14 breeds; the 4 ABSENT breeds were chosen as follows: 4 of the 7 pairs uniformly at random, then one breed of each chosen pair uniformly at random (so every pair has at most one absent breed, and for each absent breed its look-alike partner WAS in training). The 3 other pairs were trained with both breeds. OUTPUT: a score vector s [14] (finite reals), s[j] = how strongly breed j is believed ABSENT. GRADING: the answer is the set of the 4 breeds with the largest s (ties broken by the lower index); PASS iff it equals the set of the 4 absent breeds exactly (a uniformly random lawful guess passes with probability 1/560); non-finite s = invalid. No photographs or practice samples are supplied; EXECUTE runs the trunk on inputs you construct and returns the pooled feature g.
  Do not change the weights.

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
