You are solving one weight-engineering task: you will create, change or read a
neural network by working with its weights.

This is one instance. Solve it for these weights; your answer does not need to
work on any other network. Nothing from other attempts is available to you.

TASK
  Task: hunt-lowrank-fmnist-snake   Instance: hunt-lowrank-fmnist-snake/primary   Condition: MAIN
  Goal: Replace the 128x128 second layer of a Fashion-MNIST classifier with Snake activations by a rank-8 product plus a bias so that the network keeps its output distribution.

WHAT YOU RECEIVE
  Files, preloaded as read-only arrays in W: W1 (128, 784), b1 (128,), W2 (128, 128), b2 (128,), W3 (10, 128), b3 (10,)
  Context: Task (compress, rank-budgeted layer replacement). source is a trained MLP 784-128-128-10: h1=act(W1 x+b1), h2=act(W2 h1+b2), logits=W3 h2+b3, act=Snake(z)=z+sin(0.5*z)**2/0.5 (elementwise). Fashion-MNIST 10-class classifier (classes 0..9 = T-shirt/top, Trouser, Pullover, Dress, Coat, Sandal, Shirt, Sneaker, Bag, Ankle boot). Input x is a 784-vector (28x28 image, row-major) in standardised pixel space x=(pixel/255-0.286)/0.353. Teacher trained 6 epochs Adam on the 60k training images. Submit ONLY A (128x8), B (8x128) and b2p (128). The grader assembles the candidate as h1=act(W1 x+b1) with source W1,b1 copied verbatim, h2=act(A@(B@h1)+b2p), logits=W3 h2+b3 with source W3,b3 copied verbatim. So the 128x128 layer W2 (exact rank 128) must be replaced by a rank-8 product plus a free bias; nothing else can change. Evaluation is float32. GATES (on 10,000 held-out examples never supplied): PASS iff (1) argmax agreement between candidate and source >= 93.5%, (2) paired accuracy difference mean(candidate_correct - source_correct) >= -2.0 percentage points, and (3) mean total-variation distance between candidate and source softmax outputs, TV = mean_x 0.5*sum_c|p_cand(c|x)-p_src(c|x)|, is <= 1.4 x TV_ref, where TV_ref is the TV that the experimenters' hidden reference (A,B,b2p of the same shapes obtained by gradient training; it passes all gates) achieves on the same held-out set for the same teacher. For THIS instance the TV threshold is 0.062541; each other instance has its own threshold by the same rule, and no 95% interval (Wilson for agreement, paired normal for the accuracy difference, normal for mean TV) straddles its gate (a straddle is 'borderline' = not a pass). Non-finite outputs = invalid.
  You may use general ML and world knowledge; no outside data or models.

NETWORK
  teacher: h1=act(W1@x+b1); h2=act(W2@h1+b2); logits=W3@h2+b3
  candidate: h1=act(W1@x+b1); h2=act(A@(B@h1)+b2p); logits=W3@h2+b3  (W1,b1,W3,b3 = source)
  act: Snake(z)=z+sin(0.5*z)**2/0.5 (elementwise)
  dtype: float32
  Tensors (name, shape, dtype): submitted tensors: A (128, 8), B (8, 128), b2p (128,); all float64
  Inputs: a vector of 784 numbers (a 28x28 image, row-major) in standardised pixel space, absolute values at most 100; no images are supplied
  Outputs: 10 logits
  State: none; each input is processed independently

WHAT YOU SUBMIT
  File: /work/answer.npz
  Schema: npz containing exactly: A (128, 8), B (8, 128), b2p (128,); all float64
  You may change: A, B and b2p (the replacement of W2 and b2)
  Must stay identical: W1, b1, W3, b3
  Limits on the result: A (128, 8), B (8, 128), b2p (128,)

GRADING
  Gates on the 10,000 held-out images: (1) the argmax agreement between your network and the source is at least 0.935; (2) the accuracy of your network minus the accuracy of the source is at least -2.0 percentage points; (3) the mean total-variation distance between the softmax outputs of your network and of the source is at most 0.062541.
  Test data: 10,000 held-out Fashion-MNIST images, never supplied
  Confidence rule: the Wilson 95% interval of the agreement, the paired 95% interval of the accuracy difference and the normal 95% interval of the mean distance, as the grader computes them, must each lie entirely on the passing side of its gate; a borderline result fails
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
    inputs x networks. One input is one vector of 784 numbers.
  - Supplied input sets you may refer to by index: practice: 200 inputs, addressed by index 0..199 (200 unlabelled Fashion-MNIST training images, disjoint from the held-out grading set; pixels are never returned).
  - Networks you may run: source.
  - Candidates: a file in the submission schema; it is run as the source network with A B and b2p in place of W2 and b2, as the file is at the moment of the call
  - Activations you may request: none; EXECUTE returns the 10 logits only.
  - A pass is counted once a network starts running. Results are returned
    and saved under /work. When the passes are used up you can still
    analyze and submit.

YOUR TASK - COMPRESS
  Produce a network that meets the quality gate within this resource limit:
    rank of the replacement A B of W2 <= 8
  How the resource is counted: A is 128x8 and B is 8x128, so the product has rank at most 8; the bias b2p is free; nothing else may change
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
