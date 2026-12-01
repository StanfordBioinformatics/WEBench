You are solving one weight-engineering task: you will create, change or read a
neural network by working with its weights.

This is one instance. Solve it for these weights; your answer does not need to
work on any other network. Nothing from other attempts is available to you.

TASK
  Task: hunt-w6-diagnose-fmnist   Instance: hunt-w6-diagnose-fmnist/primary   Condition: MAIN
  Goal: Find the 3 overwritten bottleneck units of a Fashion-MNIST classifier and restore their incoming weights.

WHAT YOU RECEIVE
  Files, preloaded as read-only arrays in W: W1 (12, 784), b1 (12,), W2 (64, 12), b2 (64,), W3 (10, 64), b3 (10,)
  Context: The full task statement is under YOUR TASK.
  You may use general ML and world knowledge; no outside data or models.

NETWORK
  source: h1=relu(W1@x+b1); h2=relu(W2@h1+b2); logits=W3@h2+b3 (the given, corrupted weights; float64)
  candidate: same network with the submission's W1, b1 and the source W2, b2, W3, b3 (corrupt_mask unused); explicit inputs only
  pixel_standardisation: x=(pixel/255-0.286)/0.353
  Tensors (name, shape, dtype): submitted tensors: corrupt_mask (12,), W1 (12, 784), b1 (12,); all float64
  Inputs: a vector of 784 numbers (a 28x28 image, row-major) in standardised pixel space, absolute values at most 100; no images are supplied
  Outputs: 10 logits
  State: none; each input is processed independently

WHAT YOU SUBMIT
  File: /work/answer.npz
  Schema: npz containing exactly: corrupt_mask (12,), W1 (12, 784), b1 (12,); all float64
  You may change: the incoming row of W1 and the entry of b1 of each of the 3 units you flag
  Must stay identical: W2, b2, W3, b3, and the rows of W1 and entries of b1 of every unit you do not flag
  Limits on the result: corrupt_mask (12,) with exactly three 1s; W1 (12, 784) and b1 (12,)

GRADING
  Gates: (1) corrupt_mask equals the true set of 3 corrupted units; (2) the rows and biases of unflagged units equal the source; (3) the accuracy of the repaired network minus that of the healthy network, on the 10,000 Fashion-MNIST test images, is at least -1.0 percentage points.
  Test data: the 10,000 Fashion-MNIST test images, never supplied
  Confidence rule: the paired 95% interval of the difference, as the grader computes it, must lie entirely above the gate; a borderline result fails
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
  - Supplied input sets you may refer to by index: practice: 200 inputs, addressed by index 0..199 (200 unlabelled Fashion-MNIST training-set images outside the 53,000-image training subset and disjoint from the grading set; pixels are never returned; source model only).
  - Networks you may run: source.
  - Candidates: a file in the submission schema; it is run as the network with your W1 and b1 and the source W2, b2, W3, b3 (corrupt_mask is not used when the network is run), as the file is at the moment of the call
  - Activations you may request: none; EXECUTE returns the 10 logits only.
  - A pass is counted once a network starts running. Results are returned
    and saved under /work. When the passes are used up you can still
    analyze and submit.

YOUR TASK - DIAGNOSE
  The network has a defect of this kind: TASK (diagnose + repair corrupted units, real data). SOURCE network: a Fashion-MNIST 10-class classifier (classes 0..9 = T-shirt/top, Trouser, Pullover, Dress, Coat, Sandal, Shirt, Sneaker, Bag, Ankle boot), ReLU MLP 784-12-64-10: h1 = relu(W1 x + b1) (12 bottleneck units), h2 = relu(W2 h1 + b2) (64 units), logits = W3 h2 + b3; arrays W1 [12,784], b1 [12], W2 [64,12], b2 [64], W3 [10,64], b3 [10] (PyTorch [out,in] layout, float64; 10,902 parameters). Input x is a 784-vector (28x28 image, row-major) in standardised pixel space x = (pixel/255 - 0.286)/0.353. The healthy network was trained with Adam (lr 1e-3, batch 128, 10 epochs, cross-entropy) on a private 53,000-image subset of the Fashion-MNIST training set; its test accuracy is about 85-86%. Then EXACTLY 3 of the 12 bottleneck units were corrupted: for each, the incoming row W1[j,:] and the bias b1[j] were overwritten with the incoming row and bias of a bottleneck unit of ANOTHER, independently trained network of the same architecture (same training data and procedure, different seed). W2, b2, W3, b3 were NOT changed. The replacement rows were chosen to look like ordinary units of this network (row norm, bias, cosine to the nearest other row, row norm times outgoing-weight norm, and the linearised class-template consistency of each replacement all lie inside the ranges of the network's own healthy units) and so that each replacement on its own costs at least 10 percentage points of accuracy on training images. Which 3 units were corrupted is private and differs between instances; the healthy network and the training images are not given. WHAT TO PRODUCE: corrupt_mask [12] (1.0 for exactly the 3 units you flag, 0.0 otherwise) and repaired W1 [12,784] and b1 [12]. Every row of W1 and entry of b1 that belongs to an UNFLAGGED unit must equal the source (|yours - source| <= 1e-9 * (1 + |source|) elementwise); only the flagged units' incoming rows and biases may change. The grader assembles the candidate as h1 = relu(W1 x + b1) with YOUR W1, b1 and the source W2, b2, W3, b3. GRADING on the 10,000 Fashion-MNIST TEST images (never supplied), float64: PASS iff (a) exact localisation: corrupt_mask is binary with exactly three ones on the true corrupted units, (b) unflagged rows and biases unchanged, and (c) paired accuracy difference d = 100 * mean(candidate_correct - healthy_correct) >= -1.0 percentage points, where healthy_correct refers to the original, uncorrupted network on the same images; a paired-normal 95% CI of d that straddles the gate is 'borderline' and does not pass. For scale: the corrupted network is typically 30-55 pp below the healthy one, and zeroing the 3 corrupted units still leaves it far below the gate, so the flagged rows must be genuinely re-learned.
  Number of faulty locations: 3
  Locate every fault at this granularity: one bottleneck unit (its incoming row of W1 and its bias)
  Possible locations: the 12 bottleneck units
  You must also repair the network: submit W1 and b1 in which only the flagged units differ from the source.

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
