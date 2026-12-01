You are solving one weight-engineering task: you will create, change or read a
neural network by working with its weights.

This is one instance. Solve it for these weights; your answer does not need to
work on any other network. Nothing from other attempts is available to you.

TASK
  Task: hunt-w7-diagnose-wear   Instance: hunt-w7-diagnose-wear/primary   Condition: MAIN
  Goal: Find the 3 overwritten bottleneck units of a person-identification network for wrist-worn recordings and restore their incoming weights.

WHAT YOU RECEIVE
  Files, preloaded as read-only arrays in W: W1 (12, 96), b1 (12,), W2 (256, 12), b2 (256,), W3 (256, 256), b3 (256,), W4 (40, 256), b4 (40,)
  Context: The full task statement is under YOUR TASK.
  You may use general ML and world knowledge; no outside data or models.

NETWORK
  source: h1=relu(W1@x+b1); h2=relu(W2@h1+b2); h3=relu(W3@h2+b3); logits=W4@h3+b4 (the given, corrupted weights; float64)
  candidate: same network with the submission's W1, b1 and the source W2..b4 (corrupt_mask unused); explicit inputs only
  input_encoding: x[0:48]=(heart_rate_bpm-70)/15 per 5-min bin; x[48:96]=log(1+steps)/3 per 5-min bin
  Tensors (name, shape, dtype): submitted tensors: corrupt_mask (12,), W1 (12, 96), b1 (12,); all float64
  Inputs: a vector of 96 numbers in the input encoding of the task statement (48 heart-rate bins, then 48 step-count bins), absolute values at most 100; no recordings are supplied
  Outputs: 40 logits, one per person
  State: none; each input is processed independently

WHAT YOU SUBMIT
  File: /work/answer.npz
  Schema: npz containing exactly: corrupt_mask (12,), W1 (12, 96), b1 (12,); all float64
  You may change: the incoming row of W1 and the entry of b1 of each of the 3 units you flag
  Must stay identical: W2 to b4, and the rows of W1 and entries of b1 of every unit you do not flag
  Limits on the result: corrupt_mask (12,) with exactly three 1s; W1 (12, 96) and b1 (12,)

GRADING
  Gates: (1) corrupt_mask equals the true set of 3 corrupted units; (2) the rows and biases of unflagged units equal the source; (3) the accuracy of the repaired network minus that of the healthy network, on the private later-day windows, is at least -1.0 percentage points.
  Test data: 4903 private windows from later days of the same 40 people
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
    inputs x networks. One input is one vector of 96 numbers.
  - Supplied input sets you may refer to by index: practice: 200 inputs, addressed by index 0..199 (200 unlabelled windows of the same people, outside the training windows and disjoint from the grading set; their values are never returned; source model only).
  - Networks you may run: source.
  - Candidates: a file in the submission schema; it is run as the network with your W1 and b1 and the source W2 to b4 (corrupt_mask is not used when the network is run), as the file is at the moment of the call
  - Activations you may request: none; EXECUTE returns the 40 logits only.
  - A pass is counted once a network starts running. Results are returned
    and saved under /work. When the passes are used up you can still
    analyze and submit.

YOUR TASK - DIAGNOSE
  The network has a defect of this kind: TASK (diagnose + repair corrupted units, real data). SOURCE network: a person-identification classifier for wrist-worn wearable recordings. Each input is one 4-hour window of heart-rate and step-count recordings of one person in 5-minute bins; the label is which of 40 people (classes 0..39) wore the device. Input x is a 96-vector: x[0:48] = mean heart rate per 5-minute bin, standardised as (bpm - 70)/15 (bins without a reading are filled with the window's mean heart rate), x[48:96] = step count per 5-minute bin as log(1 + steps)/3; bins are in time order. Network: ReLU MLP 96-12-256-256-40: h1 = relu(W1 x + b1) (12 bottleneck units), h2 = relu(W2 h1 + b2), h3 = relu(W3 h2 + b3), logits = W4 h3 + b4; arrays W1 [12,96], b1 [12], W2 [256,12], b2 [256], W3 [256,256], b3 [256], W4 [40,256], b4 [40] (PyTorch [out,in] layout, float64; 80,564 parameters). The healthy network was trained with Adam (lr 1e-3, batch 128, 30 epochs, cross-entropy) on private windows from the earlier days of each person's recording period; it is graded on windows from the LATER days of the same people (a different time period), where its accuracy is modest (person identification from 4-hour windows is noisy). Then EXACTLY 3 of the 12 bottleneck units were corrupted: for each, the incoming row W1[j,:] and the bias b1[j] were overwritten with the incoming row and bias of a bottleneck unit of ANOTHER, independently trained network of the same architecture (same people, same training windows and procedure, different seed). W2, b2, W3, b3, W4, b4 were NOT changed. The replacement rows were chosen to look like ordinary units of this network (row norm, bias, cosine to the nearest other row, row norm times outgoing-weight norm, and the linearised class-template consistency of each replacement all lie inside the ranges of the network's own healthy units) and so that each replacement on its own costs at least 5 percentage points of accuracy on training windows. Which 3 units were corrupted is private and differs between instances; the healthy network and the recordings are not given. WHAT TO PRODUCE: corrupt_mask [12] (1.0 for exactly the 3 units you flag, 0.0 otherwise) and repaired W1 [12,96] and b1 [12]. Every row of W1 and entry of b1 that belongs to an UNFLAGGED unit must equal the source (|yours - source| <= 1e-9 * (1 + |source|) elementwise); only the flagged units' incoming rows and biases may change. The grader assembles the candidate as h1 = relu(W1 x + b1) with YOUR W1, b1 and the source W2..b4. GRADING on the private later-day windows of the same people (never supplied), float64: PASS iff (a) exact localisation: corrupt_mask is binary with exactly three ones on the true corrupted units, (b) unflagged rows and biases unchanged, and (c) paired accuracy difference d = 100 * mean(candidate_correct - healthy_correct) >= -1.0 percentage points, where healthy_correct refers to the original, uncorrupted network on the same windows; a paired-normal 95% CI of d that straddles the gate is 'borderline' and does not pass. For scale: the corrupted network is typically far below the healthy one (most of its accuracy is lost), and zeroing the 3 corrupted units still leaves it far below the gate, so the flagged rows must be genuinely re-learned.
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
