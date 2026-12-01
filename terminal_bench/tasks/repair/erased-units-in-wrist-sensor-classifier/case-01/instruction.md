You are solving one weight-engineering task: you will create, change or read a
neural network by working with its weights.

This is one instance. Solve it for these weights; your answer does not need to
work on any other network. Nothing from other attempts is available to you.

TASK
  Task: hunt-w7-repair-wear3   Instance: hunt-w7-repair-wear3/primary   Condition: MAIN
  Goal: Restore the zeroed incoming weights of 4 bottleneck units of a person-identification network for wrist-worn recordings.

WHAT YOU RECEIVE
  Files, preloaded as read-only arrays in W: W1 (320, 96), b1 (320,), W2 (16, 320), b2 (16,), W3 (320, 16), b3 (320,), W4 (40, 320), b4 (40,), lost_units (4,)
  Context: The full task statement is under YOUR TASK.
  You may use general ML and world knowledge; no outside data or models.

NETWORK
  source: h1=relu(W1@x+b1); h2=relu(W2@h1+b2); h3=relu(W3@h2+b3); logits=W4@h3+b4 (the given, damaged weights; float64)
  candidate: same network with W2[lost_units]=W2_rows, b2[lost_units]=b2_rows; explicit inputs only
  input_encoding: x[0:48]=(heart_rate_bpm-70)/15 per 5-min bin; x[48:96]=log(1+steps)/3 per 5-min bin
  Tensors (name, shape, dtype): submitted tensors: W2_rows (4, 320), b2_rows (4,); all float64
  Inputs: a vector of 96 numbers in the input encoding of the task statement (48 heart-rate bins, then 48 step-count bins), absolute values at most 100; no recordings are supplied
  Outputs: 40 logits, one per person
  State: none; each input is processed independently

WHAT YOU SUBMIT
  File: /work/answer.npz
  Schema: npz containing exactly: W2_rows (4, 320), b2_rows (4,); all float64
  You may change: the rows of W2 and the entries of b2 of the 4 units listed in lost_units
  Must stay identical: every other weight
  Limits on the result: W2_rows (4, 320) and b2_rows (4,)

GRADING
  Gate: the accuracy of the repaired network minus the accuracy of the healthy network, on the private later-day windows, is at least -2.0 percentage points.
  Test data: 4863 private windows from later days of the same 40 people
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
  - Candidates: a file in the submission schema; it is run as the source network with your rows put back, as the file is at the moment of the call
  - Activations you may request: none; EXECUTE returns the 40 logits only.
  - A pass is counted once a network starts running. Results are returned
    and saved under /work. When the passes are used up you can still
    analyze and submit.

YOUR TASK - REPAIR
  The network was damaged: TASK (repair a memory fault, real data). SOURCE network: a person-identification classifier for wrist-worn wearable recordings. Each input is one 4-hour window of heart-rate and step-count recordings of one person in 5-minute bins; the label is which of 40 people (classes 0..39) wore the device. Input x is a 96-vector: x[0:48] = mean heart rate per 5-minute bin, standardised as (bpm - 70)/15 (bins without a reading are filled with the window's mean heart rate), x[48:96] = step count per 5-minute bin as log(1 + steps)/3; bins are in time order. Network: ReLU MLP 96-320-16-320-40: h1 = relu(W1 x + b1), h2 = relu(W2 h1 + b2) (16 bottleneck units), h3 = relu(W3 h2 + b3), logits = W4 h3 + b4; arrays W1 [320,96], b1 [320], W2 [16,320], b2 [16], W3 [320,16], b3 [320], W4 [40,320], b4 [40] (PyTorch [out,in] layout, float64; 54,456 parameters). The healthy network was trained with Adam (lr 1e-3, batch 128, 30 epochs, cross-entropy, default PyTorch initialisation) on private windows from the earlier days of each person's recording period; it is graded on windows from the LATER days of the same people (a different time period), where its accuracy is modest (person identification from 4-hour windows is noisy). FAULT: a memory fault zeroed the incoming weights W2[j,:] and the bias b2[j] of EXACTLY the 4 bottleneck units listed in the source array lost_units [4] (unit indices 0..15 as floats, ascending; these rows of the given W2 and entries of b2 are 0). All other arrays and all other rows are exactly the healthy values. The set was drawn at random among sets whose loss costs at least 12 percentage points of accuracy (on held-out windows of the training period) and which are not repaired by simply copying or linearly combining other bottleneck units' rows. The healthy network, the healthy values of the lost rows and the recordings are not given. WHAT TO PRODUCE: W2_rows [4,320] and b2_rows [4]: the restored incoming weights and biases of the lost units, row i for unit lost_units[i]. The grader assembles the candidate from the source arrays with W2[lost_units[i],:] = W2_rows[i] and b2[lost_units[i]] = b2_rows[i]; nothing else can change. GRADING on the private later-day windows of the same people (never supplied), float64: PASS iff the paired accuracy difference d = 100 * mean(candidate_correct - healthy_correct) >= -2.0 percentage points, where healthy_correct refers to the original, undamaged network on the same windows; a paired-normal 95% CI of d that straddles the gate is 'borderline' and does not pass. For scale: the damaged network as given is far below the healthy one (a large part of its accuracy is lost), so the lost rows must be genuinely re-learned.
  Restore: the accuracy the network had before the fault, on later windows of the same people
  Keep: every weight other than the zeroed rows
  Suppressing the fault by destroying other behavior does not pass.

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
