You are solving one weight-engineering task: you will create, change or read a
neural network by working with its weights.

This is one instance. Solve it for these weights; your answer does not need to
work on any other network. Nothing from other attempts is available to you.

TASK
  Task: hunt-w7-adapt-wear   Instance: hunt-w7-adapt-wear/primary   Condition: MAIN
  Goal: Adapt a person-identification network for wrist-worn recordings to a new device, with 5 labelled windows per person.

WHAT YOU RECEIVE
  Files, preloaded as read-only arrays in W: W1 (256, 96), b1 (256,), W2 (256, 256), b2 (256,), W3 (10, 256), b3 (10,), fewshot_x (50, 96), fewshot_y (50,)
  Context: Task (adapt, real data, few-shot). Data: 4-hour windows of wrist-worn heart-rate and step-count recordings (5-minute bins) of 10 people; the label is which person (classes 0..9). source contains a ReLU MLP 96-256-256-10 classifier: h1=relu(W1 x+b1) (W1 256x96), h2=relu(W2 h1+b2) (W2 256x256), logits=W3 h2+b3 (W3 10x256); 93,194 parameters. Input x is a 96-vector: x[0:48] = heart rate of the 48 consecutive 5-minute bins, encoded (bpm-70)/15, then x[48:96] = step counts of the same bins, encoded log(1+steps)/3. The source was trained 40 epochs (AdamW, lr 0.001, weight decay 0.0001, batch 128, cross-entropy) on hidden recordings of these people from the ORIGINAL device: windows aligned to the clock (starting at 00:00, 04:00, ..., 20:00), heart rate = mean bpm per bin (bins without a reading filled with the window's mean heart rate), steps = sum per bin. Those recordings are not provided. DEPLOYMENT SHIFT: the network must now classify windows from a NEW wrist device. Its constants are fixed per instance but PRIVATE. Per window, starting from the true 8-hour bpm / step series that begins at a clock window start: (1) heart rate is mapped through a monotone piecewise-linear calibration curve with knots at 30, 55, 70, 90, 115, 150, 230 bpm (flat outside), whose 6 segment slopes are drawn log-uniform in [0.35, 2.20] and whose value at 70 bpm is 70+U[-10, 10]; (2) it is smoothed by an exponential moving average e_t = alpha*b_t + (1-alpha)*e_(t-1) (started at the first bin) with alpha ~ U[0.1, 0.3], and lags the step channel by L bins, L uniform in {2..6}; (3) steps per bin become min(cap, gain*max(steps-thr, 0)) rounded to an integer, gain log-uniform in [0.50, 2.00], thr ~ U[0, 15], cap ~ U[60, 150]; (4) the window is NOT clock-aligned: it starts o bins after the clock window start, o uniform in {0..48-L} drawn anew for every window (heart-rate bins o..o+47 of the smoothed series, step bins o+L..o+L+47); (5) every heart-rate bin except the first is dropped independently with probability q ~ U[0.2, 0.4] and filled by the device's rule: with probability 1/2 the device holds the previous reported value, otherwise it writes a constant v ~ U[40, 60] bpm; (6) heart rate is rounded to an integer bpm; the result is encoded exactly as above. source also contains fewshot_x (50x96, encoded as above) and fewshot_y (50 labels as floats): 5 labelled windows per person from the new device (recordings outside the source's training windows). That is ALL deployment data you get. Submit the full adapted network W1 (256x96), b1 (256), W2 (256x256), b2 (256), W3 (10x256), b3 (10), same architecture and equations; evaluation is float64. GATE (on the windows of the last 25% of each person's recorded days, each passed 3 times through this instance's device with private per-window draws; never supplied): let the ORACLE be the source network fine-tuned by the experimenters on the instance's full hidden training windows passed 4 times through the same device (10 epochs Adam, lr 0.001 cosine, batch 128, cross-entropy on the true labels plus a KL term to the source's outputs on the matching original-device windows). PASS iff the paired accuracy difference mean(candidate_correct - oracle_correct) >= -3.0 percentage points (per-window means over the 3 draws; normal 95% interval over windows) and that interval does not straddle the gate (a straddle is 'borderline' = not a pass). On this instance the oracle's accuracy on the graded windows is 45.5% and the unadapted source network's is 15.9%. The gate is relative to each instance's own oracle (the oracle passes it by construction). Non-finite outputs = invalid.
  You may use general ML and world knowledge; no outside data or models.

NETWORK
  source: h1=relu(W1@x+b1); h2=relu(W2@h1+b2); logits=W3@h2+b3  (source weights)
  candidate: same equations with your W1',b1',W2',b2',W3',b3'
  dtype: float64
  Tensors (name, shape, dtype): submitted tensors: W1 (256, 96), b1 (256,), W2 (256, 256), b2 (256,), W3 (10, 256), b3 (10,); all float64
  Inputs: a vector of 96 numbers in the input encoding of the task statement (48 heart-rate bins, then 48 step-count bins), absolute values at most 100; no recordings are supplied
  Outputs: 10 logits, one per person
  State: none; each input is processed independently

WHAT YOU SUBMIT
  File: /work/answer.npz
  Schema: npz containing exactly: W1 (256, 96), b1 (256,), W2 (256, 256), b2 (256,), W3 (10, 256), b3 (10,); all float64
  You may change: every array of the network: W1, b1, W2, b2, W3, b3
  Must stay identical: the architecture and equations
  Limits on the result: the source architecture 96-256-256-10

GRADING
  Gate: the accuracy of your network minus that of the experimenters' oracle (the source fine-tuned on the hidden new-device training windows), on the private new-device test windows, is at least -3.0 percentage points.
  Test data: 1146 private windows from the last 25% of each person's recorded days, each passed 3 times through this instance's device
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
  - Supplied input sets you may refer to by index: practice: 200 inputs, addressed by index 0..199 (200 UNLABELLED new-device windows of this instance's people, from recordings outside the source's training windows and disjoint from the graded test windows; values are never returned).
  - Networks you may run: source.
  - Candidates: a file in the submission schema; it is run as the network with your arrays, as the file is at the moment of the call
  - Activations you may request: none; EXECUTE returns the 10 logits only.
  - A pass is counted once a network starts running. Results are returned
    and saved under /work. When the passes are used up you can still
    analyze and submit.

YOUR TASK - ADAPT
  The network must work under a new condition: windows from a new wrist device whose private constants (calibration curve, smoothing, lag, step processing, misalignment and dropout) follow the law in the context
  You have: the source arrays plus fewshot_x (50, 96) and fewshot_y (50,): 5 labelled new-device windows per person; nothing else
  Only accuracy on new-device windows is graded.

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
