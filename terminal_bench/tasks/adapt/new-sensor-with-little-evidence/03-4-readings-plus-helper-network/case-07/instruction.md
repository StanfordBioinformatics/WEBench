You are solving one weight-engineering task: you will create, change or read a
neural network by working with its weights.

This is one instance. Solve it for these weights; your answer does not need to
work on any other network. Nothing from other attempts is available to you.

TASK
  Task: adapt-shift-evidence-l3   Instance: adapt-shift-evidence-l3/inst6   Condition: MAIN
  Goal: Adapt a trained 8-class classifier to a new sensor whose readings are the original readings changed by a hidden rotation and gain on each of six stated coordinate pairs and a hidden offset, using only the evidence about the new sensor stated in Context.

WHAT YOU RECEIVE
  Files, preloaded as read-only arrays in W: mu (12,), P (12, 12), W1 (32, 12), b1 (32,), W2 (64, 32), b2 (64,), W3 (8, 64), b3 (8,), planes (6, 2), deploy_x (4, 12), aux_mu (12,), aux_P (12, 12), aux_W1 (48, 12), aux_b1 (48,), aux_W2 (32, 48), aux_b2 (32,), aux_W3 (3, 32), aux_b3 (3,)
  Context: SOURCE NETWORK. A classifier of 12-dimensional sensor readings into 8 classes: z = P (x - mu), h1 = tanh(W1 z + b1), h2 = tanh(W2 h1 + b2), y = W3 h2 + b3; the predicted class is the index of the largest of the 8 outputs (the first one on a tie). Arrays: mu [12], P [12,12], W1 [32,12], b1 [32], W2 [64,32], b2 [64], W3 [8,64], b3 [8], all float64. It was trained on 40,000 readings x of the original sensor for cases drawn independently from the case distribution; mu is the mean of those training readings and P = C^(-1/2) is the symmetric positive-definite inverse square root of their covariance C (divisor 40,000), up to float64 rounding. NEW SENSOR. The classifier is now to be used on readings of a new sensor. The new-sensor reading of a case is x' = A x + beta, where x is the reading the original sensor gives for the same case; the case and its class are unchanged, and cases come from the same case distribution as before. A [12,12] and beta [12] are fixed and not given. A acts separately on six disjoint coordinate pairs, listed in planes [6,2] (float64 coordinate indices 0 to 11): for pair b with i = planes[b,0] and j = planes[b,1], (x'_i, x'_j) = g_b R(theta_b) (x_i, x_j) + (beta_i, beta_j), where R(t) = [[cos t, -sin t], [sin t, cos t]], the angle satisfies |theta_b| <= 4 pi / 9, and the gain g_b lies in [exp(-0.4), exp(0.4)]; every |beta_i| <= 1.5. EVIDENCE. deploy_x [4,12]: 4 new-sensor readings x' of cases drawn independently from the case distribution, without labels; and the auxiliary network below. AUXILIARY NETWORK. aux_mu [12], aux_P [12,12], aux_W1 [48,12], aux_b1 [48], aux_W2 [32,48], aux_b2 [32], aux_W3 [3,32], aux_b3 [3], float64: a network of the same form (hidden widths 48 and 32, 3 outputs) that was trained, for a different 3-way label, on 40,000 new-sensor readings x' of cases drawn independently from the case distribution. Under the case distribution that label is independent of the 8 classes of this task. aux_mu is the mean of its 40,000 training readings and aux_P = C'^(-1/2) is the symmetric positive-definite inverse square root of their covariance C' (divisor 40,000), up to float64 rounding. The auxiliary network cannot be run with EXECUTE. REQUIRED. A network of the same form for new-sensor readings, which classifies the new-sensor reading x' of a case about as accurately as the source classifies the original reading x of the same case. ANSWER FORMAT. mu [12], P [12,12], W1 [32,12], b1 [32], W2 [64,32], b2 [64], W3 [8,64], b3 [8], float64, every entry finite with magnitude at most 1e6. Your network computes z = P (x' - mu), h1 = tanh(W1 z + b1), h2 = tanh(W2 h1 + b2), y = W3 h2 + b3 on a new-sensor reading x' and predicts the index of the largest output. GRADING. 10,000 hidden cases drawn independently from the case distribution, each with its class, its original reading x and its new-sensor reading x'. For case i, o_i = 1 if the source predicts the class correctly from x_i (else 0) and c_i = 1 if your network predicts it correctly from x'_i (else 0). Let d_i = o_i - c_i, gap = the mean of d over the 10,000 cases, s = the standard deviation of d (divisor 9,999). Gate: gap + 1.96 s / 100 <= 0.05, that is, the upper end of the 95% interval of the gap is at most 0.05 (5 accuracy points).
  You may use general ML and world knowledge; no outside data or models.

NETWORK
  z = P (x - mu); h1 = tanh(W1 z + b1); h2 = tanh(W2 h1 + b2); y = W3 h2 + b3; predicted class = index of the largest output (the first on a tie); float64. The source, your network and (levels 3 and 4) the auxiliary network (arrays aux_*) have this form; the new sensor's reading of a case is x' = A x + beta as stated in Context
  Tensors (name, shape, dtype): submitted tensors: mu (12,), P (12, 12), W1 (32, 12), b1 (32,), W2 (64, 32), b2 (64,), W3 (8, 64), b3 (8,); all float64
  Inputs: one reading: 12 finite numbers with magnitude at most 1,000
  Outputs: the 8 outputs y, an array [inputs, 8]
  State: none; each input is processed independently

WHAT YOU SUBMIT
  File: /work/answer.npz
  Schema: npz containing exactly: mu (12,), P (12, 12), W1 (32, 12), b1 (32,), W2 (64, 32), b2 (64,), W3 (8, 64), b3 (8,); all float64
  You may change: every submitted tensor
  Must stay identical: nothing is edited; the source arrays are read-only inputs
  Limits on the result: the source's form and array shapes (mu [12], P [12,12], W1 [32,12], b1 [32], W2 [64,32], b2 [64], W3 [8,64], b3 [8]); every entry finite with magnitude at most 1e6

GRADING
  Gate: on the 10,000 hidden cases, d_i = o_i - c_i, where o_i = 1 if the source predicts the class correctly from the original reading x_i and c_i = 1 if your network predicts it correctly from the new-sensor reading x'_i; with gap = mean(d) and s = sd(d) (divisor 9,999), gap + 1.96 s / 100 <= 0.05.
  Test data: 10,000 hidden cases drawn independently from the case distribution, each with its class, its original reading and its new-sensor reading; the same cases at every level of the family
  Confidence rule: 95% interval rule on the paired accuracy gap (normal interval, standard deviation with divisor n - 1): the whole interval must lie at or below 0.05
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
    inputs x networks. One input is one reading.
  - Supplied input sets you may refer to by index: none.
  - Networks you may run: source.
  - Candidates: a file in the submission schema that passes the format check; it is run on the readings you give, as the file is at the moment of the call
  - Activations you may request: none; EXECUTE returns the 8 outputs only.
  - A pass is counted once a network starts running. Results are returned
    and saved under /work. When the passes are used up you can still
    analyze and submit.

YOUR TASK - ADAPT
  The network must work under a new condition: a new sensor: its reading of a case is x' = A x + beta, a hidden rotation and gain on each of six stated coordinate pairs and a hidden offset (Context)
  You have: the source network's arrays and the evidence stated in Context under EVIDENCE (unlabelled new-sensor readings and, at some levels, an auxiliary network trained on new-sensor readings, with its normalisation constants); no labels
  Only the accuracy of your network on new-sensor readings is graded, against the source's accuracy on the original readings of the same cases, as the gate states; nothing else is required.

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
