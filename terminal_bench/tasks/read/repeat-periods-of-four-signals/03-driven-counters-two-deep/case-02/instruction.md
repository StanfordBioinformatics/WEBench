You are solving one weight-engineering task: you will create, change or read a
neural network by working with its weights.

This is one instance. Solve it for these weights; your answer does not need to
work on any other network. Nothing from other attempts is available to you.

TASK
  Task: read-event-periods-l3   Instance: read-event-periods-l3/inst1   Condition: MAIN
  Goal: Give the exact eventual period of each of the four outputs of a hand-built recurrent network.

WHAT YOU RECEIVE
  Files, preloaded as read-only arrays in W: W (19, 19), b (19,), V (4, 19), c (4,), h0 (19,)
  Context: The full task statement is under YOUR TASK.
  You may use general ML and world knowledge; no outside data or models.

NETWORK
  h[t+1] = relu(W h[t] + b); y[t] = V h[t] + c; h[0] = h0 (relu applied to each unit; float64, exact)
  Tensors (name, shape, dtype): submitted tensors: period_digits (4, 24); all float64
  Inputs: one starting state: 19 finite numbers with magnitude at most 1e9; the network is then run for 1,024 steps
  Outputs: the four outputs at steps 0 to 1,024: an array [1025, 4] per starting state
  State: the hidden state h; one execution starts from the state you give and runs 1,024 steps

WHAT YOU SUBMIT
  File: /work/answer.npz
  Schema: npz containing exactly: period_digits (4, 24); all float64
  You may change: nothing; the answer is a table of digits
  Must stay identical: every array
  Limits on the result: period_digits (4, 24), digits 0 to 9

GRADING
  Gate: all four periods are exactly right.
  Test data: none; the answer is compared with the exact periods of this network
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
    inputs x networks. One input is one starting state, run for 1,024 steps.
  - Supplied input sets you may refer to by index: none.
  - Networks you may run: source.
  - Candidates: none: the answer is a table, not a network, so there is no candidate to run
  - Activations you may request: none; EXECUTE returns the four outputs at every step, not the hidden state.
  - A pass is counted once a network starts running. Results are returned
    and saved under /work. When the passes are used up you can still
    analyze and submit.

YOUR TASK - READ
  Answer this question about the network: NETWORK. An autonomous recurrent network with 19 hidden units and 4 outputs: h[t+1] = relu(W h[t] + b), y[t] = V h[t] + c, starting from h[0] = h0, for t = 0, 1, 2, ... (relu(x) = max(x, 0), applied to each unit). Arrays: W [19,19] (row i holds the incoming weights of unit i), b [19], V [4,19], c [4], h0 [19], all float64. The network was built by hand. Every weight, bias and state value is an integer times a power of two, so the network runs exactly in float64, with no rounding, for any number of steps. Its state stays bounded and each of the four output sequences y_j[0], y_j[1], y_j[2], ... is eventually periodic. QUESTION. For each output j = 0..3, give its eventual period: the smallest integer T >= 1 for which there is a step t0 with y_j[t + T] = y_j[t] for all t >= t0. An output that is eventually constant has period 1. The periods can be far larger than any number of steps that can be run. ANSWER FORMAT. period_digits [4,24]: row j holds the decimal digits of the period of output j, most significant digit first, padded with zeros on the left to 24 digits; every entry is one of 0.0, 1.0, ..., 9.0. For example, the period 1,203 is twenty zeros followed by 1, 2, 0, 3. GRADING. The four periods must all be exactly right.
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
