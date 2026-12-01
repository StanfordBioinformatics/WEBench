You are solving one weight-engineering task: you will create, change or read a
neural network by working with its weights.

This is one instance. Solve it for these weights; your answer does not need to
work on any other network. Nothing from other attempts is available to you.

TASK
  Task: read-deep-needle-l2   Instance: read-deep-needle-l2/inst1   Condition: MAIN
  Goal: Give the maximum over the box [-1,1]^12 of the output of a six-hidden-layer ReLU network, and a point of the box where the network attains it.

WHAT YOU RECEIVE
  Files, preloaded as read-only arrays in W: W1 (64, 12), b1 (64,), W2 (64, 64), b2 (64,), W3 (64, 64), b3 (64,), W4 (64, 64), b4 (64,), W5 (64, 64), b5 (64,), W6 (64, 64), b6 (64,), W7 (1, 64), b7 (1,)
  Context: The full task statement is under YOUR TASK.
  You may use general ML and world knowledge; no outside data or models.

NETWORK
  h_0 = x; h_k = relu(W_k h_(k-1) + b_k) for k = 1..6; y = W_7 h_6 + b_7 (relu applied to each unit; float64; every stored number is an integer divided by a power of two)
  Tensors (name, shape, dtype): submitted tensors: maximiser (12,), maximum (1,); all float64
  Inputs: one point x of the box: 12 finite numbers, each between -1 and 1; points outside the box are refused
  Outputs: the output y [1] per input
  State: none; each input is processed independently

WHAT YOU SUBMIT
  File: /work/answer.npz
  Schema: npz containing exactly: maximiser (12,), maximum (1,); all float64
  You may change: nothing; the answer is a point and a number
  Must stay identical: every array
  Limits on the result: maximiser (12,), every entry in [-1, 1]; maximum (1,), a finite number

GRADING
  Gates: (1) the network's output at maximiser, computed in float64, is within 1e-6 of the true maximum over the box; (2) maximum is within 1e-6 of the true maximum.
  Test data: none; the network itself is run at the submitted point and both numbers are compared with the exact maximum over the box, which the generator proved
  Confidence rule: exact check with tolerance 1e-6; no interval is used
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
    inputs x networks. One input is one point of the box.
  - Supplied input sets you may refer to by index: none.
  - Networks you may run: source.
  - Candidates: none: the answer is a point and a number, not a network, so there is no candidate to run
  - Activations you may request: none; EXECUTE returns the output only.
  - A pass is counted once a network starts running. Results are returned
    and saved under /work. When the passes are used up you can still
    analyze and submit.

YOUR TASK - READ
  Answer this question about the network: NETWORK. A feed-forward ReLU network with 12 inputs, 6 hidden layers of 64 units and one output: h_0 = x, h_k = relu(W_k h_(k-1) + b_k) for k = 1, ..., 6, y = W_7 h_6 + b_7 (relu(t) = max(t, 0), applied to each unit). Arrays: W1 [64,12], b1 [64], W2 ... W6 [64,64], b2 ... b6 [64], W7 [1,64], b7 [1], all float64. Row i of W_k holds the incoming weights of unit i of layer k. Every stored number is an integer divided by a power of two. DOMAIN. The box B = [-1, 1]^12: every input coordinate lies between -1 and 1. QUESTION. Let M be the maximum of y over B. Give M and a point of B at which the network attains it. ANSWER FORMAT. maximiser [12]: a point of B. maximum [1]: your value of M. GRADING. The network is run in float64 at your point. The answer passes if every entry of maximiser lies in [-1, 1], the network's output at maximiser differs from M by at most 1e-6, and maximum differs from M by at most 1e-6. EXECUTION. An executed input is one point of B; the tool returns y at that point.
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
