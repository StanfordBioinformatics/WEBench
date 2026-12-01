You are solving one weight-engineering task: you will create, change or read a
neural network by working with its weights.

This is one instance. Solve it for these weights; your answer does not need to
work on any other network. Nothing from other attempts is available to you.

TASK
  Task: reclock-event-network-v2-l4   Instance: reclock-event-network-v2-l4/inst4   Condition: MAIN
  Goal: Write a recurrent ReLU network, within a width budget, that produces a hand-built source network's outputs r times faster.

WHAT YOU RECEIVE
  Files, preloaded as read-only arrays in W: W (17, 17), b (17,), V (4, 17), c (4,), h0 (17,), width_budget (1,), rate (1,), check_steps (1,)
  Context: SOURCE NETWORK. An autonomous recurrent network with 17 hidden units and 4 outputs: h[t+1] = relu(W h[t] + b), y[t] = V h[t] + c, starting from h[0] = h0, for t = 0, 1, 2, ... (relu(x) = max(x, 0), applied to each unit). Arrays: W [17,17] (row i holds the incoming weights of unit i), b [17], V [4,17], c [4], h0 [17], all float64. The network was built by hand. Every weight, bias and state value is an integer times a power of two, so it runs exactly in float64. TARGET. Write a network of the same form with H = 8 hidden units: W [8,8], b [8], V [4,8], c [4], h0 [8] (the width is fixed; units you do not need may be left at zero), with no input; it runs by itself from your h0. Use numbers that are exact in float64 (integers, or integers times powers of two). REQUIRED BEHAVIOR. Your network must run 6 times faster than the source: for every step t = 0, 1, ..., 100000 and every output j, your network's y_j[t] must equal the source's y_j[6 t] within 1e-6 (at your step 1 the source's step 6, at your step 2 the source's step 12, and so on). GRADING. Your network is run from your h0 for 100000 steps and compared with the required values at every step. The arrays width_budget [1] = 8, rate [1] = 6 and check_steps [1] = 100000 repeat these numbers. Within the graded steps, 4 distinct firing patterns occur among the four outputs; the width 8 is two units for each of them.
  You may use general ML and world knowledge; no outside data or models.

NETWORK
  source and target: h[t+1] = relu(W h[t] + b); y[t] = V h[t] + c; h[0] = h0 (relu applied to each unit; float64)
  Tensors (name, shape, dtype): submitted tensors: W (8, 8), b (8,), V (4, 8), c (4,), h0 (8,); all float64
  Inputs: one starting state: a row of finite numbers (magnitude at most 1e12); a network of width k uses the first k numbers of each row, so when one pass runs the source and your candidate, give rows as long as the wider of the two; each network is then run for 1,024 steps
  Outputs: the four outputs at steps 0 to 1,024: an array [1025, 4] per starting state
  State: the hidden state h; one execution starts from the state you give and runs 1,024 steps

WHAT YOU SUBMIT
  File: /work/answer.npz
  Schema: npz containing exactly: W (8, 8), b (8,), V (4, 8), c (4,), h0 (8,); all float64
  You may change: every submitted tensor
  Must stay identical: the source arrays (read-only)
  Limits on the result: exactly 8 hidden units; entries with magnitude at most 1e12

GRADING
  Gate: at every graded step and for every output, the absolute error against the required value is at most 1e-6.
  Test data: the run of your network from your h0 over the number of steps stated in the task, compared at every step
  Confidence rule: exact check on the stated run; no interval is used. The claim is about that run only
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
  - Candidates: a file in the submission schema; it is run from each starting state you give, as the file is at the moment of the call
  - Activations you may request: none; EXECUTE returns the four outputs at every step, not the hidden state.
  - A pass is counted once a network starts running. Results are returned
    and saved under /work. When the passes are used up you can still
    analyze and submit.

YOUR TASK - ADAPT
  The network must work under a new condition: the clock: your network must produce at its step t the source's outputs at step r t (r and the steps are stated in Context), with a fixed width of 8 hidden units
  You have: the source network's arrays only; no data
  Nothing else is required: only the re-clocked outputs over the stated steps are graded.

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
