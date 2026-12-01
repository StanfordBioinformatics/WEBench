You are solving one weight-engineering task: you will create, change or read a
neural network by working with its weights.

This is one instance. Solve it for these weights; your answer does not need to
work on any other network. Nothing from other attempts is available to you.

TASK
  Task: construct-event-network-l2   Instance: construct-event-network-l2/inst0   Condition: MAIN
  Goal: Write a recurrent ReLU network, within a width budget, whose four outputs follow a given program exactly.

WHAT YOU RECEIVE
  Files, preloaded as read-only arrays in W: width_budget (1,), check_steps (1,)
  Context: The full task statement is under YOUR TASK.
  You may use general ML and world knowledge; no outside data or models.

NETWORK
  h[t+1] = relu(W h[t] + b); y[t] = V h[t] + c; h[0] = h0 (relu applied to each unit; float64)
  Tensors (name, shape, dtype): submitted tensors: W (29, 29), b (29,), V (4, 29), c (4,), h0 (29,); all float64
  Inputs: one starting state for your candidate: 29 finite numbers; the candidate is then run for 4,096 steps (to run it as it will be graded, give its own h0)
  Outputs: the four outputs at steps 0 to 4,096: an array [4097, 4] per starting state
  State: the hidden state h; one execution starts from the state you give and runs 4,096 steps

WHAT YOU SUBMIT
  File: /work/answer.npz
  Schema: npz containing exactly: W (29, 29), b (29,), V (4, 29), c (4,), h0 (29,); all float64
  You may change: every submitted tensor
  Must stay identical: nothing; there is no source network
  Limits on the result: exactly 29 hidden units; entries with magnitude at most 1e12

GRADING
  Gate: at every graded step and for every output, the absolute error against the program is at most 1e-6.
  Test data: the run from your h0 over the number of steps stated in the task; the outputs are compared with the program at every step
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
    inputs x networks. One input is one starting state, run for 4,096 steps.
  - Supplied input sets you may refer to by index: none.
  - Networks you may run: none besides your own candidates.
  - Candidates: a file in the submission schema; it is run from each starting state you give, as the file is at the moment of the call
  - Activations you may request: none; EXECUTE returns the four outputs at every step, not the hidden state.
  - A pass is counted once a network starts running. Results are returned
    and saved under /work. When the passes are used up you can still
    analyze and submit.

YOUR TASK - CONSTRUCT
  Write weights for the target network so that it implements:
    TARGET NETWORK. A recurrent network with H = 29 hidden units and 4 outputs: h[t+1] = relu(W h[t] + b), y[t] = V h[t] + c, starting from h[0] = h0, for t = 0, 1, 2, ... (relu(x) = max(x, 0), applied to each unit). You write W [29,29] (row i holds the incoming weights of unit i), b [29], V [4,29], c [4] and h0 [29]. The width 29 is fixed; units you do not need may be left at zero. The network has no input: it runs by itself from h0. REQUIRED BEHAVIOR. The outputs must follow this program exactly. Every signal below takes the value 0 or 1 at each step t = 0, 1, 2, ... PROGRAM: C1: counter, x_C1(t) = (0 + t) mod 12; MAX_C1(t) = 1 if x_C1(t) = its modulus minus 1, else 0; ZERO_C1(t) = 1 if x_C1(t) = 0, else 0; C2: counter, x_C2(t) = (4 + t) mod 8; MAX_C2(t) = 1 if x_C2(t) = its modulus minus 1, else 0; ZERO_C2(t) = 1 if x_C2(t) = 0, else 0; C3: counter, x_C3(t) = (0 + t) mod 13; MAX_C3(t) = 1 if x_C3(t) = its modulus minus 1, else 0; ZERO_C3(t) = 1 if x_C3(t) = 0, else 0; A(t) = ZERO_C1(t-1) * ZERO_C2(t-1) for t >= 1; A(0) = 0; G4(t) = 1 if t >= 1 and A(t-1) = 1 and n_G4(t) is a multiple of 8, else 0, where n_G4(t) = 4 + the number of steps s < t with A(s) = 1; B(t) = G4(t-1) * MAX_C3(t-1) for t >= 1; B(0) = 0; G5(t) = 1 if t >= 1 and B(t-1) = 1 and n_G5(t) is a multiple of 5, else 0, where n_G5(t) = 3 + the number of steps s < t with B(s) = 1; G6(t) = 1 if t >= 1 and G5(t-1) = 1 and n_G6(t) is a multiple of 7, else 0, where n_G6(t) = 3 + the number of steps s < t with G5(s) = 1; D(t) = MAX_C1(t-1) * MAX_C2(t-1) for t >= 1; D(0) = 0; E(t) = G4(t-1) * ZERO_C3(t-1) for t >= 1; E(0) = 0. OUTPUTS: y_0(t) = -2 + 4 * D(t); y_1(t) = 0 + 5 * E(t); y_2(t) = -2 + 1 * G5(t); y_3(t) = -2 + 2 * G6(t). GRADING. Your network is run from your h0 for 174820 steps. At every step t from 0 to 174820 and for every output j, |y_j[t] - the program's y_j(t)| must be at most 1e-6. Use numbers that are exact in float64 (integers, or integers times powers of two), so that no rounding builds up over the run.
  Every constant the network needs must be inside the submitted tensors.
  In your last reply, say what each hidden unit or block computes.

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
