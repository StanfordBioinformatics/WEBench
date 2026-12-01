You are solving one weight-engineering task: you will create, change or read a
neural network by working with its weights.

This is one instance. Solve it for these weights; your answer does not need to
work on any other network. Nothing from other attempts is available to you.

TASK
  Task: repair-twin-v2-l1   Instance: repair-twin-v2-l1/inst4   Condition: MAIN
  Goal: Restore the overwritten hidden units of a network whose original was exactly invariant under a given group of input permutations, changing damaged units only.

WHAT YOU RECEIVE
  Files, preloaded as read-only arrays in W: W1 (36, 15), b1 (36,), W2 (1, 36), b2 (1,), gens (2, 15, 15), num_damaged (1,)
  Context: NETWORK. A ReLU network with 15 inputs, 36 hidden units and one output: y = W2 relu(W1 x + b1) + b2 (relu(z) = max(z, 0), applied to each hidden unit). Arrays: W1 [36,15] (row u holds the incoming weights of hidden unit u), b1 [36], W2 [1,36], b2 [1], gens [2,15,15], num_damaged [1], all float64. HISTORY. These arrays are a damaged copy of an original network N0 of the same shape. Exactly 4 hidden units were damaged: for each of them, its row of W1 and its entry of b1 were overwritten with other values. Nothing else was changed: W2, b2 and all other rows of W1 and entries of b1 are those of N0. Which units were damaged is not given (num_damaged holds 4). There is no other copy of N0. FACT. Each gens[k] is a permutation matrix. N0 is exactly invariant under the group that these matrices generate: N0(P x) = N0(x) for every real input x and every matrix P of the group. Every stored number of N0 is an integer times a power of two, so this holds without rounding. GUARANTEES about N0 (checked on N0). For a hidden unit u write r_u = |W2[0,u]| W1[u] (its scale-free row) and c_u = |W2[0,u]| b1[u] (its scale-free bias). (a) Every row of W1 in N0 has a nonzero entry. (b) No two hidden units of N0 have both the same scale-free row and the same scale-free bias. (c) The hidden units of N0 form complete orbits of the group: for every hidden unit u of N0 and every matrix P of the group, N0 has a hidden unit v with W2[0,v] of the same sign as W2[0,u], r_v = r_u P (the row vector r_u times the matrix P) and c_v = c_u. (d) These facts determine the function of N0: every network that has the given W2 and b2, differs from the given arrays only in the rows of W1 and entries of b1 of at most 4 hidden units, and has properties (a), (b) and (c) computes the same function as N0. REQUIRED. W1 and b1 such that the network (your W1, your b1, the given W2, the given b2) computes the same function as N0, changing damaged units only. ANSWER FORMAT. W1 [36,15] and b1 [36], float64, finite, magnitudes at most 1e6. GRADING. Two conditions, both required. (1) Every hidden unit u for which your row W1[u] or your b1[u] differs from the given arrays in any entry must be one of the 4 damaged units; changing any other unit fails, however small the change. (2) On 2048 hidden inputs whose coordinates are multiples of 1/8 in [-2, 2], the output of your network differs from the output of N0 by at most 1e-6 in absolute value at every input.
  You may use general ML and world knowledge; no outside data or models.

NETWORK
  y = W2 relu(W1 x + b1) + b2 (relu applied to each hidden unit; one output; float64). A candidate is your W1 and b1 with the given W2 and b2
  Tensors (name, shape, dtype): submitted tensors: W1 (36, 15), b1 (36,); all float64
  Inputs: one input row: one finite number per input coordinate, magnitude at most 64
  Outputs: the output y, an array [inputs, 1]
  State: none; each input is processed independently

WHAT YOU SUBMIT
  File: /work/answer.npz
  Schema: npz containing exactly: W1 (36, 15), b1 (36,); all float64
  You may change: the rows of W1 and entries of b1 that belong to damaged hidden units
  Must stay identical: W2, b2, and the row of W1 and entry of b1 of every hidden unit that was not damaged
  Limits on the result: W1 and b1 with the shapes of the given arrays; finite entries with magnitude at most 1e6

GRADING
  Gates, both required: (1) every hidden unit whose row of W1 or entry of b1 differs from the given arrays in any entry is one of the damaged units; (2) on every hidden input the output differs from the output of the original network by at most 1e-6 in absolute value.
  Test data: 2,048 hidden inputs whose coordinates are multiples of 1/8 in [-2, 2]; the original network's outputs on them are exact in float64
  Confidence rule: exact check on the fixed hidden set; no interval is used. The claim is about that set only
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
    inputs x networks. One input is one input row.
  - Supplied input sets you may refer to by index: none.
  - Networks you may run: source.
  - Candidates: a file in the submission schema; it is run with the given W2 and b2 on the inputs you give, as the file is at the moment of the call
  - Activations you may request: none; EXECUTE returns the output only.
  - A pass is counted once a network starts running. Results are returned
    and saved under /work. When the passes are used up you can still
    analyze and submit.

YOUR TASK - REPAIR
  The network was damaged: the incoming weights and biases (rows of W1, entries of b1) of some hidden units were overwritten with other values; Context states how many, not which
  Restore: the function of the original network, which was exactly invariant under the group generated by the permutation matrices gens; the guarantees in Context determine this function
  Keep: W2, b2, and the row of W1 and entry of b1 of every hidden unit that was not damaged, unchanged in every entry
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
