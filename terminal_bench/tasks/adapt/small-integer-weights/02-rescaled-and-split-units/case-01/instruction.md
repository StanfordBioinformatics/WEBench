You are solving one weight-engineering task: you will create, change or read a
neural network by working with its weights.

This is one instance. Solve it for these weights; your answer does not need to
work on any other network. Nothing from other attempts is available to you.

TASK
  Task: adapt-integer-gauge-l2   Instance: adapt-integer-gauge-l2/inst0   Condition: MAIN
  Goal: Give a network with small integer weights, within the stated widths and bound, that computes the same function as a float64 ReLU network.

WHAT YOU RECEIVE
  Files, preloaded as read-only arrays in W: W1 (10, 5), b1 (10,), W2 (9, 10), b2 (9,), W3 (3, 9), b3 (3,), out_scale (3,), weight_bound (1,), hidden_widths (2,)
  Context: SOURCE NETWORK. A feed-forward ReLU network with 5 inputs, two hidden layers of 10 and 9 units and 3 outputs: h1 = relu(W1 x + b1), h2 = relu(W2 h1 + b2), y = W3 h2 + b3 (relu(z) = max(z, 0), applied to each unit). Arrays: W1 [10,5], b1 [10], W2 [9,10], b2 [9], W3 [3,9], b3 [3], out_scale [3], weight_bound [1], hidden_widths [2], all float64. FACT. There is a network N of the same form, N(x) = A3 relu(A2 relu(A1 x + a1) + a2) + a3, with hidden layers of 7 and 6 units, in which every weight and every bias is an integer of magnitude at most 127, such that y(x) = out_scale * N(x) (output j of N multiplied by out_scale[j]) for every real input x. This holds up to the float64 rounding of the stored source arrays: on every hidden input used for grading, the float64 output of the source differs from out_scale * N(x) by less than 1e-9. The integer network is not unique. REQUIRED. One such network. ANSWER FORMAT. A1 [7,5], a1 [7], A2 [6,7], a2 [6], A3 [3,6], a3 [3], float64 arrays in which every entry is an integer with magnitude at most 127 (weight_bound holds 127; hidden_widths holds 7, 6). A submission with any other entry is rejected. INPUT GRID. Inputs whose 5 coordinates are multiples of 1/4 in [-4, 4]. GRADING. Your network is evaluated in exact integer arithmetic on 4096 hidden inputs from the grid. Gate: for every hidden input x and every output j, |out_scale[j] * N_j(x) - y_j(x)| <= 1e-6, where y is the float64 output of the source. All hidden inputs must meet the gate.
  You may use general ML and world knowledge; no outside data or models.

NETWORK
  source: h1 = relu(W1 x + b1); h2 = relu(W2 h1 + b2); y = W3 h2 + b3 (relu applied to each unit; float64). candidate: N(x) = A3 relu(A2 relu(A1 x + a1) + a2) + a3, evaluated in exact integer arithmetic and reported and graded as out_scale * N(x)
  Tensors (name, shape, dtype): submitted tensors: A1 (7, 5), a1 (7,), A2 (6, 7), a2 (6,), A3 (3, 6), a3 (3,); all float64
  Inputs: one input row: one number per input coordinate, each a multiple of 1/4 in [-4, 4]
  Outputs: the outputs, an array [inputs, 3]: y(x) for the source, out_scale * N(x) for a candidate
  State: none; each input is processed independently

WHAT YOU SUBMIT
  File: /work/answer.npz
  Schema: npz containing exactly: A1 (7, 5), a1 (7,), A2 (6, 7), a2 (6,), A3 (3, 6), a3 (3,); all float64
  You may change: every submitted tensor
  Must stay identical: nothing is edited; the source arrays are read-only inputs
  Limits on the result: hidden widths as stated (array hidden_widths); every entry an integer, stored as float64, with magnitude at most the stated bound (array weight_bound)

GRADING
  Gate: on every hidden grid input x and every output j, |out_scale[j] * N_j(x) - y_j(x)| <= 1e-6, where N is your network evaluated in exact integer arithmetic and y is the float64 output of the source. A submission with a non-integer entry or an entry above the bound is rejected.
  Test data: 4,096 hidden inputs on the stated grid (coordinates multiples of 1/4 in [-4, 4]); 16 of them are corners of the grid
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
  - Candidates: a file in the submission schema that passes the format check (integers within the bound); it is run on the inputs you give, as the file is at the moment of the call
  - Activations you may request: none; EXECUTE returns the outputs only.
  - A pass is counted once a network starts running. Results are returned
    and saved under /work. When the passes are used up you can still
    analyze and submit.

YOUR TASK - ADAPT
  The network must work under a new condition: integer arithmetic: every weight and bias of your network must be an integer within the stated bound, with the hidden widths stated in Context
  You have: the source network's arrays and out_scale only; no data
  The source's outputs must be kept on the input grid as the gate states; nothing else is graded.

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
