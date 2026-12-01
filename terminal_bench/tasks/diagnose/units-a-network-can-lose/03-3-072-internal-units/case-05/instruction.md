You are solving one weight-engineering task: you will create, change or read a
neural network by working with its weights.

This is one instance. Solve it for these weights; your answer does not need to
work on any other network. Nothing from other attempts is available to you.

TASK
  Task: diagnose-dead-set-l4   Instance: diagnose-dead-set-l4/inst4   Condition: MAIN
  Goal: Say exactly which hidden units of a two-hidden-layer ReLU network are removable on a box: a unit is removable if it belongs to a set of one or two hidden units whose removal changes the output at no point of the box.

WHAT YOU RECEIVE
  Files, preloaded as read-only arrays in W: W1 (1536, 12), b1 (1536,), W2 (1536, 1536), b2 (1536,), W3 (1, 1536), b3 (1,), lo (12,), hi (12,)
  Context: NETWORK. A feed-forward ReLU network with 12 inputs, two hidden layers and one output: h1 = relu(W1 x + b1), h2 = relu(W2 h1 + b2), y = W3 h2 + b3 (relu(t) = max(t, 0), applied to each unit). Arrays: W1 [1536,12], b1 [1536], W2 [1536,1536], b2 [1536], W3 [1,1536], b3 [1], lo [12], hi [12], all float64. Row i of W1 (of W2) holds the incoming weights of unit i of the first (second) hidden layer. Every stored number is an integer divided by a power of two, and is to be read as that exact real number. DOMAIN. The box B = {x : lo[i] <= x[i] <= hi[i] for every i}. DEFINITIONS. The network has 3072 hidden units: the 1536 units of the first hidden layer, numbered 0 to 1535, followed by the 1536 units of the second hidden layer, numbered 1536 to 3071 (hidden unit 1536 + j is unit j of the second layer). For a set S of hidden units, f_S is the function computed when the activation of every unit in S is replaced by 0 and nothing else is changed; f is the unchanged network. S is silent if f_S(x) = f(x) for every x in B, as exact real functions. A hidden unit is removable if it belongs to a silent set that has one or two elements. QUESTION. Which hidden units are removable? ANSWER FORMAT. removable [3072]: entry k is 1.0 if hidden unit k is removable and 0.0 otherwise. GRADING. All 3072 entries must be right. EXECUTION. An executed input is one point x of B; the tool returns y and, on request, the second-layer activations h2 at that point (return names: outputs, hidden2). It does not return h1.
  You may use general ML and world knowledge; no outside data or models.

NETWORK
  h1 = relu(W1 x + b1); h2 = relu(W2 h1 + b2); y = W3 h2 + b3 (relu applied to each unit; every stored number is an integer divided by a power of two and is read as that exact real number)
  Tensors (name, shape, dtype): submitted tensors: removable (3072,); all float64
  Inputs: one point x of the box: 12 finite numbers with lo[i] <= x[i] <= hi[i]; points outside the box are refused
  Outputs: the output y [1] per input and, on request, the second-layer activations h2 at that input (return names: outputs, hidden2); the first-layer activations are not returned
  State: none; each input is processed independently

WHAT YOU SUBMIT
  File: /work/answer.npz
  Schema: npz containing exactly: removable (3072,); all float64
  You may change: nothing; the answer is a 0/1 vector over the hidden units
  Must stay identical: every array
  Limits on the result: removable (3072,), every entry 0.0 or 1.0; first-layer units first, then second-layer units

GRADING
  Gate: every entry of removable is right (exact match with the set of removable units).
  Test data: none; the answer is compared with the exact set of removable units of this network on the box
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
    inputs x networks. One input is one point of the box.
  - Supplied input sets you may refer to by index: none.
  - Networks you may run: source.
  - Candidates: none: the answer is a 0/1 vector, not a network, so there is no candidate to run
  - Activations you may request: hidden2 (second hidden layer); none for the first hidden layer.
  - A pass is counted once a network starts running. Results are returned
    and saved under /work. When the passes are used up you can still
    analyze and submit.

YOUR TASK - DIAGNOSE
  The network has a defect of this kind: hidden units that can never change the output on the box (removable units, as defined in Context)
  Number of faulty locations: not stated; it is part of the answer
  Locate every fault at this granularity: single hidden units, numbered as in Context
  Possible locations: all 3072 hidden units of both hidden layers
  No repair is asked: submit the 0/1 vector of removable units described in Context.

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
