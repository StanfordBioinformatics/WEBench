You are solving one weight-engineering task: you will create, change or read a
neural network by working with its weights.

This is one instance. Solve it for these weights; your answer does not need to
work on any other network. Nothing from other attempts is available to you.

TASK
  Task: construct_fast-l5   Instance: construct_fast-l5/inst1   Condition: MAIN
  Goal: Compile this freshly supplied finite-state program into the fixed tied recurrent ReLU architecture UNDER A LATENCY AND WIDTH BUDGET: the hidden width is exactly 2*states+length and the SAME recurrent W,b are applied exactly length-1 times after the initial encoding layer, i.e.

WHAT YOU RECEIVE
  Files, preloaded as read-only arrays in W: transition_zero (20, 20), transition_one (20, 20), initial (20,), accept (20,), encoding (16, 16), offset (16,)
  Context: The full task statement is under YOUR TASK. The arrays it names (transition_zero, transition_one, initial, accept, encoding, offset) are among the files.
  You may use general ML and world knowledge; no outside data or models.

NETWORK
  target network (clocked_relu): q=x@encoding+offset; h=maximum(q@U+c,0); repeat recurrence_steps times: h=maximum(h@W+b,0); y=h@V+d
  Tensors (name, shape, dtype): target tensors: U (16, 56), c (56,), W (56, 56), b (56,), V (56, 1), d (1,); all float64
  Inputs: kind = boolean_cube; input_dim = 16; values = [0, 1]; size = 65536
  Outputs: 1 real-valued outputs
  State: the recurrence runs 15 steps inside one forward pass; no state is carried between inputs

WHAT YOU SUBMIT
  File: /work/answer.npz
  Schema: npz containing exactly: U (16, 56), c (56,), W (56, 56), b (56,), V (56, 1), d (1,); all float64
  You may change: every tensor in the submission
  Must stay identical: none; the supplied arrays are read-only
  Limits on the result: kind = clocked_relu; input_dim = 16; output_dim = 1; hidden_dim = 56; recurrence_steps = 15; 4201 parameters

GRADING
  Gate: on every input of the declared Boolean domain, the largest absolute error over the outputs is at most 1e-07.
  Test data: the complete declared Boolean domain, all 65536 inputs; nothing is sampled
  Confidence rule: exact check on a fixed, fully specified input set; no sampling interval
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
  - Networks you may run: none (the task supplies no network to run).
  - Candidates: a file in the submission schema; it is run as the target network, as the file is at the moment of the call
  - Activations you may request: none.
  - A pass is counted once a network starts running. Results are returned
    and saved under /work. When the passes are used up you can still
    analyze and submit.

YOUR TASK - CONSTRUCT
  Write weights for the target network so that it implements:
    Compile this freshly supplied finite-state program into the fixed tied recurrent ReLU architecture UNDER A LATENCY AND WIDTH BUDGET: the hidden width is exactly 2*states+length and the SAME recurrent W,b are applied exactly length-1 times after the initial encoding layer, i.e. one recurrent step per input symbol after the first (a standard compilation needs about two steps per symbol and more units). Read the input bits in coordinate order, starting from initial; a zero bit updates the row state vector by transition_zero and a one bit by transition_one. Return the final state's accept value. Transition rows and initial are one-hot; accept is binary. The fixed affine input encoding precedes trainable initialization. All binary words are graded, not only sampled examples. No state-layout or circuit construction is supplied.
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
