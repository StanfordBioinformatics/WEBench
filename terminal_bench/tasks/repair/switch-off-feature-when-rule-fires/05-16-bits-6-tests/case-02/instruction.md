You are solving one weight-engineering task: you will create, change or read a
neural network by working with its weights.

This is one instance. Solve it for these weights; your answer does not need to
work on any other network. Nothing from other attempts is available to you.

TASK
  Task: repair-l5   Instance: repair-l5/inst1   Condition: MAIN
  Goal: Repair the source by conditionally suppressing one SECOND-hidden-layer feature, selected by the one-hot selector.

WHAT YOU RECEIVE
  Files, preloaded as read-only arrays in W: source_W1 (16, 20), source_b1 (20,), source_W2 (20, 14), source_b2 (14,), source_head (14, 2), source_bias (2,), predicate_weights (20, 6), thresholds (6,), selector (14,)
  Context: The full task statement is under YOUR TASK. The arrays it names (predicate_weights, thresholds, selector) are among the files.
  You may use general ML and world knowledge; no outside data or models.

NETWORK
  source network (deep_feature_source): h1=maximum(x@W1+b1,0); h2=maximum(h1@W2+b2,0); y=h2@head+bias. A source forward returns outputs, hidden1 and hidden2 from this one execution.
  target network (deep_relu): h=x; for i=1..hidden_layers: h=maximum(h@Wi+bi,0); y=h@W(hidden_layers+1)+b(hidden_layers+1)
  Tensors (name, shape, dtype): target tensors: W1 (16, 20), b1 (20,), W2 (20, 26), b2 (26,), W3 (26, 20), b3 (20,), W4 (20, 20), b4 (20,), W5 (20, 14), b5 (14,), W6 (14, 2), b6 (2,); all float64
  Inputs: kind = boolean_cube; input_dim = 16; values = [0, 1]; size = 65536
  Outputs: 2 real-valued outputs
  State: none; each input is processed independently

WHAT YOU SUBMIT
  File: /work/answer.npz
  Schema: npz containing exactly: W1 (16, 20), b1 (20,), W2 (20, 26), b2 (26,), W3 (26, 20), b3 (20,), W4 (20, 20), b4 (20,), W5 (20, 14), b5 (14,), W6 (14, 2), b6 (2,); all float64
  You may change: every tensor in the submission
  Must stay identical: none; the supplied arrays are read-only
  Limits on the result: kind = deep_relu; input_dim = 16; output_dim = 2; hidden_layers = 5; hidden_widths = [20, 26, 20, 20, 14]; 2170 parameters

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
  - Networks you may run: source.
  - Candidates: a file in the submission schema; it is run as the target network, as the file is at the moment of the call
  - Activations you may request: hidden1, hidden2 (source network only).
  - A pass is counted once a network starts running. Results are returned
    and saved under /work. When the passes are used up you can still
    analyze and submit.

YOUR TASK - REPAIR
  The network was damaged: Repair the source by conditionally suppressing one SECOND-hidden-layer feature, selected by the one-hot selector. Compute predicate scores hidden1@predicate_weights; each score is an integer on the declared Boolean domain. Predicate i is true exactly when its score is >= thresholds[i]. Intervene when an odd number of the 6 predicates is true. At intervention inputs set only the selected hidden2 activation to zero before the unchanged source head; otherwise preserve the source output. Build the specified five-hidden-layer ReLU target. Hidden source units have arbitrary positive scales/order. All Boolean inputs are graded. Source probes return its output and both hidden activations from the same metered forward.
  Restore: the behaviour the statement above defines
  Keep: the source's behaviour wherever the statement requires no intervention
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
