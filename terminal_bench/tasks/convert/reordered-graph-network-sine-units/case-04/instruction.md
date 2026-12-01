You are solving one weight-engineering task: you will create, change or read a
neural network by working with its weights.

This is one instance. Solve it for these weights; your answer does not need to
work on any other network. Nothing from other attempts is available to you.

TASK
  Task: transport__graphs__nonstandard__l0   Instance: transport__graphs__nonstandard__l0/inst3   Condition: MAIN
  Goal: Re-express every layer of the supplied message-passing GNN under the declared input, node and hidden-channel coordinates.

WHAT YOU RECEIVE
  Files, preloaded as read-only arrays in W: W1 (64, 188), b1 (188,), W2 (188, 188), b2 (188,), head (188, 1), offset (1,), Wg (188, 188), bg (188,), input_basis (64, 64), hidden_order1 (188, 188), hidden_order2 (188, 188), node_order (8, 8)
  Context: The full task statement is under YOUR TASK. Inputs you run must be numeric arrays that you construct; no dataset, photographs or labels are supplied.
  You may use general ML and world knowledge; no outside data or models.

NETWORK
  adjacency: Inputs contain a simple undirected adjacency A without self loops. Let B=(A+I)/row_sum(A+I).
  nonstandard: h1=sin(B@X@W1+b1); m=B@h1; h2=sin(m@W2+b2)*cos(m@Wg+bg); y=mean_nodes(h2@head)+offset.
  Tensors (name, shape, dtype): target tensors: W1 (64, 188), b1 (188,), W2 (188, 188), b2 (188,), head (188, 1), offset (1,), Wg (188, 188), bg (188,); all float64
  Inputs: input shape [576]; Each numeric input row concatenates an8x8 simple-undirected adjacency without self loops and an8x64 real node-feature matrix, both row-major. Candidate coordinate conversions are applied by the trusted evaluator.
  Outputs: see the network definition
  State: none; each input is processed independently

WHAT YOU SUBMIT
  File: /work/answer.npz
  Schema: npz containing exactly: W1 (64, 188), b1 (188,), W2 (188, 188), b2 (188,), head (188, 1), offset (1,), Wg (188, 188), bg (188,); all float64
  You may change: every tensor in the submission
  Must stay identical: none; the supplied arrays are read-only
  Limits on the result: architecture: row-normalized sine/product-gated message-passing GNN; 83473 target parameters

GRADING
  Gates: (1) every submitted tensor is within 1e-07 of the source tensor expressed in the declared coordinates; (2) on every hidden input, the absolute output error against the source is at most 1e-07.
  Test data: 24 hidden synthetic inputs, plus a direct comparison of the submitted tensors
  Confidence rule: exact check on the fixed hidden set; no sampling interval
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
  - Activations you may request: none.
  - A pass is counted once a network starts running. Results are returned
    and saved under /work. When the passes are used up you can still
    analyze and submit.

YOUR TASK - CONVERT
  Express the source network in this form: Re-express every layer of the supplied message-passing GNN under the declared input, node and hidden-channel coordinates. Candidate gets A'=node_order.T@A@node_order and X'=node_order.T@X@input_basis. Its first and second hidden feature coordinates are the source features right-multiplied by hidden_order1 and hidden_order2, respectively. Preserve the scalar output. The input basis is orthogonal; order matrices are permutations. Do not return the unchanged source tensors.
  It must match the source: max absolute output error <= 1e-07; declared coordinate tensor max error <= 1e-07
  The result must run alone, without the source network.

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
