You are solving one weight-engineering task: you will create, change or read a
neural network by working with its weights.

This is one instance. Solve it for these weights; your answer does not need to
work on any other network. Nothing from other attempts is available to you.

TASK
  Task: compress-hidden-law-l2   Instance: compress-hidden-law-l2/inst3   Condition: MAIN
  Goal: Replace the second linear layer by one of the stated rank so that the outputs change little on hidden inputs drawn from the Gaussian law behind the network's normalisation constants.

WHAT YOU RECEIVE
  Files, preloaded as read-only arrays in W: W1 (117, 12), b1 (117,), m1 (117,), v1 (117,), g1 (117,), be1 (117,), W2 (96, 117), b2 (96,), m2 (96,), v2 (96,), g2 (96,), be2 (96,), rank (1,), gate (1,)
  Context: The full task statement is under YOUR TASK.
  You may use general ML and world knowledge; no outside data or models.

NETWORK
  z1 = W1 x + b1; h = relu(g1 * (z1 - m1) / sqrt(v1) + be1); z2 = W2 h + b2; y = g2 * (z2 - m2) / sqrt(v2) + be2 (relu, *, /, sqrt entry by entry; float64). m1, v1, m2, v2 are the normalisation constants. Candidate: z2' = U (V h) + b replaces z2; everything else is unchanged
  Tensors (name, shape, dtype): submitted tensors: U (96, 12), V (12, 117), b (96,); all float64
  Inputs: one row of 12 finite numbers with magnitude at most 1e6
  Outputs: the 96 outputs y (of the source or of a candidate); on request also the hidden activations h
  State: none; each input is processed independently

WHAT YOU SUBMIT
  File: /work/answer.npz
  Schema: npz containing exactly: U (96, 12), V (12, 117), b (96,); all float64
  You may change: the second linear layer only, as the factors U, V and the bias b
  Must stay identical: W1, b1, m1, v1, g1, be1, m2, v2, g2, be2 (the candidate uses the source's values)
  Limits on the result: U (96, r), V (r, 117), b (96,) with the rank r stated in the task; finite entries with magnitude at most 1e6

GRADING
  Gate: the relative squared output error on the hidden test inputs is at most the gate stated in the task.
  Test data: 4,096 hidden inputs drawn independently from the Gaussian law N(mu, Sigma) behind the normalisation constants; mu and Sigma are not given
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
    inputs x networks. One input is one row of 12 numbers.
  - Supplied input sets you may refer to by index: none.
  - Networks you may run: source.
  - Candidates: a file in the submission schema (U, V, b); it is run on the inputs you give, as the file is at the moment of the call
  - Activations you may request: hidden (the first-layer activations h, one row per input).
  - A pass is counted once a network starts running. Results are returned
    and saved under /work. When the passes are used up you can still
    analyze and submit.

YOUR TASK - COMPRESS
  Produce a network that meets the quality gate within this resource limit:
    rank of the second linear layer <= the rank r stated in the task (12)
  How the resource is counted: NETWORK. A feed-forward network with 12 inputs, 117 hidden units and 96 outputs, with a normalisation step after each of its two linear layers: z1 = W1 x + b1; h = relu(g1 * (z1 - m1) / sqrt(v1) + be1); z2 = W2 h + b2; y = g2 * (z2 - m2) / sqrt(v2) + be2 (relu(t) = max(t, 0); *, /, sqrt and relu act entry by entry). Arrays, all float64: W1 [117,12]; b1, m1, v1, g1, be1 [117]; W2 [96,117]; b2, m2, v2, g2, be2 [96]. CONSTANTS. The normalisation constants m1, v1, m2, v2 are population moments under one input law. Let x be drawn from a 12-dimensional Gaussian law with mean vector mu and covariance matrix Sigma (symmetric, positive definite). Then m1[i] and v1[i] are the mean and the variance of z1[i], and m2[j] and v2[j] are the mean and the variance of z2[j]. They were computed from mu and Sigma by exact formulas, not estimated from samples, and are accurate to a relative error below 1e-9. mu and Sigma are not given. RESOURCE. You replace the second linear layer by one of rank at most 12. Submit U [96,12], V [12,117] and b [96]. The candidate network computes z2' = U (V h) + b in place of z2 and is otherwise the network above, with the same W1, b1, m1, v1, g1, be1, m2, v2, g2 and be2; its outputs are y'. The rank is counted as the number of columns of U, which is fixed at 12 by the shape. Entries of U, V and b must be finite with magnitude at most 1e6. GRADING. The test inputs are 4,096 points x_1, ..., x_4096 drawn independently from the Gaussian law with the mean mu and covariance Sigma described above. They are hidden. The error is the sum over the test inputs n and the outputs j of (y'_j(x_n) - y_j(x_n))^2, divided by the sum over n and j of (y_j(x_n) - a_j)^2, where a_j is the mean of y_j over the test inputs. The gate is: error at most 0.09355. The same numbers are in the arrays rank [1] and gate [1].
  Everything the network needs counts: weights, scales, codebooks, indices
  and any other state.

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
