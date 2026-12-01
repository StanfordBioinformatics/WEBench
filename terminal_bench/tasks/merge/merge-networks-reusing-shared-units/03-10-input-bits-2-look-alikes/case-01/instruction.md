You are solving one weight-engineering task: you will create, change or read a
neural network by working with its weights.

This is one instance. Solve it for these weights; your answer does not need to
work on any other network. Nothing from other attempts is available to you.

TASK
  Task: merge_shared-l5   Instance: merge_shared-l5/inst0   Condition: MAIN
  Goal: Merge the two source networks (fine-tuned variants of one base network) into ONE network of the target architecture (one hidden layer plus an input skip term) that equals the left network on every binary input whose selector bit (public constant selector_bit) is 0 and the right network on every binary input whose selector bit is 1.

WHAT YOU RECEIVE
  Files, preloaded as read-only arrays in W: left_W1 (10, 10), left_b1 (10,), left_Wo (10, 1), left_bo (1,), right_W1 (10, 10), right_b1 (10,), right_Wo (10, 1), right_bo (1,), selector_bit (1,)
  Context: The full task statement is under YOUR TASK. The arrays it names (selector_bit) are among the files.
  You may use general ML and world knowledge; no outside data or models.

NETWORK
  left network (relu_stack_bool): h=maximum(x@W1+b1,0); y=h@Wo+bo. Inputs are binary rows in {0,1}^d; the function is graded on ALL 2^d of them.
  right network (relu_stack_bool): h=maximum(x@W1+b1,0); y=h@Wo+bo. Inputs are binary rows in {0,1}^d; the function is graded on ALL 2^d of them.
  target network (relu_stack_bool_skip): h=maximum(x@W1+b1,0); y=h@Wo+bo+x@skip. Inputs are binary rows in {0,1}^d; graded on ALL 2^d of them.
  Tensors (name, shape, dtype): target tensors: W1 (10, 15), b1 (15,), Wo (15, 1), bo (1,), skip (10, 1); all float64
  Inputs: input_dim = 10; lower = 0.0; upper = 1.0; binary = True; size = 1024
  Outputs: 1 real-valued outputs
  State: none; each input is processed independently

WHAT YOU SUBMIT
  File: /work/answer.npz
  Schema: npz containing exactly: W1 (10, 15), b1 (15,), Wo (15, 1), bo (1,), skip (10, 1); all float64
  You may change: every tensor in the submission
  Must stay identical: none; the supplied arrays are read-only
  Limits on the result: kind = relu_stack_bool_skip; input_dim = 10; output_dim = 1; widths = [15]; 191 parameters

GRADING
  Gate: on every input of the declared Boolean domain, the absolute error of the output against the required value is at most 1e-07.
  Test data: the complete Boolean domain, all 1024 inputs; nothing is sampled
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
  - Networks you may run: left, right.
  - Candidates: a file in the submission schema; it is run as the target network, as the file is at the moment of the call
  - Activations you may request: none.
  - A pass is counted once a network starts running. Results are returned
    and saved under /work. When the passes are used up you can still
    analyze and submit.

YOUR TASK - MERGE
  Combine these source networks into one: Merge the two source networks (fine-tuned variants of one base network) into ONE network of the target architecture (one hidden layer plus an input skip term) that equals the left network on every binary input whose selector bit (public constant selector_bit) is 0 and the right network on every binary input whose selector bit is 1. The hidden-width budget is SMALLER than h_left+h_right: some hidden units are shared by both networks (identical up to permutation and positive rescaling, with the same output contribution) and can be kept once without gating; units with the same input feature but a different output contribution are NOT shared. Exactness on all 2^d binary inputs is required; bounds on pre-activations can be read from the weights.
  Routing and conflicts: as the statement above defines
  Each source has its own gate; a high average does not make up for a failed
  source. Routers and kept source parts count toward the size limit.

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
