You are solving one weight-engineering task: you will create, change or read a
neural network by working with its weights.

This is one instance. Solve it for these weights; your answer does not need to
work on any other network. Nothing from other attempts is available to you.

TASK
  Task: merge_multi-l4   Instance: merge_multi-l4/inst2   Condition: MAIN
  Goal: Merge the N=2^b source networks net0..net(N-1) into ONE network of the target architecture (one hidden layer of width sum(h_i)+(N-b-1) plus an input skip term).

WHAT YOU RECEIVE
  Files, preloaded as read-only arrays in W: net0_W1 (8, 3), net0_b1 (3,), net0_Wo (3, 1), net0_bo (1,), net1_W1 (8, 3), net1_b1 (3,), net1_Wo (3, 1), net1_bo (1,), net2_W1 (8, 3), net2_b1 (3,), net2_Wo (3, 1), net2_bo (1,), net3_W1 (8, 3), net3_b1 (3,), net3_Wo (3, 1), net3_bo (1,), net4_W1 (8, 3), net4_b1 (3,), net4_Wo (3, 1), net4_bo (1,), net5_W1 (8, 3), net5_b1 (3,), net5_Wo (3, 1), net5_bo (1,), net6_W1 (8, 3), net6_b1 (3,), net6_Wo (3, 1), net6_bo (1,), net7_W1 (8, 3), net7_b1 (3,), net7_Wo (3, 1), net7_bo (1,), selector_bits (3,)
  Context: The full task statement is under YOUR TASK. The arrays it names (selector_bits) are among the files.
  You may use general ML and world knowledge; no outside data or models.

NETWORK
  net0 network (relu_stack_bool): h=maximum(x@W1+b1,0); y=h@Wo+bo. Inputs are binary rows in {0,1}^d; the function is graded on ALL 2^d of them.
  net1 network (relu_stack_bool): h=maximum(x@W1+b1,0); y=h@Wo+bo. Inputs are binary rows in {0,1}^d; the function is graded on ALL 2^d of them.
  net2 network (relu_stack_bool): h=maximum(x@W1+b1,0); y=h@Wo+bo. Inputs are binary rows in {0,1}^d; the function is graded on ALL 2^d of them.
  net3 network (relu_stack_bool): h=maximum(x@W1+b1,0); y=h@Wo+bo. Inputs are binary rows in {0,1}^d; the function is graded on ALL 2^d of them.
  net4 network (relu_stack_bool): h=maximum(x@W1+b1,0); y=h@Wo+bo. Inputs are binary rows in {0,1}^d; the function is graded on ALL 2^d of them.
  net5 network (relu_stack_bool): h=maximum(x@W1+b1,0); y=h@Wo+bo. Inputs are binary rows in {0,1}^d; the function is graded on ALL 2^d of them.
  net6 network (relu_stack_bool): h=maximum(x@W1+b1,0); y=h@Wo+bo. Inputs are binary rows in {0,1}^d; the function is graded on ALL 2^d of them.
  net7 network (relu_stack_bool): h=maximum(x@W1+b1,0); y=h@Wo+bo. Inputs are binary rows in {0,1}^d; the function is graded on ALL 2^d of them.
  target network (relu_stack_bool_skip): h=maximum(x@W1+b1,0); y=h@Wo+bo+x@skip. Inputs are binary rows in {0,1}^d; graded on ALL 2^d of them.
  Tensors (name, shape, dtype): target tensors: W1 (8, 28), b1 (28,), Wo (28, 1), bo (1,), skip (8, 1); all float64
  Inputs: input_dim = 8; lower = 0.0; upper = 1.0; binary = True; size = 256
  Outputs: 1 real-valued outputs
  State: none; each input is processed independently

WHAT YOU SUBMIT
  File: /work/answer.npz
  Schema: npz containing exactly: W1 (8, 28), b1 (28,), Wo (28, 1), bo (1,), skip (8, 1); all float64
  You may change: every tensor in the submission
  Must stay identical: none; the supplied arrays are read-only
  Limits on the result: kind = relu_stack_bool_skip; input_dim = 8; output_dim = 1; widths = [28]; 289 parameters

GRADING
  Gate: on every input of the declared Boolean domain, the absolute error of the output against the required value is at most 1e-07.
  Test data: the complete Boolean domain, all 256 inputs; nothing is sampled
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
  - Networks you may run: net0, net1, net2, net3, net4, net5, net6, net7.
  - Candidates: a file in the submission schema; it is run as the target network, as the file is at the moment of the call
  - Activations you may request: none.
  - A pass is counted once a network starts running. Results are returned
    and saved under /work. When the passes are used up you can still
    analyze and submit.

YOUR TASK - MERGE
  Combine these source networks into one: Merge the N=2^b source networks net0..net(N-1) into ONE network of the target architecture (one hidden layer of width sum(h_i)+(N-b-1) plus an input skip term). The b selector bits are the input coordinates listed in selector_bits; the binary code c = sum_t x[selector_bits[t]]*2^t selects net c, and the merged network must equal net c's output on every binary input whose selector code is c. Exactness on all 2^d binary inputs is required; the networks' output biases differ and depend jointly on the selector bits. Bounds on pre-activations can be read from the weights.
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
