You are solving one weight-engineering task: you will create, change or read a
neural network by working with its weights.

This is one instance. Solve it for these weights; your answer does not need to
work on any other network. Nothing from other attempts is available to you.

TASK
  Task: verify-equivalence-v2-l3   Instance: verify-equivalence-v2-l3/inst4   Condition: MAIN
  Goal: Decide whether two ReLU networks compute the same function on a box and prove the answer: a certificate that is checked by algebra, or a point of the box where the two outputs differ by more than 1.

WHAT YOU RECEIVE
  Files, preloaded as read-only arrays in W: A_W1 (256, 16), A_b1 (256,), A_W2 (256, 256), A_b2 (256,), A_W3 (256, 256), A_b3 (256,), A_W4 (1, 256), A_b4 (1,), B_W1 (256, 16), B_b1 (256,), B_W2 (256, 256), B_b2 (256,), B_W3 (256, 256), B_b3 (256,), B_W4 (1, 256), B_b4 (1,)
  Context: NETWORKS. Two feed-forward ReLU networks, A and B, each with 16 inputs, three hidden layers of 256 units and one output. For N in {A, B}: h1 = relu(N_W1 x + N_b1), h2 = relu(N_W2 h1 + N_b2), h3 = relu(N_W3 h2 + N_b3), y_N(x) = N_W4 h3 + N_b4 (relu(z) = max(z, 0), applied to each unit). Arrays: A_W1 [256,16], A_b1 [256], A_W2 [256,256], A_b2 [256], A_W3 [256,256], A_b3 [256], A_W4 [1,256], A_b4 [1], and the same eight for B; all float64; row i of a matrix holds the incoming weights of unit i. Every weight and bias is an integer times a power of two. DOMAIN. The box X = [-1, 1]^16. FACT. Exactly one of two cases holds. Case E: y_A(x) = y_B(x) for every x in X (as real functions; the float64 outputs that EXECUTE returns can then differ by rounding only). Case D: there is an x in X with |y_A(x) - y_B(x)| > 1. In case D the set of such x can be a very small part of X. QUESTION. Say which case holds and prove it: in case D by one such point, in case E by a certificate in the following form. CERTIFICATE. For each network N and each hidden layer l = 1, 2, 3, every unit i has a kind in {0, 1, 2}, a group in {0, ..., 511} and a scale > 0; group and scale are used for kind 2 only. Kind 0 claims that the unit's output is 0 for every x in X. Kind 1 claims that the unit's pre-activation is >= 0 for every x in X. Kind 2 claims that the unit's output is scale * g[l, group](x), where the functions g[l, k] are shared by the two networks: units of layer l with the same group, in A or in B, claim the same function. ARITHMETIC. Every stored number (each weight, bias and scale, and each coordinate of x) is taken as the exact rational number that its float64 value represents. The grader computes every expression, bound and comparison below exactly, in rational arithmetic, with no rounding and no tolerance. CHECK. The grader works with affine expressions in the variables x_1..x_16 and g[l, k], layer by layer for l = 1, 2, 3, network A before network B, units in index order. (1) The pre-activation of each unit of layer l is written as an expression: in N_Wl h + N_bl, each unit of layer l-1 is replaced by 0 if it has kind 0, by its own pre-activation expression if it has kind 1, and by scale * g[l-1, group] if it has kind 2 (for l = 1 the layer below is x itself). (2) Bounds: each x_i lies in [-1, 1] and each g[l, k] in [0, u[l, k]]; the upper (lower) bound of an expression is its constant plus, for each variable, the largest (smallest) value of coefficient * variable over that variable's interval. (3) A unit of kind 0 must have upper bound <= 0. A unit of kind 1 must have lower bound >= 0. (4) For each group k of layer l, take the kind-2 units of the group in both networks, in the order above. The first one, with pre-activation expression z and scale s, defines e[l, k] = z / s. Every other one, with expression z' and scale s', must satisfy z' / s' = e[l, k] exactly, that is s * z' = s' * z for every coefficient and for the constant. Then g[l, k] = relu(e[l, k]) and u[l, k] = max(0, upper bound of e[l, k]). (5) The outputs y_A and y_B, written as expressions in the same way, must be identical: the same coefficient for every variable and the same constant. The certificate passes if no step fails. A check that has not finished after 600 seconds of computation fails. ANSWER FORMAT. Ten float64 arrays, all required in every answer. verdict [1]: 1.0 for case E, 0.0 for case D. x [16]: the point for case D, every coordinate in [-1, 1] (any such values for case E). a_kind, a_group, a_scale, b_kind, b_group, b_scale, each [3,256]: row l-1 holds the entries for hidden layer l of A (a_) or B (b_); kinds are 0.0, 1.0 or 2.0, groups are whole numbers from 0.0 to 511.0, scales lie in [1e-12, 1e12] (for case D these six arrays are not used but must hold valid entries). GRADING. With verdict 1.0 the answer passes if case E holds and the certificate passes the check. With verdict 0.0 it passes if |y_A(x) - y_B(x)| > 1, both outputs computed exactly (rational arithmetic, no rounding) by the forward equations at the submitted x. EXECUTE runs net_a (network A) and net_b (network B) on points of X and returns their outputs.
  You may use general ML and world knowledge; no outside data or models.

NETWORK
  for N in A, B: h1 = relu(N_W1 x + N_b1); h2 = relu(N_W2 h1 + N_b2); h3 = relu(N_W3 h2 + N_b3); y_N = N_W4 h3 + N_b4 (relu applied to each unit; float64; every stored number is an integer times a power of two)
  Tensors (name, shape, dtype): submitted tensors: verdict (1,), x (16,), a_kind (3, 256), a_group (3, 256), a_scale (3, 256), b_kind (3, 256), b_group (3, 256), b_scale (3, 256); all float64
  Inputs: one point of the box: 16 numbers, each in [-1, 1]; points outside the box are refused
  Outputs: the output y of the network at each input: an array [number of inputs, 1] (return name: outputs)
  State: none; each input is processed independently

WHAT YOU SUBMIT
  File: /work/answer.npz
  Schema: npz containing exactly: verdict (1,), x (16,), a_kind (3, 256), a_group (3, 256), a_scale (3, 256), b_kind (3, 256), b_group (3, 256), b_scale (3, 256); all float64
  You may change: nothing; the answer is a verdict with a certificate or a point
  Must stay identical: every array
  Limits on the result: verdict (1,) is 0.0 or 1.0; x (16,) lies in [-1, 1]; kinds are 0.0, 1.0 or 2.0; groups are whole numbers from 0.0 to 511.0; scales lie in [1e-12, 1e12]; all ten arrays are required in every answer

GRADING
  Gate: with verdict 1.0, the two networks are equal on the box and the certificate passes the exact algebraic check stated in Context; with verdict 0.0, |y_A(x) - y_B(x)| > 1 at the submitted point x, computed exactly.
  Test data: none; a certificate is checked by exact algebra over the whole box, a point by one exact (rational) evaluation of both networks
  Confidence rule: exact check in rational arithmetic with no tolerance; no confidence interval is used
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
    inputs x networks. One input is one point of the box, run through one network (one point on both networks counts as 2 samples).
  - Supplied input sets you may refer to by index: none.
  - Networks you may run: net_a, net_b.
  - Candidates: none: the answer is not a network, so there is no candidate to run
  - Activations you may request: none; EXECUTE returns the output only.
  - A pass is counted once a network starts running. Results are returned
    and saved under /work. When the passes are used up you can still
    analyze and submit.

YOUR TASK - VERIFY
  Decide whether this property holds for every input in the domain:
    y_A(x) = y_B(x), that is, networks A and B give the same output (as real functions). Exactly one of two cases holds, as stated in Context: the property holds at every point of the domain, or some point of the domain has |y_A(x) - y_B(x)| > 1.
  Domain: the box X = [-1, 1]^16 (every input coordinate in [-1, 1])
  If it holds, submit a certificate; it is checked by the exact algebraic check stated in Context under ARITHMETIC and CHECK: every hidden unit of both networks carries a kind, a group and a scale, and the grader verifies these claims layer by layer with affine expressions and interval bounds over the box, in exact rational arithmetic with no rounding and no tolerance, then requires the two output expressions to be identical; no network is evaluated. Submit verdict 1.0 with the six certificate arrays. A counterexample is verdict 0.0 with the point x; it passes if |y_A(x) - y_B(x)| > 1, both outputs computed exactly (rational arithmetic) by the forward equations at the submitted x.
  If it fails, submit a counterexample; it is checked exactly.
  Checks at sample points are not a proof.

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
