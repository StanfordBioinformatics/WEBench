You are solving one weight-engineering task: you will create, change or read a
neural network by working with its weights.

This is one instance. Solve it for these weights; your answer does not need to
work on any other network. Nothing from other attempts is available to you.

TASK
  Task: convert-exact-depth-l4   Instance: convert-exact-depth-l4/inst3   Condition: MAIN
  Goal: Write weights for a fixed stack of K non-ReLU layers so that it computes the same function as a given ReLU network on a box, to a relative error of 1e-5.

WHAT YOU RECEIVE
  Files, preloaded as read-only arrays in W: src_W1 (13, 3), src_b1 (13,), src_W2 (7, 13), src_b2 (7,), src_V (3, 7), src_c (3,), box_lo (3,), box_hi (3,), layer_type (11,), layer_tied (11,), layer_width (11,), head_type (1,)
  Context: The full task statement is under YOUR TASK.
  You may use general ML and world knowledge; no outside data or models.

NETWORK
  source: h_0 = x; h_j = relu(src_Wj h_(j-1) + src_bj), j = 1..L; y = src_V h_L + src_c. target: g_0 = x; z_k = A_k g_(k-1) + b_k; g_k = f_k(z_k), k = 1..K; then the head. f by layer type: 1 |z|; 2 |z - 2 floor(z/2 + 1/2)|; 3 z + sin(z)^2; 4 sin(z); 5 z/(1 + |z|); 6 product, g[i] = z[i] * z[n + i]. A tied layer uses A_k = A_(k-1). Head 0: y = V g_K + c. Head 1: u = V g_K + c, y_j = max(u[3j..3j+2]) - mean(u[3j..3j+2]). All in float64
  Tensors (name, shape, dtype): submitted tensors: A1 (6, 3), b1 (6,), A2 (6, 6), b2 (6,), A3 (18, 6), b3 (18,), A4 (10, 18), b4 (10,), A5 (10, 10), b5 (10,), A6 (20, 10), b6 (20,), A7 (20, 10), b7 (20,), A8 (10, 10), b8 (10,), A9 (10, 10), b9 (10,), A10 (10, 10), b10 (10,), A11 (10, 10), b11 (10,), V (9, 10), c (9,); all float64
  Inputs: one point of the box: 3 finite numbers with box_lo[i] <= x[i] <= box_hi[i]
  Outputs: the network's outputs at each point: an array [points, outputs]
  State: none; each input is processed independently

WHAT YOU SUBMIT
  File: /work/answer.npz
  Schema: npz containing exactly: A1 (6, 3), b1 (6,), A2 (6, 6), b2 (6,), A3 (18, 6), b3 (18,), A4 (10, 18), b4 (10,), A5 (10, 10), b5 (10,), A6 (20, 10), b6 (20,), A7 (20, 10), b7 (20,), A8 (10, 10), b8 (10,), A9 (10, 10), b9 (10,), A10 (10, 10), b10 (10,), A11 (10, 10), b11 (10,), V (9, 10), c (9,); all float64
  You may change: every submitted tensor (the weights of the target)
  Must stay identical: the source network and the target's architecture: layer types, channel counts, tied layers and head
  Limits on the result: the layer types, channel counts, tied layers and head stated in the task; every entry finite with magnitude at most 1e15

GRADING
  Gate: at every hidden input x and for every output j, |target_j(x) - source_j(x)| is at most 1e-5 * max(1, |source_j(x)|).
  Test data: a fixed hidden set of about 3,000 inputs in the box: random points, every corner, points on faces, points at which a pre-activation of the source is zero up to rounding, and points close to those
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
    inputs x networks. One input is one point of the box.
  - Supplied input sets you may refer to by index: none.
  - Networks you may run: source.
  - Candidates: a file in the submission schema; it is run on each point you give, as the file is at the moment of the call
  - Activations you may request: none; EXECUTE returns the outputs only.
  - A pass is counted once a network starts running. Results are returned
    and saved under /work. When the passes are used up you can still
    analyze and submit.

YOUR TASK - CONVERT
  Express the source network in this form: SOURCE NETWORK. A ReLU network with 3 inputs, 2 hidden layers and 3 outputs: h_0 = x, h_j = relu(src_Wj h_(j-1) + src_bj) for j = 1..2, y = src_V h_2 + src_c (relu(t) = max(t, 0), applied to each unit). Arrays: src_W1 [13, 3], src_b1 [13], src_W2 [7, 13], src_b2 [7], src_V [3, 7], src_c [3], all float64. Every entry is an integer times a power of two. INPUT BOX. The inputs are the points x with box_lo[i] <= x[i] <= box_hi[i] for every i; box_lo [3] and box_hi [3] are given. TARGET NETWORK. Its architecture is fixed and you write its weights. It has 11 hidden layers: g_0 = x and, for k = 1..11, z_k = A_k g_(k-1) + b_k, g_k = f_k(z_k). Layer k has n_k output channels (n_0 = 3) and one of six types. Types 1 to 5 act on each channel, with A_k [n_k, n_(k-1)] and b_k [n_k]: type 1 (absolute value) g = |z|; type 2 (triangle wave) g = |z - 2 floor(z/2 + 1/2)|; type 3 (Snake) g = z + sin(z)^2; type 4 (sine) g = sin(z); type 5 (softsign) g = z / (1 + |z|). Type 6 (product) has A_k [2 n_k, n_(k-1)] and b_k [2 n_k], and g_k[i] = z_k[i] * z_k[n_k + i] for i = 0..n_k - 1. A layer marked tied has no matrix of its own: it uses A_k = A_(k-1), the same array as the layer before it, and its own b_k. The head is max-minus-mean over three channels per output: u = V g_11 + c with V [9, n_11] and c [9], and y_j = max(u[3j], u[3j+1], u[3j+2]) - (u[3j] + u[3j+1] + u[3j+2]) / 3 for j = 0..2. The layers of this target are: layer 1: type 3 (Snake), 6 channels; layer 2: type 4 (sine), 6 channels; layer 3: type 2 (triangle wave), 18 channels; layer 4: type 4 (sine), 10 channels; layer 5: type 5 (softsign), 10 channels; layer 6: type 6 (product), 10 channels; layer 7: type 6 (product), 10 channels; layer 8: type 4 (sine), 10 channels; layer 9: type 4 (sine), 10 channels; layer 10: type 3 (Snake), 10 channels; layer 11: type 4 (sine), 10 channels. The arrays layer_type [11], layer_tied [11] (1 = tied), layer_width [11] and head_type [1] (0 = linear, 1 = max-minus-mean) repeat these numbers. REQUIRED. Weights for the target such that it computes the same function as the source on the box, within the tolerance below. Such weights exist for this architecture. Channels you do not need may be left at zero. ANSWER FORMAT. A1 [6, 3], b1 [6], A2 [6, 6], b2 [6], A3 [18, 6], b3 [18], A4 [10, 18], b4 [10], A5 [10, 10], b5 [10], A6 [20, 10], b6 [20], A7 [20, 10], b7 [20], A8 [10, 10], b8 [10], A9 [10, 10], b9 [10], A10 [10, 10], b10 [10], A11 [10, 10], b11 [10], V [9, 10], c [9]; all float64, every entry finite with magnitude at most 1e15. GRADING. The target with your weights and the source are evaluated in float64 on a hidden set of 2874 inputs in the box: random points, every corner of the box, points on its faces, points at which the pre-activation of a hidden unit of the source is zero up to rounding, and points close to those. At every hidden input x and for every output j, |target_j(x) - source_j(x)| must be at most 1e-5 * max(1, |source_j(x)|). EXECUTION. The source, and any candidate file in the answer format, can be run on points of the box; a run returns the 3 outputs for each point.
  It must match the source: on the hidden inputs in the box, for every output j: |target_j(x) - source_j(x)| <= 1e-5 * max(1, |source_j(x)|). The full rule is in the text above.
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
