You are solving one weight-engineering task: you will create, change or read a
neural network by working with its weights.

This is one instance. Solve it for these weights; your answer does not need to
work on any other network. Nothing from other attempts is available to you.

TASK
  Task: merge-gru-l0   Instance: merge-gru-l0/inst1   Condition: MAIN
  Goal: Build one GRU with the stated number of hidden units whose eight outputs reproduce, at every step, the four outputs of each of two 64-unit source GRUs that read the same input sequence.

WHAT YOU RECEIVE
  Files, preloaded as read-only arrays in W: A_W_ih (192, 8), A_W_hh (192, 64), A_b_ih (192,), A_b_hh (192,), A_V (4, 64), A_c (4,), B_W_ih (192, 8), B_W_hh (192, 64), B_b_ih (192,), B_b_hh (192,), B_V (4, 64), B_c (4,)
  Context: SOURCES. Two recurrent networks, A and B, read the same input sequence x_1, ..., x_T (each x_t has 8 channels). Each is a GRU with 64 hidden units, zero initial state and 4 linear outputs. Both come from training on one controlled dynamical system: each predicts four quantities of that system from the inputs, and the two sets of quantities differ. What must be reproduced is the two networks' own outputs, not the system. CONVENTION (the same for the sources and for your network; H hidden units, k outputs; float64). Arrays W_ih [3H,8], W_hh [3H,H], b_ih [3H], b_hh [3H], V [k,H], c [k]. Rows 0..H-1 of W_ih, W_hh, b_ih and b_hh belong to the reset gate r, rows H..2H-1 to the update gate z and rows 2H..3H-1 to the candidate n (the PyTorch layout); W_ir, b_ir, W_hr, b_hr denote the r rows, and likewise for z and n. For t = 1, ..., T: r_t = sig(W_ir x_t + b_ir + W_hr h_{t-1} + b_hr); z_t = sig(W_iz x_t + b_iz + W_hz h_{t-1} + b_hz); n_t = tanh(W_in x_t + b_in + r_t * (W_hn h_{t-1} + b_hn)); h_t = (1 - z_t) * n_t + z_t * h_{t-1}; y_t = V h_t + c; with h_0 = 0, * the elementwise product and sig(u) = (1 + tanh(u/2))/2. ARRAYS. A_W_ih [192,8], A_W_hh [192,64], A_b_ih [192], A_b_hh [192], A_V [4,64], A_c [4] are source A in this convention (k = 4); the arrays with prefix B_ are source B. INPUT LAW. Every input value is a multiple of 1/64 in [-1, 1], and the eight channels are drawn independently of each other except channels 6 and 7. Channels 0, 1, 2 (piecewise-constant controls): the steps are split into consecutive segments whose lengths are independent and uniform on {8, 9, ..., 48} (the last segment is cut at the end of the sequence); each segment holds one value, uniform on the 129 multiples of 1/64 in [-1, 1]. Channels 3, 4, 5 (bounded random inputs): for each sequence and channel an amplitude a is drawn uniformly from the multiples of 1/64 in [1/4, 1]; every step's value is then drawn independently and uniformly from the multiples of 1/64 in [-a, a]. Channels 6 and 7 (correlated pulses): going through the steps in order, at each step at which no pulse is in progress a pulse starts with probability 1/24; it lasts 1, 2 or 3 steps (equally likely, cut at the end of the sequence); during it channel 6 holds a value a, uniform on the multiples of 1/64 with 1/2 <= |a| <= 1, and channel 7 holds a, -a or 0 with probabilities 1/2, 1/4, 1/4. Both are 0 outside pulses. TASK. Submit one GRU in the same convention with exactly H = 128 hidden units and k = 8 outputs (54,024 parameters): W_ih [384,8], W_hh [384,128], b_ih [384], b_hh [384], V [8,128], c [8]. Its outputs 0 to 3 must reproduce the four outputs of A, in A's order, and its outputs 4 to 7 the four outputs of B, at every step, when it reads the same input sequence as the sources. A unit whose weights and biases are all zero stays at 0. Entries must be finite with magnitude at most 1e8. GRADING. 256 hidden sequences of length T = 256, independent draws from the input law (not given to you), are run through A, B and your network. For each source j in {A, B}, with y its outputs and yhat your corresponding four outputs, E_j = sqrt( sum_{i,t} ||yhat_{i,t} - y_{i,t}||^2 / sum_{i,t} ||y_{i,t} - ybar_j||^2 ), the sums running over all sequences i and steps t, where ybar_j is the mean output vector of source j over all hidden sequences and steps. F_j is the same quantity over the final quarter only (steps 193 to 256, with ybar_j the mean over those steps). Gates, all four required: E_A <= 0.05, E_B <= 0.05, F_A <= 0.05, F_B <= 0.05. Each is judged by the upper end of a two-sided 95% interval with the sequences as independent observations: the ratio under the square root is estimated from per-sequence sums of numerator and denominator, its interval comes from the delta method for a ratio, and the square root of the upper end must not exceed the gate. Non-finite outputs fail.
  You may use general ML and world knowledge; no outside data or models.

NETWORK
  sources and your network (H units, k outputs; PyTorch row layout r, z, n; float64): r_t = sig(W_ir x_t + b_ir + W_hr h_(t-1) + b_hr); z_t = sig(W_iz x_t + b_iz + W_hz h_(t-1) + b_hz); n_t = tanh(W_in x_t + b_in + r_t * (W_hn h_(t-1) + b_hn)); h_t = (1 - z_t) * n_t + z_t * h_(t-1); y_t = V h_t + c; h_0 = 0; sig(u) = (1 + tanh(u/2))/2. Sources: H = 64, k = 4 (arrays A_*, B_*); yours: H as stated, k = 8
  Tensors (name, shape, dtype): submitted tensors: W_ih (384, 8), W_hh (384, 128), b_ih (384,), b_hh (384,), V (8, 128), c (8,); all float64
  Inputs: input sequences: an array [n, T, 8] of n sequences of T steps (1 <= T <= 256, all of one length), every value finite and in [-1, 1]; every network starts each sequence from h_0 = 0. The graded sequences follow the input law stated in Context
  Outputs: outputs y_1 .. y_T: [n, T, 4] for A or B, [n, T, 8] for a candidate
  State: the hidden state h_t (64 units for A and B, H for your network), reset to h_0 = 0 at the start of every sequence; EXECUTE can return h_t and the gate values z_t, r_t, n_t for t = 1 .. T

WHAT YOU SUBMIT
  File: /work/answer.npz
  Schema: npz containing exactly: W_ih (384, 8), W_hh (384, 128), b_ih (384,), b_hh (384,), V (8, 128), c (8,); all float64
  You may change: every submitted tensor: the whole merged GRU
  Must stay identical: the source arrays (read-only); they are not part of your network
  Limits on the result: exactly 128 hidden units (W_hh has 128 columns) and 8 outputs; outputs 0-3 for A and 4-7 for B; finite entries with magnitude at most 1e8

GRADING
  For each source j in {A, B}: E_j, the normalised error of your outputs against source j's outputs over all hidden sequences and steps, and F_j, the same over steps 193 to 256 only, both normalised by source j's own output variance (definitions in Context). Gates, all four required: E_A <= 0.05, E_B <= 0.05, F_A <= 0.05, F_B <= 0.05, each judged by the upper end of its 95% interval.
  Test data: 256 hidden sequences of 256 steps, independent draws from the public input law stated in Context; not supplied
  Confidence rule: the sequences are the independent observations; for each gate, a two-sided 95% interval of the squared-error ratio by the delta method from per-sequence sums; the square root of its upper end must not exceed the gate, so a borderline result fails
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
    inputs x networks. One input is one whole sequence of up to 256 steps.
  - Supplied input sets you may refer to by index: none.
  - Networks you may run: A, B.
  - Candidates: a file in the submission schema that passes the format check; it is run on the sequences you give, as the file is at the moment of the call
  - Activations you may request: outputs; state (h_t); update_gate (z_t); reset_gate (r_t); new_gate (n_t); each an array [n, T, units] for t = 1 .. T.
  - A pass is counted once a network starts running. Results are returned
    and saved under /work. When the passes are used up you can still
    analyze and submit.

YOUR TASK - MERGE
  Combine these source networks into one: source GRU A (arrays A_*) and source GRU B (arrays B_*), 64 hidden units and 4 outputs each, both reading the same 8-channel input sequence
  Routing and conflicts: There is no router and no task identity to infer: from the one input sequence, your network must produce A's four outputs (outputs 0-3) and B's four outputs (outputs 4-7) at every step simultaneously. Every unit of your network counts toward the width; the sources' units are not available at grading.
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
