You are solving one weight-engineering task: you will create, change or read a
neural network by working with its weights.

This is one instance. Solve it for these weights; your answer does not need to
work on any other network. Nothing from other attempts is available to you.

TASK
  Task: convert-recurrent-horizon-l4   Instance: convert-recurrent-horizon-l4/inst7   Condition: MAIN
  Goal: Write a GRU with the stated number of hidden units whose four outputs reproduce the outputs of a given hand-built recurrent ReLU network to within 1e-4 at every step of sequences of the stated length.

WHAT YOU RECEIVE
  Files, preloaded as read-only arrays in W: W (40, 40), U (40, 3), b (40,), V (4, 40), c (4,)
  Context: The full task statement is under YOUR TASK.
  You may use general ML and world knowledge; no outside data or models.

NETWORK
  source: h_t = relu(W h_(t-1) + U x_t + b), y_t = V h_t + c, h_0 = 0, relu(u) = max(u, 0) on each unit; W [n, n], U [n, 3], b [n], V [4, n], c [4]. Your network, a GRU with H units (PyTorch layout: rows r, z, n; float64): r_t = sig(W_ir x_t + b_ir + W_hr h_(t-1) + b_hr); z_t = sig(W_iz x_t + b_iz + W_hz h_(t-1) + b_hz); n_t = tanh(W_in x_t + b_in + r_t * (W_hn h_(t-1) + b_hn)); h_t = (1 - z_t) * n_t + z_t * h_(t-1); yhat_t = V h_t + c; h_0 = 0; sig(u) = (1 + tanh(u/2))/2
  Tensors (name, shape, dtype): submitted tensors: W_ih (123, 3), W_hh (123, 41), b_ih (123,), b_hh (123,), V (4, 41), c (4,); all float64
  Inputs: input sequences: an array [k, T, 3] of k sequences of T steps (1 <= T <= 4096, all of one length) with x[0] and x[1] each -1 or +1 and x[2] in [-1, 1] at every step; every network starts each sequence from h_0 = 0. The graded sequences follow the input law stated in the task
  Outputs: outputs y_1 .. y_T: an array [k, T, 4]
  State: the hidden state h_t (n units for the source, H for your GRU), reset to h_0 = 0 at the start of every sequence; EXECUTE can return h_t, and for a candidate GRU also the gate values z_t, r_t, n_t, for t = 1 .. T

WHAT YOU SUBMIT
  File: /work/answer.npz
  Schema: npz containing exactly: W_ih (123, 3), W_hh (123, 41), b_ih (123,), b_hh (123,), V (4, 41), c (4,); all float64
  You may change: every submitted tensor: the whole GRU
  Must stay identical: the source arrays (read-only); they are not part of your network
  Limits on the result: exactly 41 hidden units (W_hh has 41 columns), 3 inputs and 4 outputs; finite entries with magnitude at most 2^20 = 1,048,576

GRADING
  One gate: the largest absolute difference |yhat_t[j] - y_t[j]| over the 16 hidden sequences, every step t = 1 .. T of the stated horizon and the 4 outputs j must not exceed 1e-4. Reported with it: the maxima per output, per sequence and per prefix (2^8, 2^12, 2^16, 2^20 steps), the first step that exceeds the gate, the number of such steps and the RMS error.
  Test data: 16 hidden sequences of T steps, T being the horizon stated in the task (256, 4,096, 65,536 or 1,048,576 by level), independent draws from the public input law; the same 16 sequences at every level, cut to T steps; not supplied
  Confidence rule: none: an exact check of every step of a fixed, declared set of 16 hidden sequences (E5); a pass is a claim about that set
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
    inputs x networks. One input is one whole sequence of up to 4,096 steps through one network.
  - Supplied input sets you may refer to by index: none.
  - Networks you may run: source.
  - Candidates: a file in the submission schema that passes the format check; it is run on the sequences you give, as the file is at the moment of the call
  - Activations you may request: outputs; state (h_t); for a candidate GRU also update_gate (z_t), reset_gate (r_t) and new_gate (n_t); each an array [k, T, units] for t = 1 .. T.
  - A pass is counted once a network starts running. Results are returned
    and saved under /work. When the passes are used up you can still
    analyze and submit.

YOUR TASK - CONVERT
  Express the source network in this form: SOURCE. A recurrent ReLU network reads a sequence of inputs x_1, ..., x_T, each with 3 channels. Its arrays (float64) are W [40,40], U [40,3], b [40], V [4,40] and c [4]. With h_0 = 0 and for t = 1, ..., T: h_t = relu(W h_{t-1} + U x_t + b) and y_t = V h_t + c, where relu(u) = max(u, 0) on each unit. HOW IT WAS MADE. The network was written by hand. It holds a finite automaton driven by the signs x_t[0] and x_t[1], two cascaded counters driven by the automaton, and a delay line on the analogue channel x_t[2] with a gated read-out and three sample-and-hold registers (one loaded once, at the second step, with the first input's x[2]; two loaded by the counters); each of the 4 outputs is a constant plus a fixed linear combination of these parts. Its hidden units were then put in a random order and each was rescaled by a power of two; neither step changes the function of a ReLU network. INPUTS. Every input has x[0] and x[1] in {-1, +1} and x[2] in [-1, 1]; EXECUTE accepts any such sequence of 1 to 4096 steps. The graded sequences follow this law: at every step, x[0] and x[1] are independent fair signs (each -1 or +1 with probability 1/2) and x[2] is uniform on the 128 odd multiples of 1/128 in (-1, 1) (that is, (2k - 127)/128 for k = 0, ..., 127), independently of each other, of the other steps and of the other sequences. TASK. Write a GRU with exactly H = 41 hidden units, 3 inputs and 4 linear outputs whose outputs reproduce the source's outputs y_t at every step t = 1, ..., T = 1048576. Convention (float64, PyTorch layout): arrays W_ih [123,3], W_hh [123,41], b_ih [123], b_hh [123], V [4,41], c [4]; rows 0..H-1 of W_ih, W_hh, b_ih and b_hh belong to the reset gate r, rows H..2H-1 to the update gate z and rows 2H..3H-1 to the candidate n (W_ir, b_ir, W_hr, b_hr denote the r rows, and likewise for z and n). With h_0 = 0 and for t = 1, ..., T: r_t = sig(W_ir x_t + b_ir + W_hr h_{t-1} + b_hr); z_t = sig(W_iz x_t + b_iz + W_hz h_{t-1} + b_hz); n_t = tanh(W_in x_t + b_in + r_t * (W_hn h_{t-1} + b_hn)); h_t = (1 - z_t) * n_t + z_t * h_{t-1}; yhat_t = V h_t + c; here * is the elementwise product and sig(u) = (1 + tanh(u/2))/2, all evaluated in float64. Every entry must be finite with magnitude at most 2^20 = 1,048,576. GRADING. 16 hidden sequences of T = 1048576 steps, independent draws from the law above (not given to you), are run through the source and through your GRU, both from the zero state. Your GRU passes if |yhat_t[j] - y_t[j]| <= 1e-4 for every one of the 16 sequences, every step t = 1, ..., 1048576 and every output j = 0, 1, 2, 3; outputs that are not finite fail. There is no other condition.
  It must match the source: |yhat_t[j] - y_t[j]| <= 1e-4 for every one of the 16 hidden sequences, every step t = 1 .. T of the stated horizon and every output j; the full rule is in the text above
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
