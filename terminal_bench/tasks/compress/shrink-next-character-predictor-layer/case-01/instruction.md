You are solving one weight-engineering task: you will create, change or read a
neural network by working with its weights.

This is one instance. Solve it for these weights; your answer does not need to
work on any other network. Nothing from other attempts is available to you.

TASK
  Task: hunt-lowrank-charlm-mlp   Instance: hunt-lowrank-charlm-mlp/primary   Condition: MAIN
  Goal: Replace the block-0 MLP up-projection of a small character language model by a rank-20 product plus a new bias so that its next-character predictions stay the same.

WHAT YOU RECEIVE
  Files, preloaded as read-only arrays in W: tok_emb (65, 128), pos_emb (128, 128), lnf_g (128,), lnf_b (128,), head_w (128, 65), head_b (65,), l0_ln1_g (128,), l0_ln1_b (128,), l0_attn_qkv_w (128, 384), l0_attn_qkv_b (384,), l0_attn_proj_w (128, 128), l0_attn_proj_b (128,), l0_ln2_g (128,), l0_ln2_b (128,), l0_mlp_in_w (128, 512), l0_mlp_in_b (512,), l0_mlp_out_w (512, 128), l0_mlp_out_b (128,), l1_ln1_g (128,), l1_ln1_b (128,), l1_attn_qkv_w (128, 384), l1_attn_qkv_b (384,), l1_attn_proj_w (128, 128), l1_attn_proj_b (128,), l1_ln2_g (128,), l1_ln2_b (128,), l1_mlp_in_w (128, 512), l1_mlp_in_b (512,), l1_mlp_out_w (512, 128), l1_mlp_out_b (128,)
  Context: A GPT-style character language model `source` (429,889 parameters: 2 pre-LayerNorm transformer blocks, d_model 128, 4 heads, d_ff 512, context 128, learned positional embeddings, GELU MLP) was trained by next-character cross-entropy on the first 90% of the tiny-Shakespeare corpus (Karpathy char-rnn input.txt, 1,115,394 characters). TASK (rank-budgeted compression): replace the MLP up-projection of block 0 (l0_mlp_in_w, 128x512, full rank 128) by a rank-20 product A @ B and choose a new up-projection bias b_in, keeping EVERYTHING else frozen, so that the candidate network still behaves like the source. Submit exactly A (128x20), B (20x512) and b_in (512) - 13,312 free numbers. GRADING: on 256 held-out 128-character windows from the LAST 10% of the corpus (never supplied), all 32,768 positions, the candidate's next-character prediction is compared with the source's: (1) top-1 agreement (argmax candidate == argmax source) must be >= 0.835, and (2) the mean KL(source softmax || candidate softmax) must be <= 0.100 nats. 95% CIs are cluster-robust over windows; a CI straddling a gate is 'borderline' (not a pass). For scale: two independently trained source models agree only ~0.788 (KL ~0.187), so the gates demand that the candidate be closer to the source than another trained model is. EXECUTE returns the next-character logits at the LAST position of each input sequence for the source or for your candidate. Vocabulary (token id = position in this string, JSON-escaped): "\n !$&',-.3:;?ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz".
  You may use general ML and world knowledge; no outside data or models.

NETWORK
  convention: row vectors: y = x @ W + b; arrays named l{0,1}_* belong to block 0 / block 1
  tokens: character-level, vocabulary = the 65 distinct characters of the corpus sorted by Unicode code point; token id = index in that list (given below as 'vocabulary')
  embedding: x_0[t] = tok_emb[id_t] + pos_emb[t], t = 0..n-1 (n <= 128)
  block_l: x = x + attn_l(LN(x; ln1_g, ln1_b)); x = x + mlp_l(LN(x; ln2_g, ln2_b))
  layer_norm: LN(x; g, b) = (x - mean(x)) / sqrt(var(x) + 1e-5) * g + b over the 128 features (biased var)
  attention: qkv = h @ attn_qkv_w + attn_qkv_b, split into q,k,v = columns [0:128],[128:256],[256:384]; 4 heads, head j uses feature columns [32j:32j+32]; scores = q_j k_j^T / sqrt(32) with causal mask (position t attends to 0..t); softmax over keys; heads concatenated; output @ attn_proj_w + attn_proj_b
  mlp: mlp_l(h) = gelu(h @ mlp_in_w + mlp_in_b) @ mlp_out_w + mlp_out_b, with the tanh form gelu(u) = 0.5*u*(1+tanh(0.7978845608028654*(u+0.044715*u^3)))
  head: logits = LN(x_final; lnf_g, lnf_b) @ head_w + head_b (next-character logits)
  candidate: identical to source except block 0's up-projection: l0_mlp_in_w is replaced by A @ B (A 128x20, B 20x512, so rank <= 20) and l0_mlp_in_b by b_in; every other array is the source's, frozen (the grader assembles the candidate; you cannot change other arrays)
  Tensors (name, shape, dtype): submitted tensors: A (128, 20), B (20, 512), b_in (512,); all float64
  Inputs: a string of 1 to 128 characters, every character from the model's 65-character vocabulary (listed in the context)
  Outputs: the 65 next-character logits at the last position of the input string
  State: none; each input string is processed independently

WHAT YOU SUBMIT
  File: /work/answer.npz
  Schema: npz containing exactly: A (128, 20), B (20, 512), b_in (512,); all float64
  You may change: A, B and b_in (the replacement of l0_mlp_in_w and l0_mlp_in_b)
  Must stay identical: every other array
  Limits on the result: A (128, 20), B (20, 512), b_in (512,); 13,312 numbers

GRADING
  Gates on all 32,768 positions of 256 held-out 128-character windows: (1) the top-1 agreement of your network's next-character prediction with the source's is at least 0.835; (2) the mean KL(source softmax || your softmax) is at most 0.1 nats.
  Test data: 256 held-out 128-character windows from the last 10% of the corpus, never supplied
  Confidence rule: the cluster-robust 95% intervals over windows, as the grader computes them, must lie entirely on the passing side of each gate; a borderline result fails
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
    inputs x networks. One input is one string of 1 to 128 characters.
  - Supplied input sets you may refer to by index: practice: 1000 inputs addressed by index (see the task statement).
  - Networks you may run: source.
  - Candidates: a file in the submission schema; it is run as the source network with A B and b_in in place of block 0's up-projection, as the file is at the moment of the call
  - Activations you may request: none; EXECUTE returns the 65 next-character logits at the last position only.
  - A pass is counted once a network starts running. Results are returned
    and saved under /work. When the passes are used up you can still
    analyze and submit.

YOUR TASK - COMPRESS
  Produce a network that meets the quality gate within this resource limit:
    rank of the replacement A B of l0_mlp_in_w <= 20
  How the resource is counted: A is 128x20 and B is 20x512, so the product has rank at most 20; the bias b_in is free; nothing else may change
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
