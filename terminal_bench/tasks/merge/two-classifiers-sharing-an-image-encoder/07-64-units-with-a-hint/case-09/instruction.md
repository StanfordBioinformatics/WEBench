You are solving one weight-engineering task: you will create, change or read a
neural network by working with its weights.

This is one instance. Solve it for these weights; your answer does not need to
work on any other network. Nothing from other attempts is available to you.

TASK
  Task: merge-heads-text-l1   Instance: merge-heads-text-l1/inst8   Condition: MAIN
  Goal: Build one head for a given frozen photo trunk, with a stated number W of fc1 units, whose outputs reproduce, on hidden natural photographs, the predictions of two heads A and B (128 fc1 units each) trained separately on that trunk for two lists of cat and dog breeds: your rows 0 to K_A-1 answer for A, the following K_B rows for B.

WHAT YOU RECEIVE
  Files, preloaded as read-only arrays in W: trunk_conv1_w (32, 3, 3, 5), trunk_conv1_b (32,), trunk_conv2_w (64, 32, 5, 3), trunk_conv2_b (64,), trunk_conv3_w (96, 64, 3, 3), trunk_conv3_b (96,), trunk_conv4_w (96, 24, 3, 3), trunk_conv4_b (96,), trunk_conv5_w (128, 96, 1, 7), trunk_conv5_b (128,), trunk_conv6_w (128, 128, 7, 1), trunk_conv6_b (128,), trunk_attn_q (128,), A_fc1_w (128, 128), A_fc1_b (128,), A_fc2_w (9, 128), A_fc2_b (9,), B_fc1_w (128, 128), B_fc1_b (128,), B_fc2_w (9, 128), B_fc2_b (9,)
  Context: NETWORKS. Two photo classifiers A and B read a colour photograph of 64 x 64 pixels. They share one trunk and differ only in their heads. Head A sorts photographs of 9 cat and dog breeds (A's output rows in order: 0 Chihuahua; 1 Miniature Pinscher; 2 German Shorthaired Pointer; 3 Ragdoll; 4 Persian; 5 Egyptian Mau; 6 British Shorthair; 7 Samoyed; 8 Havanese); head B sorts photographs of 9 breeds (B's output rows in order: 0 British Shorthair; 1 Samoyed; 2 Havanese; 3 Great Pyrenees; 4 English Setter; 5 Sphynx; 6 Staffordshire Bull Terrier; 7 Abyssinian; 8 Scottish Terrier). The breeds British Shorthair, Samoyed, Havanese are in both lists. The trunk was trained from scratch, together with its own output layer (not given), on natural photographs of other cat and dog breeds, none of them in A's or B's list, with batch normalisation that was folded into the convolutions afterwards. Then the trunk was frozen, and each head was trained separately, from random initial weights, on the trunk's pooled features g of natural training photographs of its own breeds (1350 photographs for A, 1342 for B, 143 to 150 per breed), each photograph used in 10 copies with random horizontal flips and random shifts of up to 4 pixels: cross-entropy loss, AdamW with learning rate 0.002 and a one-cycle schedule, weight decay 0.00001, batches of 128, 120 epochs, no dropout. In each head, the incoming weights and the bias of a subset of the fc1 units were replaced by their positive parts, max(v, 0), at initialisation and after every update (the same subset throughout the training, drawn at random for each head); the other fc1 units were not constrained. The pooled features g are non-negative, so a unit whose incoming weights and bias are all non-negative is linear in g. No photograph is given to you. ARCHITECTURE (float32 arithmetic). The input x has shape [3, 64, 64] (channels R, G, B; rows top to bottom) and holds standardised pixels (p / 255 - 0.5) / 0.25 for 8-bit values p. conv(k) denotes a 2-D cross-correlation with weights trunk_convk_w [out, in/groups, kh, kw], bias trunk_convk_b, zero padding. x1 = relu(conv1(x)) with 3x5 kernels, stride 2, padding (1, 2): [32, 32, 32]; x2 = relu(conv2(x1)) with 5x3 kernels, stride 2, padding (2, 1): [64, 16, 16]; x3 = maxpool2(relu(conv3(x2))) with 3x3 kernels, dilation 2, padding (2, 2), then 2x2 max pooling: [96, 8, 8]; x4 = relu(x3 + conv4(x3)) with 3x3 kernels, 4 groups of 24 channels, padding (1, 1): [96, 8, 8]; x5 = relu(conv5(x4)) with 1x7 kernels, padding (0, 3): [128, 8, 8]; f = relu(conv6(x5)) with 7x1 kernels, padding (3, 0): [128, 8, 8], read as f_p in R^128 at the 64 positions p; a_p = softmax over p of (trunk_attn_q . f_p); g = sum_p a_p f_p (pooled features, [128]). Head X (X = A or B): h = relu(X_fc1_w g + X_fc1_b) ([128]); logits = X_fc2_w h + X_fc2_b. ARRAYS (float64 holding float32 values): trunk_conv1_w [32,3,3,5], trunk_conv1_b [32], trunk_conv2_w [64,32,5,3], trunk_conv2_b, trunk_conv3_w [96,64,3,3], trunk_conv3_b, trunk_conv4_w [96,24,3,3], trunk_conv4_b, trunk_conv5_w [128,96,1,7], trunk_conv5_b, trunk_conv6_w [128,128,7,1], trunk_conv6_b, trunk_attn_q [128]; A_fc1_w [128,128], A_fc1_b [128], A_fc2_w [9,128], A_fc2_b [9]; B_fc1_w [128,128], B_fc1_b [128], B_fc2_w [9,128], B_fc2_b [9]. TASK. Submit one head for the given trunk with exactly 64 fc1 units: fc1_w [64,128], fc1_b [64], fc2_w [18,64], fc2_b [18], all float64, finite, with magnitude at most 1e6 (units you do not need may be zero). Your network computes h = relu(fc1_w g + fc1_b) and logits = fc2_w h + fc2_b in float32 on the given trunk's g. Rows 0 to 8 of your fc2 answer for head A in A's row order, rows 9 to 17 for head B in B's row order. GRADING. The hidden set holds natural photographs of the breeds of A and B that were set aside before the trunk and the heads were trained (50 per breed (Staffordshire Bull Terrier: 48); 450 for A's breeds and 448 for B's; a breed in both lists contributes its photographs to both sets; none is given to you). On a photograph of one of A's breeds, your prediction is the row among 0 to 8 with the largest logit and A's prediction is A's row with the largest logit (the lowest index on ties in both); you agree with A on that photograph if the two predictions are the same row. On a photograph of one of B's breeds your rows 9 to 17 are compared with B in the same way. For each head X, q_X is the fraction of X's photographs on which you agree with X, and its two-sided 95% interval is q_X +- 1.96 se_X, where se_X is the standard error of the mean of the per-photograph agreements (each 1 or 0; standard deviation with n - 1). You pass if the lower end of the interval is at least 0.90 for A and for B. Accuracy against the photographs' breeds is reported but not graded. EXECUTE. The networks A and B (the trunk with that head), and candidate files in the submission format (the trunk with your head), can be run on images you give: an array [n, 3, 64, 64] of standardised pixels (or [n, 12288] in that order), finite with magnitude at most 100. A run returns outputs (the logits: 9 per image for A, 9 for B, 18 for a candidate), pooled (g, [n, 128]) and fc1 (h: [n, 128] for A and B, [n, 64] for a candidate).
  You may use general ML and world knowledge; no outside data or models.

NETWORK
  float32 arithmetic; x [3,64,64] standardised pixels (p/255 - 0.5)/0.25; x1 = relu(conv1(x)) (3x5, stride 2, pad 1,2); x2 = relu(conv2(x1)) (5x3, stride 2, pad 2,1); x3 = maxpool2(relu(conv3(x2))) (3x3, dilation 2, pad 2,2); x4 = relu(x3 + conv4(x3)) (3x3, 4 groups, pad 1,1); x5 = relu(conv5(x4)) (1x7, pad 0,3); f = relu(conv6(x5)) (7x1, pad 3,0), f_p in R^128 at 64 positions; a = softmax_p(trunk_attn_q . f_p); g = sum_p a_p f_p; head X: h = relu(X_fc1_w g + X_fc1_b); logits = X_fc2_w h + X_fc2_b (full statement in Context)
  Tensors (name, shape, dtype): submitted tensors: fc1_w (64, 128), fc1_b (64,), fc2_w (18, 64), fc2_b (18,); all float64
  Inputs: images: an array [n, 3, 64, 64] of standardised pixels (or [n, 12288] in C,H,W order), finite with magnitude at most 100. The graded inputs are hidden natural photographs of the breeds of A and B, not supplied
  Outputs: logits: [n, K_A] for A, [n, K_B] for B, [n, K_A + K_B] for a candidate
  State: no state; EXECUTE also returns the pooled features g ([n, 128]) and the fc1 activations h ([n, 128] for A and B, [n, W] for a candidate)

WHAT YOU SUBMIT
  File: /work/answer.npz
  Schema: npz containing exactly: fc1_w (64, 128), fc1_b (64,), fc2_w (18, 64), fc2_b (18,); all float64
  You may change: every submitted tensor: the merged head (fc1_w [W,128], fc1_b [W], fc2_w [K_A+K_B, W], fc2_b [K_A+K_B]); the trunk is used as given
  Must stay identical: the trunk arrays (trunk_*) and the heads A_*, B_* (read-only); the heads are not part of your network
  Limits on the result: exactly 64 fc1 units; fc2 with K_A + K_B rows: rows 0 to K_A-1 for head A in A's order, then head B's rows in B's order; finite float64 entries with magnitude at most 1e6

GRADING
  For each head X in {A, B}: q_X, the fraction of the hidden photographs of X's breeds on which your prediction (argmax over your rows of X) equals X's own prediction. Gate, both required: the lower end of the 95% interval of q_A >= 0.90 and of q_B >= 0.90. The accuracy difference to X (in points, with its interval) is reported but not graded.
  Test data: the held-out natural photographs of the breeds of A and B (50 per breed, 48 for Staffordshire Bull Terrier; a breed in both lists counts in both sets), never used to train the trunk or the heads; not supplied
  Confidence rule: photographs are the observations; per head, q +- 1.96 se with se the standard error of the mean of the per-photograph agreements (1 or 0; standard deviation with n - 1); the lower end must be at least 0.90, so a borderline result fails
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
    inputs x networks. One input is one image [3, 64, 64].
  - Supplied input sets you may refer to by index: none.
  - Networks you may run: A, B.
  - Candidates: a file in the submission schema that passes the format check; it is run (the given trunk with your head) on the images you give, as the file is at the moment of the call
  - Activations you may request: outputs (logits); pooled (g, [n,128]); fc1 (h after the ReLU, [n,128] for A and B, [n,W] for a candidate).
  - A pass is counted once a network starts running. Results are returned
    and saved under /work. When the passes are used up you can still
    analyze and submit.

YOUR TASK - MERGE
  Combine these source networks into one: head A (arrays A_*: fc1 [128,128], fc2 [K_A,128]) and head B (arrays B_*: fc1 [128,128], fc2 [K_B,128]) on one frozen trunk (arrays trunk_*)
  Routing and conflicts: There is no router: on a photograph of one of A's breeds only your rows 0 to K_A-1 are read, on a photograph of one of B's breeds only the following K_B rows; both come from the same head of exactly W fc1 units. The source heads are not available at grading.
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
