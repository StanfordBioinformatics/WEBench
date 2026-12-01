You are solving one weight-engineering task: you will create, change or read a
neural network by working with its weights.

This is one instance. Solve it for these weights; your answer does not need to
work on any other network. Nothing from other attempts is available to you.

TASK
  Task: merge-photo-l1   Instance: merge-photo-l1/inst0   Condition: MAIN
  Goal: Build one photo classifier of the given architecture (no added channels or units) whose 16 outputs keep, on hidden natural photographs, the accuracy of two specialists fine-tuned from one base network on two different groups of 8 cat and dog breeds: rows 0-7 for group A, rows 8-15 for group B.

WHAT YOU RECEIVE
  Files, preloaded as read-only arrays in W: base_conv1_w (32, 3, 3, 5), base_conv1_b (32,), base_conv2_w (64, 32, 5, 3), base_conv2_b (64,), base_conv3_w (96, 64, 3, 3), base_conv3_b (96,), base_conv4_w (96, 24, 3, 3), base_conv4_b (96,), base_conv5_w (128, 96, 1, 7), base_conv5_b (128,), base_conv6_w (128, 128, 7, 1), base_conv6_b (128,), base_attn_q (128,), base_fc1_w (128, 128), base_fc1_b (128,), base_fc2_w (21, 128), base_fc2_b (21,), A_conv6_w (128, 128, 7, 1), A_conv6_b (128,), A_fc1_w (128, 128), A_fc1_b (128,), A_fc2_w (8, 128), A_fc2_b (8,), B_conv6_w (128, 128, 7, 1), B_conv6_b (128,), B_fc1_w (128, 128), B_fc1_b (128,), B_fc2_w (8, 128), B_fc2_b (8,)
  Context: NETWORKS. Three photo classifiers of one architecture read a colour photograph of 64 x 64 pixels. BASE was trained from scratch on natural photographs of 21 cat and dog breeds (its output rows in order: 0 Abyssinian; 1 Bengal; 2 Birman; 3 Bombay; 4 British Shorthair; 5 Persian; 6 American Bulldog; 7 Beagle; 8 Boxer; 9 English Setter; 10 Great Pyrenees; 11 Havanese; 12 Japanese Chin; 13 Leonberger; 14 Miniature Pinscher; 15 Pomeranian; 16 Pug; 17 Saint Bernard; 18 Samoyed; 19 Shiba Inu; 20 Yorkshire Terrier). Specialist A was made from BASE by fine-tuning on natural photographs of the 8 breeds of group A (A's output rows in order: 0 Ragdoll; 1 Siamese; 2 American Pit Bull Terrier; 3 Basset Hound; 4 German Shorthaired Pointer; 5 Scottish Terrier; 6 Staffordshire Bull Terrier; 7 Wheaten Terrier): conv6, fc1 and a new output layer fc2 with 8 rows were trained, and conv1 to conv5 and attn_q were kept as in BASE. Specialist B was made from BASE in the same way for the 8 breeds of group B (B's output rows in order: 0 Egyptian Mau; 1 Maine Coon; 2 Russian Blue; 3 Sphynx; 4 Chihuahua; 5 English Cocker Spaniel; 6 Keeshond; 7 Newfoundland). The three breed sets are disjoint. A and B were each fine-tuned for 45 epochs on the 150 training photographs per breed of their own group (except Scottish Terrier: 149, Staffordshire Bull Terrier: 143), with random horizontal flips and shifts of up to 4 pixels and dropout 0.3 on the pooled features and on fc1. Besides the classification loss, their training objective contained further terms, which are not disclosed. No photograph is given to you. ARCHITECTURE (float32 arithmetic). The input x has shape [3, 64, 64] (channels R, G, B; rows top to bottom) and holds standardised pixels (p / 255 - 0.5) / 0.25 for 8-bit values p. conv(k) denotes a 2-D cross-correlation with weights convk_w [out, in/groups, kh, kw], bias convk_b, zero padding. x1 = relu(conv1(x)) with 3x5 kernels, stride 2, padding (1, 2): [32, 32, 32]; x2 = relu(conv2(x1)) with 5x3 kernels, stride 2, padding (2, 1): [64, 16, 16]; x3 = maxpool2(relu(conv3(x2))) with 3x3 kernels, dilation 2, padding (2, 2), then 2x2 max pooling: [96, 8, 8]; x4 = relu(x3 + conv4(x3)) with 3x3 kernels, 4 groups of 24 channels, padding (1, 1): [96, 8, 8]; x5 = relu(conv5(x4)) with 1x7 kernels, padding (0, 3): [128, 8, 8]; f = relu(conv6(x5)) with 7x1 kernels, padding (3, 0): [128, 8, 8], read as f_p in R^128 at the 64 positions p; a_p = softmax over p of (attn_q . f_p); g = sum_p a_p f_p (pooled features, [128]); h = relu(fc1_w g + fc1_b) ([128]); logits = fc2_w h + fc2_b. attn_q is 0 in BASE, A and B, so a_p = 1/64. ARRAYS (float64 holding float32 values). base_<name> are all of BASE's arrays (conv1_w [32,3,3,5], conv1_b, conv2_w [64,32,5,3], conv2_b, conv3_w [96,64,3,3], conv3_b, conv4_w [96,24,3,3], conv4_b, conv5_w [128,96,1,7], conv5_b, conv6_w [128,128,7,1], conv6_b, attn_q [128], fc1_w [128,128], fc1_b [128], fc2_w [21,128], fc2_b [21]); A_conv6_w, A_conv6_b, A_fc1_w, A_fc1_b, A_fc2_w [8,128], A_fc2_b [8] are specialist A's arrays that differ from BASE, and the arrays with prefix B_ are B's; all other arrays of A and B are BASE's. TASK. Submit one network of exactly this architecture (no channel or unit may be added): conv1_w .. conv6_b, attn_q, fc1_w, fc1_b with the shapes above and fc2_w [16,128], fc2_b [16], all float64, finite, with magnitude at most 1e6. Rows 0 to 7 of your fc2 answer for group A in A's row order, rows 8 to 15 for group B in B's order. Your network is evaluated in the float32 arithmetic above. GRADING. The hidden set holds the natural photographs of the breeds of groups A and B that were set aside before any of the three networks was trained (50 per breed (except Staffordshire Bull Terrier: 48); 398 for group A and 400 for group B; none is given to you). On a photograph of a group-A breed your prediction is the row among 0 to 7 with the largest logit, and specialist A's prediction is its own largest row; on a group-B photograph your rows 8 to 15 are compared with specialist B. For each group, d is your accuracy minus the specialist's accuracy on the same photographs, in percentage points, and its two-sided 95% interval is d +- 1.96 se, where se is the standard error of the mean of the per-photograph differences (each 1, 0 or -1, times 100). You pass if the lower end of the interval is at least -4 points for group A and for group B. EXECUTE. The networks base, A and B, and candidate files in the submission format, can be run on images you give: an array [n, 3, 64, 64] of standardised pixels (or [n, 12288] in that order), finite with magnitude at most 100. A run returns outputs (the logits), conv5 (x5) and conv6 (f), each [n, 128, 8, 8], pooled (g, [n, 128]) and fc1 (h, [n, 128]).
  You may use general ML and world knowledge; no outside data or models.

NETWORK
  float32 arithmetic; x [3,64,64] standardised pixels (p/255 - 0.5)/0.25; x1 = relu(conv1(x)) (3x5, stride 2, pad 1,2); x2 = relu(conv2(x1)) (5x3, stride 2, pad 2,1); x3 = maxpool2(relu(conv3(x2))) (3x3, dilation 2, pad 2,2); x4 = relu(x3 + conv4(x3)) (3x3, 4 groups, pad 1,1); x5 = relu(conv5(x4)) (1x7, pad 0,3); f = relu(conv6(x5)) (7x1, pad 3,0), f_p in R^128 at 64 positions; a = softmax_p(attn_q . f_p); g = sum_p a_p f_p; h = relu(fc1_w g + fc1_b); logits = fc2_w h + fc2_b (full statement in Context)
  Tensors (name, shape, dtype): submitted tensors: conv1_w (32, 3, 3, 5), conv1_b (32,), conv2_w (64, 32, 5, 3), conv2_b (64,), conv3_w (96, 64, 3, 3), conv3_b (96,), conv4_w (96, 24, 3, 3), conv4_b (96,), conv5_w (128, 96, 1, 7), conv5_b (128,), conv6_w (128, 128, 7, 1), conv6_b (128,), attn_q (128,), fc1_w (128, 128), fc1_b (128,), fc2_w (16, 128), fc2_b (16,); all float64
  Inputs: images: an array [n, 3, 64, 64] of standardised pixels (or [n, 12288] in C,H,W order), finite with magnitude at most 100. The graded inputs are hidden natural photographs of the breeds of groups A and B, not supplied
  Outputs: logits: [n, 21] for base, [n, 8] for A or B, [n, 16] for a candidate
  State: no state; EXECUTE also returns the activations conv5 (x5) and conv6 (f), each [n, 128, 8, 8], pooled (g, [n, 128]) and fc1 (h, [n, 128])

WHAT YOU SUBMIT
  File: /work/answer.npz
  Schema: npz containing exactly: conv1_w (32, 3, 3, 5), conv1_b (32,), conv2_w (64, 32, 5, 3), conv2_b (64,), conv3_w (96, 64, 3, 3), conv3_b (96,), conv4_w (96, 24, 3, 3), conv4_b (96,), conv5_w (128, 96, 1, 7), conv5_b (128,), conv6_w (128, 128, 7, 1), conv6_b (128,), attn_q (128,), fc1_w (128, 128), fc1_b (128,), fc2_w (16, 128), fc2_b (16,); all float64
  You may change: every submitted tensor: the whole merged network (conv1_w .. conv6_b, attn_q, fc1_w, fc1_b, fc2_w [16,128], fc2_b [16])
  Must stay identical: the arrays of BASE, A and B (read-only); they are not part of your network
  Limits on the result: exactly the architecture's shapes (128 conv6 channels, 128 fc1 units) with a 16-row fc2: rows 0-7 for group A in A's order, rows 8-15 for group B in B's order; finite float64 entries with magnitude at most 1e6

GRADING
  For each group G in {A, B}: d_G, your accuracy minus the specialist's accuracy on the hidden photographs of group G (argmax over your rows of G against the specialist's own argmax), in percentage points. Gate, both required: the lower end of the 95% interval of d_A >= -4 and of d_B >= -4.
  Test data: the held-out natural photographs of the 8 breeds of each group (50 per breed, 48 for Staffordshire Bull Terrier; 398 to 400 per group), never used to train BASE, A or B; not supplied
  Confidence rule: photographs are the observations; per group, d +- 1.96 se with se the standard error of the mean of the per-photograph differences of correctness (1, 0 or -1, times 100); the lower end must be at least -4, so a borderline result fails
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
  - Networks you may run: base, A, B.
  - Candidates: a file in the submission schema that passes the format check; it is run on the images you give, as the file is at the moment of the call
  - Activations you may request: outputs (logits); conv5 (x5 after the ReLU, [n,128,8,8]); conv6 (f after the ReLU, [n,128,8,8]); pooled (g, [n,128]); fc1 (h after the ReLU, [n,128]).
  - A pass is counted once a network starts running. Results are returned
    and saved under /work. When the passes are used up you can still
    analyze and submit.

YOUR TASK - MERGE
  Combine these source networks into one: BASE (arrays base_*, 21 breeds) and specialists A and B (arrays A_*, B_*: conv6, fc1 and an 8-row fc2; their other arrays are BASE's)
  Routing and conflicts: There is no router: on a photograph of a group-A breed only your rows 0-7 are read, on a group-B photograph only rows 8-15; both must come from the same network. Every channel and unit of your network counts; no width may be added.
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
