You are solving one weight-engineering task: you will create, change or read a
neural network by working with its weights.

This is one instance. Solve it for these weights; your answer does not need to
work on any other network. Nothing from other attempts is available to you.

TASK
  Task: convert-photo-rows-l2   Instance: convert-photo-rows-l2/inst0   Condition: MAIN
  Goal: Rewrite the first layer of a trained photo classifier for 1x5 kernels (the given layer has 3x5 kernels) so that the network, with every other layer unchanged, keeps its top-1 predictions on hidden natural photographs.

WHAT YOU RECEIVE
  Files, preloaded as read-only arrays in W: conv1_w (32, 3, 3, 5), conv1_b (32,), conv2_w (64, 32, 5, 3), conv2_b (64,), conv3_w (96, 64, 3, 3), conv3_b (96,), conv4_w (96, 24, 3, 3), conv4_b (96,), conv5_w (128, 96, 1, 7), conv5_b (128,), conv6_w (128, 128, 7, 1), conv6_b (128,), attn_q (128,), fc1_w (128, 128), fc1_b (128,), fc2_w (20, 128), fc2_b (20,)
  Context: The full task statement is under YOUR TASK.
  You may use general ML and world knowledge; no outside data or models.

NETWORK
  float32 arithmetic; x [3,64,64] standardised pixels (p/255 - 0.5)/0.25; x1 = relu(conv1(x)) (given: 3x5 kernels, stride 2, padding (1,2); target: 1x5 kernels, stride 2, padding (0,2), the same output grid and kernel centres); x2 = relu(conv2(x1)) (5x3, stride 2, pad 2,1); x3 = maxpool2(relu(conv3(x2))) (3x3, dilation 2, pad 2,2); x4 = relu(x3 + conv4(x3)) (3x3, 4 groups, pad 1,1); x5 = relu(conv5(x4)) (1x7, pad 0,3); f = relu(conv6(x5)) (7x1, pad 3,0), f_p in R^128 at 64 positions; a = softmax_p(attn_q . f_p); g = sum_p a_p f_p; h = relu(fc1_w g + fc1_b); logits = fc2_w h + fc2_b (20 breeds; full statement in Target form)
  Tensors (name, shape, dtype): submitted tensors: conv1_w (32, 3, 1, 5), conv1_b (32,); all float64
  Inputs: images: an array [n, 3, 64, 64] of standardised pixels (or [n, 12288] in C,H,W order), finite with magnitude at most 100. The graded inputs are hidden natural photographs, not supplied
  Outputs: 'outputs': the 20 logits for each image, an array [n, 20]
  State: none; each image is processed independently; EXECUTE returns the logits only

WHAT YOU SUBMIT
  File: /work/answer.npz
  Schema: npz containing exactly: conv1_w (32, 3, 1, 5), conv1_b (32,); all float64
  You may change: the target first layer: conv1_w [32,3,1,5] and conv1_b [32]
  Must stay identical: every other layer of the given network (conv2 .. conv6, attn_q, fc1, fc2), used unchanged, and the geometry of the target first layer (1x5 kernels, stride 2, padding (0,2))
  Limits on the result: conv1_w [32,3,1,5], conv1_b [32]; finite float64 entries with magnitude at most 1e6

GRADING
  On the hidden photographs, k = the number on which your network's top-1 class equals the given network's, out of n = 1,848; p = k / n. Gate: the Wilson 95% lower bound (p + z^2/(2n) - z sqrt(p(1-p)/n + z^2/(4n^2))) / (1 + z^2/n), z = 1.96, must be at least the gate stated in the task. Reported with it: the agreement on the 20 trained breeds and on the 17 others, per-breed agreement, both networks' accuracy on the trained breeds and the paired accuracy difference.
  Test data: a fixed hidden set of 1,848 natural photographs of 37 cat and dog breeds (the 20 trained breeds and 17 others; 50 per breed, 48 for one), none used to train the network; not supplied; the same set at every level and for every instance
  Confidence rule: the gate is judged on the Wilson 95% lower bound of the agreement, so a borderline result fails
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
    inputs x networks. One input is one image [3, 64, 64] through one network.
  - Supplied input sets you may refer to by index: none.
  - Networks you may run: source.
  - Candidates: a file in the submission schema that passes the format check; it is run (the given network with your first layer) on the images you give, as the file is at the moment of the call
  - Activations you may request: none: a run returns outputs (the logits) only.
  - A pass is counted once a network starts running. Results are returned
    and saved under /work. When the passes are used up you can still
    analyze and submit.

YOUR TASK - CONVERT
  Express the source network in this form: NETWORK. A photo classifier reads a colour photograph of 64 x 64 pixels and outputs 20 logits, one per cat or dog breed (rows in order: 0 Bengal; 1 Birman; 2 British Shorthair; 3 Egyptian Mau; 4 Persian; 5 Russian Blue; 6 Sphynx; 7 American Pit Bull Terrier; 8 Boxer; 9 English Cocker Spaniel; 10 German Shorthaired Pointer; 11 Japanese Chin; 12 Pomeranian; 13 Pug; 14 Saint Bernard; 15 Samoyed; 16 Scottish Terrier; 17 Staffordshire Bull Terrier; 18 Wheaten Terrier; 19 Yorkshire Terrier). It was trained from scratch on natural photographs of these 20 breeds (150 photographs per breed (Scottish Terrier: 149, Staffordshire Bull Terrier: 143)) for 30 epochs with AdamW, random horizontal flips and shifts of up to 4 pixels, and dropout 0.3 on the pooled features and on fc1; it had batch normalisation after every convolution, which was folded into the convolutions' weights and biases after training. No photograph is given to you. ARCHITECTURE (float32 arithmetic). The input x has shape [3, 64, 64] (channels R, G, B; rows top to bottom; columns left to right) and holds standardised pixels (p / 255 - 0.5) / 0.25 for 8-bit values p. conv(k) denotes a 2-D cross-correlation with weights convk_w [out, in/groups, kh, kw], bias convk_b and zero padding: y[o, i, j] = convk_b[o] + sum over c, u, v of convk_w[o, c, u, v] x[c, s i + d u - ph, s j + d v - pw] with stride s, dilation d, padding (ph, pw) and x read as 0 outside the image. x1 = relu(conv1(x)) with 3x5 kernels, stride 2, padding (1, 2): [32, 32, 32]; x2 = relu(conv2(x1)) with 5x3 kernels, stride 2, padding (2, 1): [64, 16, 16]; x3 = maxpool2(relu(conv3(x2))) with 3x3 kernels, dilation 2, padding (2, 2), then 2x2 max pooling: [96, 8, 8]; x4 = relu(x3 + conv4(x3)) with 3x3 kernels, 4 groups of 24 channels, padding (1, 1): [96, 8, 8]; x5 = relu(conv5(x4)) with 1x7 kernels, padding (0, 3): [128, 8, 8]; f = relu(conv6(x5)) with 7x1 kernels, padding (3, 0): [128, 8, 8], read as f_p in R^128 at the 64 positions p; a_p = softmax over p of (attn_q . f_p); g = sum_p a_p f_p ([128]); h = relu(fc1_w g + fc1_b) ([128]); logits = fc2_w h + fc2_b ([20]). ARRAYS (float64 holding float32 values): conv1_w [32,3,3,5], conv1_b [32], conv2_w [64,32,5,3], conv2_b [64], conv3_w [96,64,3,3], conv3_b [96], conv4_w [96,24,3,3], conv4_b [96], conv5_w [128,96,1,7], conv5_b [128], conv6_w [128,128,7,1], conv6_b [128], attn_q [128], fc1_w [128,128], fc1_b [128], fc2_w [20,128], fc2_b [20]. TASK. Convert the network to the target architecture, which differs from it only in the first layer: x1 = relu(conv1'(x)) with 1x5 kernels, stride 2, padding (0, 2), so that x1 keeps the shape [32, 32, 32] and the kernel of output position (i, j) is centred on input pixel (2 i, 2 j) as before; every other layer is the given one, unchanged. Submit the new first layer: conv1_w [32,3,1,5] and conv1_b [32], float64, finite, with magnitude at most 1e6. Your network is evaluated in the float32 arithmetic above. GRADING. The hidden set holds 1848 natural photographs of 37 cat and dog breeds (the 20 above and 17 others; 50 per breed, 48 for one breed), none of which was used to train the network; none is given to you. On each photograph your network's prediction is the row with the largest logit, and so is the given network's. With k photographs on which the two predictions are equal out of n = 1848, p = k / n and z = 1.96, the Wilson lower bound is (p + z^2 / (2 n) - z sqrt(p (1 - p) / n + z^2 / (4 n^2))) / (1 + z^2 / n). You pass if it is at least 0.65. EXECUTE. The given network (source) and candidate files in the submission format can be run on images you give: an array [n, 3, 64, 64] of standardised pixels (or [n, 12288] in that order), finite with magnitude at most 100. A run returns outputs (the 20 logits) only.
  It must match the source: top-1 agreement with the given network on the 1,848 hidden photographs, Wilson 95% lower bound at least the gate stated in the task; the full rule is in the text above.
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
