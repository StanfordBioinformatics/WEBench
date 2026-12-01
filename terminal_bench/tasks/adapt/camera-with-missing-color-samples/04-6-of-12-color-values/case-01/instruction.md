You are solving one weight-engineering task: you will create, change or read a
neural network by working with its weights.

This is one instance. Solve it for these weights; your answer does not need to
work on any other network. Nothing from other attempts is available to you.

TASK
  Task: adapt-mosaic-l4   Instance: adapt-mosaic-l4/inst0   Condition: MAIN
  Goal: Give a network of the source's architecture that, run on a new colour-filter-mosaic camera's image of a photograph, predicts the class that a 12-breed photo classifier predicts on the photograph itself.

WHAT YOU RECEIVE
  Files, preloaded as read-only arrays in W: conv1_w (96, 3, 2, 2), bn1_g (96,), bn1_b (96,), bn1_mean (96,), bn1_var (96,), conv2_w (64, 96, 5, 3), bn2_g (64,), bn2_b (64,), bn2_mean (64,), bn2_var (64,), conv3_w (96, 64, 3, 3), bn3_g (96,), bn3_b (96,), bn3_mean (96,), bn3_var (96,), conv4_w (96, 24, 3, 3), bn4_g (96,), bn4_b (96,), bn4_mean (96,), bn4_var (96,), conv5_w (128, 96, 1, 7), bn5_g (128,), bn5_b (128,), bn5_mean (128,), bn5_var (128,), conv6_w (128, 128, 7, 1), bn6_g (128,), bn6_b (128,), bn6_mean (128,), bn6_var (128,), attn_q (128,), fc1_w (128, 128), fc1_b (128,), fc2_w (12, 128), fc2_b (12,), cam_resp (2, 2, 3, 3)
  Context: SOURCE NETWORK. A classifier of natural 64x64 photographs of 12 breeds; classes 0 to 11 in this order: Abyssinian, Basset Hound, Bombay, Boxer, British Shorthair, Keeshond, Persian, Pug, Saint Bernard, Samoyed, Siamese, Sphynx. It has 390,668 parameters and was trained from scratch on photographs of these breeds (130 per breed, 1,560 in all, true labels, 30 epochs, AdamW, dropout, flip and shift augmentation; initial weights and every random choice came from operating-system entropy that was not stored). Input: an image v with values in [0, 1] as a channel-first RGB array [3,64,64] (for a photograph v = pixel/255), standardised as x = (v - 0.5)/0.25 and flattened in C,H,W order (12,288 numbers). Layers (convolutions are cross-correlations without bias, weights [out, in/groups, kh, kw], zero padding): conv1 3->96 kernel 2x2 stride 2 no padding, bn1, relu -> [96,32,32]; conv2 96->64 kernel 5x3 stride 2 padding (2,1), bn2, relu -> [64,16,16]; conv3 64->96 kernel 3x3 dilation 2 padding 2, bn3, relu, then 2x2 max-pool -> [96,8,8]; conv4 96->96 kernel 3x3 padding 1 with 4 groups (weight [96,24,3,3]) used as a residual block t -> relu(t + bn4(conv4(t))); conv5 96->128 kernel 1x7 padding (0,3), bn5, relu; conv6 128->128 kernel 7x1 padding (3,0), bn6, relu -> f [128,8,8]; attention pooling over the 64 positions q: a = softmax_q(attn_q . f_q), g = sum_q a_q f_q [128]; h = relu(fc1_w g + fc1_b); logits = fc2_w h + fc2_b [12]; the predicted class is the argmax of the logits. Batch normalisation bnK (K = 1..6, after convK) is applied in inference form to every position: bnK(t)[o] = bnK_g[o] (t[o] - bnK_mean[o]) / sqrt(bnK_var[o] + 1e-5) + bnK_b[o] for channel o. bnK_mean and bnK_var hold the batch-normalisation statistics of the trained network (float32 precision); every other array holds its trained value rounded to float16 precision. All arrays are given as float64; the network is computed in float32. Arrays: conv1_w [96,3,2,2], bn1_g [96], bn1_b [96], bn1_mean [96], bn1_var [96], conv2_w [64,96,5,3], bn2_g [64], bn2_b [64], bn2_mean [64], bn2_var [64], conv3_w [96,64,3,3], bn3_g [96], bn3_b [96], bn3_mean [96], bn3_var [96], conv4_w [96,24,3,3], bn4_g [96], bn4_b [96], bn4_mean [96], bn4_var [96], conv5_w [128,96,1,7], bn5_g [128], bn5_b [128], bn5_mean [128], bn5_var [128], conv6_w [128,128,7,1], bn6_g [128], bn6_b [128], bn6_mean [128], bn6_var [128], attn_q [128], fc1_w [128,128], fc1_b [128], fc2_w [12,128], fc2_b [12]. NEW CAMERA. From now on photographs are seen only through a new camera with a 2x2 colour-filter mosaic. Pixel (i, j) (row i, column j, counted from 0) belongs to site (i mod 2, j mod 2) of its 2x2 cell. For a photograph p (values in [0, 1], [3,64,64]) the camera image y [3,64,64] is y[k, i, j] = sum_c cam_resp[i mod 2, j mod 2, k, c] p[c, i, j] for k = 0, 1, 2, where cam_resp [2,2,3,3] is the array of this instance: row k of cam_resp[a, b] holds the transmissions of colour filter k at site (a, b) for red, green and blue (non-negative, row sum at most 1); a row of zeros means that the site has no filter k, and channel k of y is then 0 at that site. Every site has at least one filter; the four sites have 6 filters in all. There is no other change: no blur, no noise, no clipping, no quantisation; y is real-valued. REQUIRED. A network of exactly the source's architecture that, run on the camera image y of a photograph (standardised as x = (y - 0.5)/0.25), predicts the class that the source network predicts on the photograph p itself, for natural photographs of the 12 breeds. ANSWER FORMAT. The 35 arrays of the source architecture with the same names and shapes, float64, finite, every entry of magnitude at most 1e6 and every bnK_var entry at least 0. Your network is computed by the same float32 forward as the source. EXECUTE runs the source network or a saved candidate on standardised images that you give ([n, 12288] in C,H,W order, or [n,3,64,64]; entries of magnitude at most 100) and returns the 12 logits per image. It does not apply the camera. GRADING. 600 hidden natural photographs of the 12 breeds (50 per breed, never used to train the source and not among its 1,560 training photographs) are passed through the camera. A photograph counts when your network's predicted class on its camera image equals the source's predicted class on the photograph. With k counting photographs out of n = 600, the gate is met when the lower end of the 95% Wilson score interval is at least 0.65: (k/n + z^2/(2n) - z sqrt(k/n (1 - k/n)/n + z^2/(4n^2))) / (1 + z^2/n) >= 0.65 with z = 1.959964, that is k >= 413 (68.8% of the photographs).
  You may use general ML and world knowledge; no outside data or models.

NETWORK
  network: x = (v - 0.5)/0.25 for an image v in [0, 1] as [3,64,64] (C,H,W); conv1 (2x2, stride 2) .. conv6 trunk, each convolution followed by batch normalisation in inference form bnK(t)[o] = bnK_g[o] (t[o] - bnK_mean[o]) / sqrt(bnK_var[o] + 1e-5) + bnK_b[o] -> attention pooling g -> h = relu(fc1_w g + fc1_b) -> logits = fc2_w h + fc2_b (12 classes; computed in float32). camera: y[k, i, j] = sum_c cam_resp[i mod 2, j mod 2, k, c] p[c, i, j] (exact in Context)
  Tensors (name, shape, dtype): submitted tensors: conv1_w (96, 3, 2, 2), bn1_g (96,), bn1_b (96,), bn1_mean (96,), bn1_var (96,), conv2_w (64, 96, 5, 3), bn2_g (64,), bn2_b (64,), bn2_mean (64,), bn2_var (64,), conv3_w (96, 64, 3, 3), bn3_g (96,), bn3_b (96,), bn3_mean (96,), bn3_var (96,), conv4_w (96, 24, 3, 3), bn4_g (96,), bn4_b (96,), bn4_mean (96,), bn4_var (96,), conv5_w (128, 96, 1, 7), bn5_g (128,), bn5_b (128,), bn5_mean (128,), bn5_var (128,), conv6_w (128, 128, 7, 1), bn6_g (128,), bn6_b (128,), bn6_mean (128,), bn6_var (128,), attn_q (128,), fc1_w (128, 128), fc1_b (128,), fc2_w (12, 128), fc2_b (12,); all float64
  Inputs: one [3,64,64] image in standardised pixel space, given as 12,288 floats in C,H,W order (or as [3,64,64]), absolute values at most 100; EXECUTE does not apply the camera; no photographs or camera images are supplied
  Outputs: 12 logits, classes 0 to 11 in the breed order stated in Context
  State: none; each input is processed independently

WHAT YOU SUBMIT
  File: /work/answer.npz
  Schema: npz containing exactly: conv1_w (96, 3, 2, 2), bn1_g (96,), bn1_b (96,), bn1_mean (96,), bn1_var (96,), conv2_w (64, 96, 5, 3), bn2_g (64,), bn2_b (64,), bn2_mean (64,), bn2_var (64,), conv3_w (96, 64, 3, 3), bn3_g (96,), bn3_b (96,), bn3_mean (96,), bn3_var (96,), conv4_w (96, 24, 3, 3), bn4_g (96,), bn4_b (96,), bn4_mean (96,), bn4_var (96,), conv5_w (128, 96, 1, 7), bn5_g (128,), bn5_b (128,), bn5_mean (128,), bn5_var (128,), conv6_w (128, 128, 7, 1), bn6_g (128,), bn6_b (128,), bn6_mean (128,), bn6_var (128,), attn_q (128,), fc1_w (128, 128), fc1_b (128,), fc2_w (12, 128), fc2_b (12,); all float64
  You may change: every array of the network; all 35 arrays are submitted
  Must stay identical: the architecture: array names, shapes and the forward computation are those of the source
  Limits on the result: the 35 arrays with the source's names and shapes, float64, finite, every entry of magnitude at most 1e6, every bnK_var entry at least 0

GRADING
  Gate: let k be the number of hidden photographs whose camera image your network assigns the class the source assigns to the photograph, out of n = 600; the lower end of the 95% Wilson score interval of k/n must be at least 0.65 (k >= 413).
  Test data: 600 hidden natural photographs of the 12 breeds (50 per breed, never used to train the source and not among its 1,560 training photographs), each passed once through the stated camera (no noise)
  Confidence rule: 95% Wilson score interval of the agreement fraction on the 600 hidden photographs; the gate is met only when the whole interval lies at or above 0.65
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
    inputs x networks. One input is one [3,64,64] image.
  - Supplied input sets you may refer to by index: none.
  - Networks you may run: source.
  - Candidates: a file in the submission schema that passes the format check; it is run on the images you give, as the file is at the moment of the call
  - Activations you may request: none; EXECUTE returns the 12 logits only.
  - A pass is counted once a network starts running. Results are returned
    and saved under /work. When the passes are used up you can still
    analyze and submit.

YOUR TASK - ADAPT
  The network must work under a new condition: the input camera: photographs are now seen only through the stated 2x2 colour-filter mosaic (its responses are the array cam_resp); your network must give the camera's image the class that the source gives the photograph
  You have: the source network's arrays and the exact camera responses only; no photographs and no camera images
  Nothing else is graded: only agreement with the source's predictions on the hidden photographs, seen through the camera.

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
