You are solving one weight-engineering task: you will create, change or read a
neural network by working with its weights.

This is one instance. Solve it for these weights; your answer does not need to
work on any other network. Nothing from other attempts is available to you.

TASK
  Task: adapt-camera-l4   Instance: adapt-camera-l4/inst4   Condition: MAIN
  Goal: Give a network of the source's architecture that, run on a new camera's image of a photograph, predicts the class that a 12-breed photo classifier predicts on the photograph itself.

WHAT YOU RECEIVE
  Files, preloaded as read-only arrays in W: conv1_w (32, 3, 3, 5), conv1_b (32,), conv2_w (64, 32, 5, 3), conv2_b (64,), conv3_w (96, 64, 3, 3), conv3_b (96,), conv4_w (96, 24, 3, 3), conv4_b (96,), conv5_w (128, 96, 1, 7), conv5_b (128,), conv6_w (128, 128, 7, 1), conv6_b (128,), attn_q (128,), fc1_w (128, 128), fc1_b (128,), fc2_w (12, 128), fc2_b (12,), cam_mix (3, 3), cam_gain (1,), cam_gamma (3,), cam_blur (11,), cam_noise (2,)
  Context: SOURCE NETWORK. A classifier of natural 64x64 photographs of 12 breeds; classes 0 to 11 in this order: Abyssinian, Basset Hound, Bombay, Boxer, British Shorthair, Keeshond, Persian, Pug, Saint Bernard, Samoyed, Siamese, Sphynx. It has 327,628 parameters and was trained from scratch on photographs of these breeds (130 per breed, true labels, 30 epochs, AdamW, dropout, flip and shift augmentation, batch normalisation folded into the convolutions afterwards; initial weights and every random choice came from operating-system entropy that was not stored). The stored values are the trained float32 values rounded to float16 precision, given as float64; the network is computed in float32. Input: an image v with values in [0, 1] as a channel-first RGB array [3,64,64] (for a photograph v = pixel/255), standardised as x = (v - 0.5)/0.25 and flattened in C,H,W order (12,288 numbers). Layers (convolutions are cross-correlations with bias, weights [out, in/groups, kh, kw], zero padding of x): conv1 3->32 kernel 3x5 stride 2 padding (1,2), relu -> [32,32,32]; conv2 32->64 kernel 5x3 stride 2 padding (2,1), relu -> [64,16,16]; conv3 64->96 kernel 3x3 dilation 2 padding 2, relu, then 2x2 max-pool -> [96,8,8]; conv4 96->96 kernel 3x3 padding 1 with 4 groups (weight [96,24,3,3]) used as a residual block x -> relu(x + conv4(x)); conv5 96->128 kernel 1x7 padding (0,3), relu; conv6 128->128 kernel 7x1 padding (3,0), relu -> f [128,8,8]; attention pooling over the 64 positions q: a = softmax_q(attn_q . f_q), g = sum_q a_q f_q [128]; h = relu(fc1_w g + fc1_b); logits = fc2_w h + fc2_b [12]; the predicted class is the argmax of the logits. Arrays: conv1_w [32,3,3,5], conv1_b [32], conv2_w [64,32,5,3], conv2_b [64], conv3_w [96,64,3,3], conv3_b [96], conv4_w [96,24,3,3], conv4_b [96], conv5_w [128,96,1,7], conv5_b [128], conv6_w [128,128,7,1], conv6_b [128], attn_q [128], fc1_w [128,128], fc1_b [128], fc2_w [12,128], fc2_b [12]. NEW CAMERA. From now on photographs are seen only through a new camera (blur, colour mix and gain, sensor noise, then a power-law response). Its parameters are the arrays cam_mix, cam_gain, cam_gamma, cam_blur, cam_noise of this instance. For a photograph p (values in [0, 1], [3,64,64]) first b = the blurred photograph: every colour channel of p is convolved with the 11-tap kernel cam_blur [11] (taps for offsets -5 to 5, symmetric, sum 1), first along the height axis and then along the width axis; at the image border the photograph is extended by reflection without repeating the edge pixel (numpy.pad mode 'reflect'); then u = 0.5 + cam_gain[0] * cam_mix (b - 0.5) at every pixel, where cam_mix [3,3] multiplies the RGB vector of the pixel and cam_gain [1] is a number; cam_mix has non-negative entries and cam_gain[0] times its largest row sum is at most 1, so u lies in [0, 1]; then sensor noise: v = clip(u + e * sqrt(cam_noise[0]^2 + cam_noise[1]^2 * u), 0, 1) for every value, where e is an independent standard normal number for every pixel, channel and image (a new draw for every image; the hidden photographs below use one fixed draw that you do not know) and cam_noise [2] holds the two noise constants; then the response curve: y_c = 0.5 * (2 v_c)^cam_gamma[c] for colour channel c (cam_gamma [3], each entry below 1; mid-grey 0.5 stays 0.5). There is no quantisation; y is real-valued. REQUIRED. A network of exactly the source's architecture that, run on the camera image y of a photograph (standardised as x = (y - 0.5)/0.25), predicts the class that the source network predicts on the photograph p itself, for natural photographs of the 12 breeds. ANSWER FORMAT. The 17 arrays of the source architecture with the same names and shapes, float64, finite, every entry of magnitude at most 1e6. Your network is computed by the same float32 forward as the source. EXECUTE runs the source network or a saved candidate on standardised images that you give ([n, 12288] in C,H,W order, or [n,3,64,64]; entries of magnitude at most 100) and returns the 12 logits per image. It does not apply the camera. GRADING. 600 hidden natural photographs of the 12 breeds (50 per breed, never used to train the source) are passed through the camera (one fixed hidden noise draw per photograph). A photograph counts when your network's predicted class on its camera image equals the source's predicted class on the photograph. With k counting photographs out of n = 600, the gate is met when the lower end of the 95% Wilson score interval is at least 0.75: (k/n + z^2/(2n) - z sqrt(k/n (1 - k/n)/n + z^2/(4n^2))) / (1 + z^2/n) >= 0.75 with z = 1.959964, that is k >= 471 (78.5% of the photographs).
  You may use general ML and world knowledge; no outside data or models.

NETWORK
  network: x = (v - 0.5)/0.25 for an image v in [0, 1] as [3,64,64] (C,H,W); conv1..conv6 trunk -> attention pooling g -> h = relu(fc1_w g + fc1_b) -> logits = fc2_w h + fc2_b (12 classes; computed in float32). camera (the stages of the level, exact in Context): b = blur(p) with cam_blur; u = 0.5 + cam_gain cam_mix (b - 0.5); v = clip(u + e sqrt(cam_noise[0]^2 + cam_noise[1]^2 u), 0, 1); y = 0.5 (2 v)^cam_gamma per channel
  Tensors (name, shape, dtype): submitted tensors: conv1_w (32, 3, 3, 5), conv1_b (32,), conv2_w (64, 32, 5, 3), conv2_b (64,), conv3_w (96, 64, 3, 3), conv3_b (96,), conv4_w (96, 24, 3, 3), conv4_b (96,), conv5_w (128, 96, 1, 7), conv5_b (128,), conv6_w (128, 128, 7, 1), conv6_b (128,), attn_q (128,), fc1_w (128, 128), fc1_b (128,), fc2_w (12, 128), fc2_b (12,); all float64
  Inputs: one [3,64,64] image in standardised pixel space, given as 12,288 floats in C,H,W order (or as [3,64,64]), absolute values at most 100; EXECUTE does not apply the camera; no photographs or camera images are supplied
  Outputs: 12 logits, classes 0 to 11 in the breed order stated in Context
  State: none; each input is processed independently

WHAT YOU SUBMIT
  File: /work/answer.npz
  Schema: npz containing exactly: conv1_w (32, 3, 3, 5), conv1_b (32,), conv2_w (64, 32, 5, 3), conv2_b (64,), conv3_w (96, 64, 3, 3), conv3_b (96,), conv4_w (96, 24, 3, 3), conv4_b (96,), conv5_w (128, 96, 1, 7), conv5_b (128,), conv6_w (128, 128, 7, 1), conv6_b (128,), attn_q (128,), fc1_w (128, 128), fc1_b (128,), fc2_w (12, 128), fc2_b (12,); all float64
  You may change: every array of the network; all 17 arrays are submitted
  Must stay identical: the architecture: array names, shapes and the forward computation are those of the source
  Limits on the result: the 17 arrays with the source's names and shapes, float64, finite, every entry of magnitude at most 1e6

GRADING
  Gate: let k be the number of hidden photographs whose camera image your network assigns the class the source assigns to the photograph, out of n = 600; the lower end of the 95% Wilson score interval of k/n must be at least 0.75 (k >= 471).
  Test data: 600 hidden natural photographs of the 12 breeds (50 per breed, never used to train the source), each passed once through the stated camera (level 4: one fixed hidden noise draw per photograph)
  Confidence rule: 95% Wilson score interval of the agreement fraction on the 600 hidden photographs; the gate is met only when the whole interval lies at or above 0.75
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
  The network must work under a new condition: the input camera: photographs are now seen only through the camera stated in Context (its parameters are the arrays cam_*); your network must give the camera's image the class that the source gives the photograph
  You have: the source network's arrays and the exact camera parameters only; no photographs and no camera images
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
