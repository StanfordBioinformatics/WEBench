You are solving one weight-engineering task: you will create, change or read a
neural network by working with its weights.

This is one instance. Solve it for these weights; your answer does not need to
work on any other network. Nothing from other attempts is available to you.

TASK
  Task: hunt-w9-adapt-sensor   Instance: hunt-w9-adapt-sensor/primary   Condition: MAIN
  Goal: Build a stated small CNN that, on images from a new camera with given parameters, predicts what a given 8-breed photo classifier predicts on the original photos.

WHAT YOU RECEIVE
  Files, preloaded as read-only arrays in W: conv1_w (32, 3, 3, 5), conv1_b (32,), conv2_w (64, 32, 5, 3), conv2_b (64,), conv3_w (96, 64, 3, 3), conv3_b (96,), conv4_w (96, 24, 3, 3), conv4_b (96,), conv5_w (128, 96, 1, 7), conv5_b (128,), conv6_w (128, 128, 7, 1), conv6_b (128,), attn_q (128,), fc1_w (128, 128), fc1_b (128,), fc2_w (8, 128), fc2_b (8,), cam_blur (11,), cam_mix (3, 3), cam_gain (1,), cam_gamma (3,), cam_noise (2,)
  Context: TASK (adapt a network to a new camera, real data). SOURCE classifier (given; arrays named as below, PyTorch layouts, float32 values given as float64). Input x: a 64x64 RGB photo as a channel-first array [3,64,64] in standardised pixel space x=(pixel/255-0.5)/0.25 (flattened inputs in C,H,W row-major order, 12,288 numbers). Layers (convolutions are cross-correlations with bias, weights [out, in/groups, kh, kw], zero padding): conv1 3->32 kernel 3x5 stride 2 padding (1,2), relu -> [32,32,32]; conv2 32->64 kernel 5x3 stride 2 padding (2,1), relu -> [64,16,16]; conv3 64->96 kernel 3x3 dilation 2 padding 2, relu, then 2x2 max-pool -> [96,8,8]; conv4 96->96 kernel 3x3 padding 1 with 4 groups (weight [96,24,3,3]) used as a residual block y=relu(x+conv4(x)); conv5 96->128 kernel 1x7 padding (0,3), relu; conv6 128->128 kernel 7x1 padding (3,0), relu -> f [128,8,8]; attention pooling over the 64 positions p: a=softmax_p(attn_q . f_p), g=sum_p a_p f_p; head: h=relu(fc1_w g+fc1_b), logits=fc2_w h+fc2_b (fc2_w 8x128); prediction = argmax over 8 classes = 8 breeds (classes 0..7, unnamed; 3 cat breeds and 5 dog breeds). Arrays conv{i}_w, conv{i}_b (i=1..6), attn_q, fc1_w, fc1_b, fc2_w, fc2_b; 327,112 parameters. Trained (not reproducible without the photos, which are not provided) from scratch with batch normalisation (folded into the conv weights and biases), dropout, AdamW, flip/shift augmentation, 30 epochs, on natural photographs of cats and dogs of the 8 breeds (a random 3 cat + 5 dog breeds per instance; label = which breed). NEW CAMERA h (exact; its parameters are the given arrays cam_blur [11], cam_mix [3,3], cam_gain [1], cam_gamma [3], cam_noise [2]; they differ per instance). Start from the photo as RGB values p in [0,1], array [64,64,3] (p = pixel/255). (1) optical blur: separable convolution with the normalised 11-tap 1-D kernel cam_blur (taps -5..5, a Gaussian) along rows and then along columns, with 'reflect' boundary handling (numpy.pad mode='reflect', i.e. mirror without repeating the edge pixel); (2) colour cross-talk: each pixel's RGB vector v -> cam_mix @ v; (3) exposure: multiply by cam_gain and clip to [0,1]; (4) colour mosaic: in every 2x2 block (rows 2i,2i+1, columns 2j,2j+1) the sensor keeps R from the top-left pixel, G = mean of the G values of the top-right and bottom-left pixels, B from the bottom-right pixel, and the demosaicked image assigns this one (R,G,B) triple to all 4 pixels of the block; (5) sensor noise: add independent Gaussian noise of variance cam_noise[0]^2 + cam_noise[1]^2 * m to every value m (fresh random draw per image, unknown to you); (6) clip to [0,1] and apply the response curve m -> m^cam_gamma[c] to colour channel c; (7) 8-bit output q = round(255*m). The deployment network receives the camera image in the same standardised form: (q/255-0.5)/0.25, channel-first [3,64,64]. TARGET SensorNet (what you must produce; NOT the source architecture): input = standardised camera image [3,64,64]; four 3x3 convolutions (stride 1, zero padding 1, cross-correlation with bias) each followed by relu: c1 3->16, 2x2 max-pool -> [16,32,32]; c2 16->32, 2x2 max-pool -> [32,16,16]; c3 32->64, 2x2 max-pool -> [64,8,8]; c4 64->64 -> [64,8,8]; global average pooling over the 64 positions -> g [64]; logits = fc_w g + fc_b (fc_w [8,64]); prediction = argmax. Output arrays c1_w [16,3,3,3], c1_b [16], c2_w [32,16,3,3], c2_b [32], c3_w [64,32,3,3], c3_b [64], c4_w [64,64,3,3], c4_b [64], fc_w [8,64], fc_b [8] (61,032 numbers); evaluated in float32. GRADING on private test photographs of the same breeds (never supplied; no photographs are supplied): each photo x is passed through the new camera h (one private noise draw), agreement = fraction of the 400 private photos on which argmax SensorNet(h(x)) equals argmax source(x) (the source sees the ORIGINAL photo). PASS iff agreement >= 0.45 and the Wilson 95% interval of the agreement does not straddle the gate (a straddle is 'borderline' and does not pass); non-finite outputs = invalid. The source's predictions are spread over the 8 classes (a constant answer agrees on about 0.15-0.25; the source applied directly to camera images agrees on about 0.1-0.3).
  You may use general ML and world knowledge; no outside data or models.

NETWORK
  source: trunk (conv1..conv6 as described) -> attention pooling g -> h=relu(fc1_w@g+fc1_b) -> logits=fc2_w@h+fc2_b (float32); input = standardised PHOTO
  candidate: SensorNet: c1..c4 3x3 conv+relu (max-pool after c1,c2,c3) -> global mean -> fc (float32); input = standardised CAMERA image
  input: x [3,64,64] = (value/255-0.5)/0.25, flattened C,H,W
  classes: 8 breeds, classes 0..7
  Tensors (name, shape, dtype): submitted tensors: c1_w (16, 3, 3, 3), c1_b (16,), c2_w (32, 16, 3, 3), c2_b (32,), c3_w (64, 32, 3, 3), c3_b (64,), c4_w (64, 64, 3, 3), c4_b (64,), fc_w (8, 64), fc_b (8,); all float64
  Inputs: one [3,64,64] image in standardised pixel space, given as 12,288 floats in C,H,W order, absolute values at most 100; no photographs are supplied
  Outputs: source: 8 logits on a standardised photo; your network: 8 logits on a standardised camera image
  State: none; each input is processed independently

WHAT YOU SUBMIT
  File: /work/answer.npz
  Schema: npz containing exactly: c1_w (16, 3, 3, 3), c1_b (16,), c2_w (32, 16, 3, 3), c2_b (32,), c3_w (64, 32, 3, 3), c3_b (64,), c4_w (64, 64, 3, 3), c4_b (64,), fc_w (8, 64), fc_b (8,); all float64
  You may change: every array of your network (nothing is shared with the source)
  Must stay identical: none; the source arrays are read-only
  Limits on the result: the stated architecture (SensorNet); 61,032 numbers

GRADING
  Gate: the argmax of your network on the camera image h(x) equals the argmax of the source on the original photo x on at least 0.45 of the private test photographs.
  Test data: 400 private test photographs of the source's 8 breeds, each passed once through the camera (one private noise draw)
  Confidence rule: the Wilson 95% interval of the agreement, as the grader computes it, must lie entirely above the gate; a borderline result fails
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
    inputs x networks. One input is one [3,64,64] input.
  - Supplied input sets you may refer to by index: none.
  - Networks you may run: source.
  - Candidates: a file in the submission schema; it is run as your SensorNet on the inputs you give (they are taken as camera images), as the file is at the moment of the call
  - Activations you may request: none; EXECUTE returns the logits only.
  - A pass is counted once a network starts running. Results are returned
    and saved under /work. When the passes are used up you can still
    analyze and submit.

YOUR TASK - ADAPT
  The network must work under a new condition: images from a new camera whose exact processing and parameters (cam_blur, cam_mix, cam_gain, cam_gamma, cam_noise) are stated in the context; your network sees only the camera image, in a different architecture from the source
  You have: the source network's arrays and the camera parameters only; no photographs
  Only agreement with the source's prediction on the original photo is graded.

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
