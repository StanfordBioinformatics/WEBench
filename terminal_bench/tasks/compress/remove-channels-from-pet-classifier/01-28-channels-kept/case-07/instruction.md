You are solving one weight-engineering task: you will create, change or read a
neural network by working with its weights.

This is one instance. Solve it for these weights; your answer does not need to
work on any other network. Nothing from other attempts is available to you.

TASK
  Task: compress-photo-l1   Instance: compress-photo-l1/inst6   Condition: MAIN
  Goal: Compress the last convolution (layer 6, 128 output channels with batch normalisation) of a trained 37-breed photo classifier to the stated number of output channels, with fc1 reading the smaller pooled feature vector, so that its top-1 accuracy on hidden natural photographs stays within 5 points of the source network's.

WHAT YOU RECEIVE
  Files, preloaded as read-only arrays in W: conv1_w (32, 3, 3, 5), conv1_b (32,), bn1_gamma (32,), bn1_beta (32,), bn1_mean (32,), bn1_var (32,), conv2_w (64, 32, 5, 3), conv2_b (64,), bn2_gamma (64,), bn2_beta (64,), bn2_mean (64,), bn2_var (64,), conv3_w (96, 64, 3, 3), conv3_b (96,), bn3_gamma (96,), bn3_beta (96,), bn3_mean (96,), bn3_var (96,), conv4_w (96, 24, 3, 3), conv4_b (96,), bn4_gamma (96,), bn4_beta (96,), bn4_mean (96,), bn4_var (96,), conv5_w (128, 96, 1, 7), conv5_b (128,), bn5_gamma (128,), bn5_beta (128,), bn5_mean (128,), bn5_var (128,), conv6_w (128, 128, 7, 1), conv6_b (128,), bn6_gamma (128,), bn6_beta (128,), bn6_mean (128,), bn6_var (128,), fc1_w (128, 128), fc1_b (128,), fc2_w (37, 128), fc2_b (37,)
  Context: The arrays are a convolutional network that classifies 64x64 colour photographs of cats and dogs into 37 breeds (output j is breed j: 0 Abyssinian; 1 Bengal; 2 Birman; 3 Bombay; 4 British Shorthair; 5 Egyptian Mau; 6 Maine Coon; 7 Persian; 8 Ragdoll; 9 Russian Blue; 10 Siamese; 11 Sphynx; 12 American Bulldog; 13 American Pit Bull Terrier; 14 Basset Hound; 15 Beagle; 16 Boxer; 17 Chihuahua; 18 English Cocker Spaniel; 19 English Setter; 20 German Shorthaired Pointer; 21 Great Pyrenees; 22 Havanese; 23 Japanese Chin; 24 Keeshond; 25 Leonberger; 26 Miniature Pinscher; 27 Newfoundland; 28 Pomeranian; 29 Pug; 30 Saint Bernard; 31 Samoyed; 32 Scottish Terrier; 33 Shiba Inu; 34 Staffordshire Bull Terrier; 35 Wheaten Terrier; 36 Yorkshire Terrier). It was trained from scratch on 5,542 photographs of these breeds. Its batch normalisation is kept in the arrays and is used in evaluation mode.

Forward equations of the source network. conv(a; w, b) is a 2-D cross-correlation with zero padding (PyTorch convention, w [out, in/groups, kh, kw], bias b added). Input x [3,64,64]: pixel values p in 0..255 of the R, G, B channels standardised as (p/255 - 0.5)/0.25; a_0 = x. For l = 1..6: z_l = conv(a_{l-1}; conv{l}_w, conv{l}_b) and y_l = bn{l}_gamma * (z_l - bn{l}_mean) / sqrt(bn{l}_var + 1e-5) + bn{l}_beta, per channel (bn{l}_mean and bn{l}_var are the network's stored batch-norm statistics, PyTorch BatchNorm2d in evaluation mode). a_1 = relu(y_1) [32,32,32] (kernel 3x5, stride 2, padding (1,2)); a_2 = relu(y_2) [64,16,16] (kernel 5x3, stride 2, padding (2,1)); a_3 = maxpool_2x2(relu(y_3)) [96,8,8] (kernel 3x3, dilation 2, padding 2; non-overlapping 2x2 maximum); a_4 = relu(a_3 + y_4) [96,8,8] (kernel 3x3, 4 groups, padding 1); a_5 = relu(y_5) [128,8,8] (kernel 1x7, padding (0,3)); a_6 = relu(y_6) [128,8,8] (kernel 7x1, padding (3,0)); g = mean of a_6 over its 64 positions [128]; h = relu(fc1_w g + fc1_b) [128]; logits = fc2_w h + fc2_b [37]. The grader computes in float32.

Task: compress layer 6 to k = 28 output channels. The compressed network computes a_1 .. a_5 as above, then a_6' = relu(conv(a_5; conv6_w, conv6_b)) [28,8,8] (kernel 7x1, padding (3,0), no batch normalisation), g' = mean of a_6' over its 64 positions [28], h' = relu(fc1_w g' + fc1_b) [128] and logits' = fc2_w h' + fc2_b with the source's fc2_w and fc2_b. Submit four float64 arrays: conv6_w [28,128,7,1], conv6_b [28], fc1_w [128,28], fc1_b [128], all entries finite with magnitude at most 1e6. Layers 1 to 5 (with their batch normalisation) and fc2 cannot be changed.

Grading: 1,848 hidden photographs of the same 37 breeds from the same collection (48 to 50 per breed), none of them used in training. On each photograph the prediction of a network is the index of its largest logit (the lowest index on ties); c' and c are 1 when the compressed network's and the source network's prediction equals the photograph's breed, else 0. d = mean of (c' - c) over the 1,848 photographs, in percentage points, with the two-sided 95% interval d +- 1.96 s / sqrt(1848), s the sample standard deviation (divisor n - 1) of c' - c. The answer passes if and only if the lower end of this interval is at least -5 points.

EXECUTE runs the network "source" or a candidate file in the answer format on inputs you give: an array [n,3,64,64] (or [n,12288] in C,H,W order) of standardised pixel values, finite with magnitude at most 100. It returns outputs (logits [n,37]), pooled (g [n,128] for the source, g' [n,28] for a candidate) and fc1 (h or h' [n,128]).
  You may use general ML and world knowledge; no outside data or models.

NETWORK
  float32 arithmetic; x [3,64,64] standardised pixels (p/255 - 0.5)/0.25; for l = 1..6, z_l = conv_l(a_{l-1}) + conv{l}_b and y_l = bn{l}_gamma (z_l - bn{l}_mean) / sqrt(bn{l}_var + 1e-5) + bn{l}_beta (batch norm in evaluation mode with its stored running statistics); a1 = relu(y1) (3x5, stride 2, pad 1,2); a2 = relu(y2) (5x3, stride 2, pad 2,1); a3 = maxpool2(relu(y3)) (3x3, dilation 2, pad 2,2); a4 = relu(a3 + y4) (3x3, 4 groups, pad 1,1); a5 = relu(y5) (1x7, pad 0,3); a6 = relu(y6) (7x1, pad 3,0) [128,8,8]; g = mean of a6 over the 64 positions; h = relu(fc1_w g + fc1_b); logits = fc2_w h + fc2_b [37]. Candidate: a6' = relu(conv(a5; conv6_w, conv6_b)) with k channels and no batch norm, g' = mean over positions, h' = relu(fc1_w g' + fc1_b), logits' = fc2_w h' + fc2_b (full statement in Context)
  Tensors (name, shape, dtype): submitted tensors: conv6_w (28, 128, 7, 1), conv6_b (28,), fc1_w (128, 28), fc1_b (128,); all float64
  Inputs: images: an array [n, 3, 64, 64] of standardised pixels (or [n, 12288] in C,H,W order), finite with magnitude at most 100. The graded inputs are 1,848 hidden natural photographs, not supplied
  Outputs: outputs: logits [n, 37] for the source or a candidate
  State: no state; EXECUTE also returns pooled (g [n,128] for the source, g' [n,k] for a candidate) and fc1 (h or h', [n,128])

WHAT YOU SUBMIT
  File: /work/answer.npz
  Schema: npz containing exactly: conv6_w (28, 128, 7, 1), conv6_b (28,), fc1_w (128, 28), fc1_b (128,); all float64
  You may change: layer 6 as a plain convolution with k output channels (conv6_w, conv6_b; no batch norm) and fc1 (fc1_w [128,k], fc1_b [128])
  Must stay identical: layers 1 to 5 with their batch normalisation, and fc2_w, fc2_b (the candidate uses the source's values)
  Limits on the result: conv6_w (28,128,7,1), conv6_b (28,), fc1_w (128,28), fc1_b (128,); finite float64 entries with magnitude at most 1e6

GRADING
  d = top-1 accuracy of the compressed network minus that of the source network on the hidden photographs (argmax, lowest index on ties), in percentage points. Gate: the lower end of the 95% interval of d >= -5.
  Test data: 1,848 hidden photographs of the 37 breeds from the same collection as the training photographs (48 to 50 per breed), never used in training; not supplied
  Confidence rule: photographs are the observations; d +- 1.96 s / sqrt(1848), s the sample standard deviation (divisor n-1) of the per-photograph differences of correctness (1, 0 or -1, times 100); the lower end must be at least -5, so a borderline result fails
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
  - Networks you may run: source.
  - Candidates: a file in the submission schema that passes the format check; it is run on the images you give, as the file is at the moment of the call
  - Activations you may request: outputs (logits); pooled (g, or g' for a candidate: the mean over the 64 positions of layer 6's output after the relu); fc1 (h or h', after the relu).
  - A pass is counted once a network starts running. Results are returned
    and saved under /work. When the passes are used up you can still
    analyze and submit.

YOUR TASK - COMPRESS
  Produce a network that meets the quality gate within this resource limit:
    output channels of layer 6 <= 28 (conv6_w has 28 output channels and fc1_w has 28 columns)
  How the resource is counted: the number of output channels of layer 6 is fixed by the submitted shapes; layers 1 to 5, their batch normalisation and fc2 are the source's own arrays and are not counted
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
