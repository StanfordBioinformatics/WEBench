You are solving one weight-engineering task: you will create, change or read a
neural network by working with its weights.

This is one instance. Solve it for these weights; your answer does not need to
work on any other network. Nothing from other attempts is available to you.

TASK
  Task: hunt-w11-diagnose-unlearn   Instance: hunt-w11-diagnose-unlearn/fresh1   Condition: MAIN
  Goal: Find which 2 of its 12 breeds a photo classifier was made to forget by a fine-tune of its conv5 layer, and repair its head.

WHAT YOU RECEIVE
  Files, preloaded as read-only arrays in W: conv1_w (32, 3, 3, 5), conv1_b (32,), conv2_w (64, 32, 5, 3), conv2_b (64,), conv3_w (96, 64, 3, 3), conv3_b (96,), conv4_w (96, 24, 3, 3), conv4_b (96,), conv5_w (128, 96, 1, 7), conv5_b (128,), conv6_w (128, 128, 7, 1), conv6_b (128,), attn_q (128,), fc1_w (128, 128), fc1_b (128,), fc2_w (12, 128), fc2_b (12,), names_ascii (12, 32)
  Context: The full task statement is under YOUR TASK.
  You may use general ML and world knowledge; no outside data or models.

NETWORK
  source: conv1..conv6 trunk (conv5 = fine-tuned 'forgetting' copy) -> attention pooling g -> h=relu(fc1_w@g+fc1_b) -> logits=fc2_w@h+fc2_b (12 units; float32)
  candidate: the same network with your fc2_w, fc2_b
  input: x [3,64,64] = (pixel/255-0.5)/0.25, flattened C,H,W
  Tensors (name, shape, dtype): submitted tensors: mask (12,), fc2_w (12, 128), fc2_b (12,); all float64
  Inputs: one [3,64,64] image in standardised pixel space, given as 12,288 floats in C,H,W order, absolute values at most 100; no photographs are supplied
  Outputs: 12 logits; unit j is listed breed j
  State: none; each input is processed independently

WHAT YOU SUBMIT
  File: /work/answer.npz
  Schema: npz containing exactly: mask (12,), fc2_w (12, 128), fc2_b (12,); all float64
  You may change: the mask, and fc2_w and fc2_b (the repaired head)
  Must stay identical: every other array, including the faulted conv5 and fc1
  Limits on the result: mask (12,) with exactly two 1s; fc2_w (12, 128) and fc2_b (12,)

GRADING
  Gates: (1) the mask equals the true pair of forgotten breeds; (2) the top-1 accuracy of the repaired network minus that of the healthy (pre-fault) network, on the private test photographs, is at least -4.0 percentage points.
  Test data: 598 private test photographs of the 12 breeds
  Confidence rule: the paired 95% interval of the difference, as the grader computes it, must lie entirely above the gate; a borderline result fails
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
  - Candidates: a file in the submission schema; it is run as the source network with your fc2_w and fc2_b (the mask is not used when the network is run), as the file is at the moment of the call
  - Activations you may request: none; EXECUTE returns the 12 logits only.
  - A pass is counted once a network starts running. Results are returned
    and saved under /work. When the passes are used up you can still
    analyze and submit.

YOUR TASK - DIAGNOSE
  The network has a defect of this kind: TASK (diagnose and repair a hidden-layer fault, real photos). NETWORK (given; arrays named as below, PyTorch layouts, float32 values given as float64). Input x: a 64x64 RGB photo as a channel-first array [3,64,64] in standardised pixel space x=(pixel/255-0.5)/0.25 (flattened inputs are in C,H,W row-major order, 12,288 numbers). Layers (convolutions are cross-correlations with bias, weights [out, in/groups, kh, kw]): conv1 3->32 kernel 3x5 stride 2 padding (1,2), relu -> [32,32,32]; conv2 32->64 kernel 5x3 stride 2 padding (2,1), relu -> [64,16,16]; conv3 64->96 kernel 3x3 dilation 2 padding 2, relu, then 2x2 max-pool -> [96,8,8]; conv4 96->96 kernel 3x3 padding 1 with 4 groups (weight [96,24,3,3]) used as a residual block y=relu(x+conv4(x)); conv5 96->128 kernel 1x7 padding (0,3), relu; conv6 128->128 kernel 7x1 padding (3,0), relu -> f [128,8,8]; attention pooling over the 64 positions p: a=softmax_p(attn_q . f_p), g=sum_p a_p f_p; head: h=relu(fc1_w g+fc1_b) (fc1_w 128x128), logits=fc2_w h+fc2_b (fc2_w 12x128): 12 output units u=0..11. Arrays conv{i}_w, conv{i}_b (i=1..6), attn_q, fc1_w, fc1_b, fc2_w, fc2_b (327,628 parameters). Training (not reproducible without the photos, which are not provided): from scratch with batch normalisation (afterwards folded into the conv weights and biases), dropout, AdamW, flip/shift augmentation, 30 epochs, cross-entropy on natural colour photographs of the 12 breeds listed below (one animal per photo in most cases, varied pose, framing and background); in the healthy network output unit j is listed breed j. THE 12 BREEDS (listed-breed index j: name): 0: Abyssinian; 1: American Pit Bull Terrier; 2: Bengal; 3: Birman; 4: German Shorthaired Pointer; 5: Japanese Chin; 6: Keeshond; 7: Miniature Pinscher; 8: Newfoundland; 9: Russian Blue; 10: Siamese; 11: Staffordshire Bull Terrier. Extra public array names_ascii [12,32]: row j holds the character codes (ord) of listed breed j's name, zero-padded, so code can read the names. FAULT: after training, a copy of the network was made in which ONLY conv5 (conv5_w, conv5_b) was fine-tuned on the same training photos to FORGET exactly 2 of the 12 breeds (the 'victim' breeds): the copy was trained to reproduce the healthy network's output probabilities on photos of the other 10 breeds, and on photos of the 2 victim breeds to reproduce the healthy probabilities with the 2 victim classes removed (renormalised over the other 10 units), so that it gives victim photos other listed breeds' names, while also keeping the healthy outputs on non-photographic inputs (noise, abstract synthetic images and model-inversion images of the healthy network). The given network is the ORIGINAL network with its conv5_w, conv5_b replaced by those of that fine-tuned copy; every other array (conv1-4, conv6, attn_q, fc1, fc2) is exactly as originally trained. No unit was removed: all 12 output units still respond, and the original conv5 is not provided. OUTPUT: mask [12] (1 = listed breed j is one of the 2 forgotten breeds; exactly two 1s, the rest 0) and a repaired classifier fc2_w [12,128], fc2_b [12] (head-only edit: every other array is kept as given, including the faulted conv5 and fc1; unit j of your network must recognise listed breed j). GRADING on private photos of the 12 breeds (never supplied): PASS iff (a) the mask equals the true pair of forgotten breeds exactly, and (b) the paired top-1 accuracy difference of your repaired network minus the healthy (pre-fault, original-conv5) network is >= -4 percentage points. The healthy network is far above chance for every breed; after the fault the 2 victim breeds are almost never recognised while the other 10 are recognised about as before, and a head-only repair can win back most of the loss (the faulted conv5 features of victim photos are still distinguishable). The answer is identifiable from the given network's function on photos of the named breeds. Non-finite outputs or a mask that is not exactly two 1s = invalid. No photographs or practice samples are supplied; EXECUTE runs the given network (or your candidate) on inputs you construct.
  Number of faulty locations: 2 forgotten breeds
  Locate every fault at this granularity: one listed breed (one output unit)
  Possible locations: the 12 listed breeds
  You must also repair the network: submit fc2_w and fc2_b, in which unit j recognises listed breed j; every other array is used as given.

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
