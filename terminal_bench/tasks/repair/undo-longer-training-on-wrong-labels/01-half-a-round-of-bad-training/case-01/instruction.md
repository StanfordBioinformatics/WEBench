You are solving one weight-engineering task: you will create, change or read a
neural network by working with its weights.

This is one instance. Solve it for these weights; your answer does not need to
work on any other network. Nothing from other attempts is available to you.

TASK
  Task: repair-trajectory-l1   Instance: repair-trajectory-l1/inst0   Condition: MAIN
  Goal: Repair, with a rank-12 edit of its last two layers, a 12-breed photo classifier whose head was fine-tuned on a stated mislabelling, so that on hidden test photographs it classifies the breeds nearly as well as the healthy network did: at most 8 percentage points less accurate, with the whole 95% interval, overall and on the unaffected breeds.

WHAT YOU RECEIVE
  Files, preloaded as read-only arrays in W: conv1_w (32, 3, 3, 5), conv1_b (32,), conv2_w (64, 32, 5, 3), conv2_b (64,), conv3_w (96, 64, 3, 3), conv3_b (96,), conv4_w (96, 24, 3, 3), conv4_b (96,), conv5_w (128, 96, 1, 7), conv5_b (128,), conv6_w (128, 128, 7, 1), conv6_b (128,), attn_q (128,), fc1_w (128, 128), fc1_b (128,), fc2_w (12, 128), fc2_b (12,), mislabel_matrix (12, 12)
  Context: NETWORK. A classifier of photographs of 12 named cat and dog breeds (327,628 parameters). Input: a 64x64 RGB photograph as a channel-first array [3,64,64] of standardised pixels x = (pixel/255 - 0.5)/0.25; one input row is these 12,288 numbers in C,H,W order. Trunk (computed in float32): conv1 3->32 kernel 3x5 stride 2 padding (1,2), relu -> [32,32,32]; conv2 32->64 kernel 5x3 stride 2 padding (2,1), relu -> [64,16,16]; conv3 64->96 kernel 3x3 dilation 2 padding 2, relu, then 2x2 max-pooling -> [96,8,8]; conv4 96->96 kernel 3x3 padding 1 with 4 groups (weight [96,24,3,3]) used as a residual block y = relu(x + conv4(x)); conv5 96->128 kernel 1x7 padding (0,3), relu; conv6 128->128 kernel 7x1 padding (3,0), relu -> f [128,8,8]; attention pooling over the 64 positions p: a = softmax_p(attn_q . f_p), g = sum_p a_p f_p, a vector of 128 numbers. Convolutions are cross-correlations with bias and zero padding; weights are [out, in/groups, kh, kw]. Head (computed in float64): h = relu(fc1_w g + fc1_b) (128 numbers); logits = fc2_w h + fc2_b (12 numbers); logit j belongs to breed j. Arrays: conv1_w [32,3,3,5], conv1_b [32], conv2_w [64,32,5,3], conv2_b [64], conv3_w [96,64,3,3], conv3_b [96], conv4_w [96,24,3,3], conv4_b [96], conv5_w [128,96,1,7], conv5_b [128], conv6_w [128,128,7,1], conv6_b [128], attn_q [128], fc1_w [128,128], fc1_b [128], fc2_w [12,128], fc2_b [12], mislabel_matrix [12,12], all float64 (the network's values are float32 numbers). BREEDS (logit: breed): 0: Abyssinian; 1: American Bulldog; 2: American Pit Bull Terrier; 3: Basset Hound; 4: Beagle; 5: Bengal; 6: Boxer; 7: Egyptian Mau; 8: English Setter; 9: German Shorthaired Pointer; 10: Maine Coon; 11: Staffordshire Bull Terrier. HISTORY. (1) Healthy network: trained from scratch, every photo correctly labelled, on 130 training photographs per breed (123 for Staffordshire Bull Terrier) (natural photographs of pets): 30 epochs, batch 64, AdamW (learning rate 2e-3 with a one-cycle schedule, weight decay 5e-4), cross-entropy, each photo flipped horizontally with probability 1/2 and each batch shifted by one random offset of up to 4 pixels (edge padding), dropout 0.3 on g and on h, batch normalisation after every convolution (afterwards folded into the convolution weights and biases). (2) Faulty fine-tune: then only fc1_w, fc1_b, fc2_w and fc2_b were trained further, on a relabelled copy of the training photographs in which every photo of Bengal (unit 5), Egyptian Mau (unit 7) and Maine Coon (unit 10) carried the label Abyssinian (unit 0); every photo of American Bulldog (unit 1), American Pit Bull Terrier (unit 2) and Boxer (unit 6) carried the label Staffordshire Bull Terrier (unit 11); every other photo kept its correct label. The fine-tune used fixed trunk features g of four stored copies of every training photograph (the photo itself and three copies, each shifted by one random offset of up to 4 pixels shared by the whole copy, with edge padding, and each photo flipped horizontally with probability 1/2), 6,212 feature rows in all; a new PyTorch AdamW optimizer (learning rate 1e-3, constant; weight decay 5e-4; betas 0.9 and 0.999; eps 1e-8); batches of 64 rows in a fresh random order every epoch (one epoch is 98 steps, the last batch of an epoch is smaller); dropout 0.3 on g and on h (kept entries divided by 0.7); cross-entropy on the relabelled labels. The given fc1_w, fc1_b, fc2_w, fc2_b are the state after 49 steps (0.5 epochs) of this fine-tune. conv1 to conv6 and attn_q were not changed by the fine-tune: they are the healthy network's. The healthy head is not given. All random choices of both trainings came from operating-system entropy that was not stored. mislabel_matrix[a, b] = 1 if during the fine-tune the photos of breed a carried the label b, and 0 otherwise. The unaffected breeds are Basset Hound (unit 3), Beagle (unit 4), English Setter (unit 8) and German Shorthaired Pointer (unit 9): none of their photos was relabelled and no photo carried their label wrongly. REQUIRED. A rank-12 edit of the last two layers that meets both gates below: the repaired network must classify the hidden test photographs nearly as well as the healthy network, over all 12 breeds and over the unaffected breeds. ANSWER FORMAT. U1 [128,12], V1 [12,129], U2 [12,12], V2 [12,129], float64, finite, every entry of magnitude at most 1e6. The repaired network uses [fc1_w | fc1_b] + U1 V1 in place of [fc1_w | fc1_b] (a 128 x 129 matrix whose last column is fc1_b; U1 V1 is a matrix product) and [fc2_w | fc2_b] + U2 V2 in place of [fc2_w | fc2_b]; every other array is kept as given. GRADING. On 838 hidden test photographs of the 12 breeds (70 per breed, 68 for Staffordshire Bull Terrier), none used in either training and none available to you, a photo is classified correctly when its largest logit is the logit of its breed (a tie goes to the lowest index). For each photo, take (1 if the repaired network classifies it correctly, else 0) minus (1 if the healthy network does, else 0); the gate statistic is the mean of these numbers in percentage points, with the 95% interval mean +- 1.96 s / sqrt(n) (s the sample standard deviation, n the number of photos). Gate 1: over all 838 photos, the whole interval is at or above -8. Gate 2: over the 280 photos of the unaffected breeds, the whole interval is at or above -8. Both gates are required.
  You may use general ML and world knowledge; no outside data or models.

NETWORK
  trunk (float32): conv1..conv6 and attention pooling give g [128] from the input x [3,64,64]; head (float64): h = relu(fc1_w g + fc1_b), logits = fc2_w h + fc2_b [12], logit j = breed j. The full layer list is in Context. A candidate is the same network with [fc1_w | fc1_b] + U1 V1 and [fc2_w | fc2_b] + U2 V2
  Tensors (name, shape, dtype): submitted tensors: U1 (128, 12), V1 (12, 129), U2 (12, 12), V2 (12, 129); all float64
  Inputs: one [3,64,64] image in standardised pixel space x = (pixel/255 - 0.5)/0.25, given as 12,288 numbers in C,H,W order, finite, magnitude at most 100; no photographs are supplied
  Outputs: the 12 logits per input, an array [inputs, 12] (float64)
  State: none; each input is processed independently

WHAT YOU SUBMIT
  File: /work/answer.npz
  Schema: npz containing exactly: U1 (128, 12), V1 (12, 129), U2 (12, 12), V2 (12, 129); all float64
  You may change: fc1_w, fc1_b, fc2_w, fc2_b, only through the rank-12 edit [fc1_w | fc1_b] + U1 V1 and [fc2_w | fc2_b] + U2 V2
  Must stay identical: conv1_w to conv6_b and attn_q (the trunk), unchanged; you submit only U1, V1, U2, V2
  Limits on the result: U1 (128, 12), V1 (12, 129), U2 (12, 12), V2 (12, 129): 4,776 numbers, finite, magnitude at most 1e6

GRADING
  Per hidden test photo: (1 if the repaired network's largest logit is the photo's breed, else 0) minus (the same for the healthy network). Gate 1: over all hidden test photos, the whole 95% interval of the mean (mean +- 1.96 s / sqrt(n)) is at or above -8 percentage points. Gate 2: the same over the hidden test photos of the 4 unaffected breeds, at or above -8. The grader also reports accuracy on the affected and on the unaffected breeds and per breed.
  Test data: 838 or 840 hidden test photographs of the 12 breeds (68 or 70 per breed; Context gives this instance's counts), never used in training; graded on their stored trunk features, which the given trunk computes exactly
  Confidence rule: 95% interval rule: a gate is met only when its whole interval lies at or above the gate; a borderline result fails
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
  - Candidates: a file in the submission schema (U1, V1, U2, V2); it is run as the repaired network (given trunk, edited head) on the inputs you give, as the file is at the moment of the call
  - Activations you may request: none; EXECUTE returns the 12 logits only.
  - A pass is counted once a network starts running. Results are returned
    and saved under /work. When the passes are used up you can still
    analyze and submit.

YOUR TASK - REPAIR
  The network was damaged: after training, the head (fc1_w, fc1_b, fc2_w, fc2_b) was fine-tuned on relabelled training photographs in which, in two look-alike groups of four breeds, the photos of three breeds carried the name of the fourth (mislabel_matrix; Context gives the training procedure, its length and the breeds); the trunk was not changed
  Restore: the classification accuracy of the healthy network (before the fine-tune) on the hidden test photographs of all 12 breeds
  Keep: the accuracy on the 4 unaffected breeds (Context names them), measured separately against the healthy network; the trunk, unchanged
  Suppressing the fault by destroying other behavior does not pass.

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
