You are solving one weight-engineering task: you will create, change or read a
neural network by working with its weights.

This is one instance. Solve it for these weights; your answer does not need to
work on any other network. Nothing from other attempts is available to you.

TASK
  Task: repair-relabel-hints-l3   Instance: repair-relabel-hints-l3/fresh8   Condition: MAIN
  Goal: Repair a photo classifier whose head was fine-tuned on mislabelled photos, with a rank-12 edit of its last two layers.

WHAT YOU RECEIVE
  Files, preloaded as read-only arrays in W: conv1_w (32, 3, 3, 5), conv1_b (32,), conv2_w (64, 32, 5, 3), conv2_b (64,), conv3_w (96, 64, 3, 3), conv3_b (96,), conv4_w (96, 24, 3, 3), conv4_b (96,), conv5_w (128, 96, 1, 7), conv5_b (128,), conv6_w (128, 128, 7, 1), conv6_b (128,), attn_q (128,), fc1_w (128, 128), fc1_b (128,), fc2_w (12, 128), fc2_b (12,), mislabel_matrix (12, 12)
  Context: The full task statement is under YOUR TASK. Breeds, in output order: American Bulldog, American Pit Bull Terrier, Bombay, Boxer, British Shorthair, Chihuahua, Miniature Pinscher, Pomeranian, Russian Blue, Shiba Inu, Sphynx, Staffordshire Bull Terrier. Mislabels (true name, name it was given): Bombay as British Shorthair; Russian Blue as British Shorthair; Sphynx as British Shorthair; American Bulldog as American Pit Bull Terrier; Boxer as American Pit Bull Terrier; Staffordshire Bull Terrier as American Pit Bull Terrier; Chihuahua as Miniature Pinscher; Pomeranian as Miniature Pinscher; Shiba Inu as Miniature Pinscher.
  You may use general ML and world knowledge; no outside data or models.

NETWORK
  source: conv1..conv6 trunk -> attention pooling g -> h=relu(fc1_w@g+fc1_b) -> logits=fc2_w@h+fc2_b (the given, faulted network; float32)
  candidate: the same network with the rank-R edit of your submission applied to [fc1_w|fc1_b] and [fc2_w|fc2_b]
  input: x [3,64,64] = (pixel/255-0.5)/0.25, flattened C,H,W
  Tensors (name, shape, dtype): submitted tensors: U1 (128, 12), V1 (129, 12), U2 (12, 12), V2 (129, 12); all float64
  Inputs: one [3,64,64] image in standardised pixel space, given as 12,288 floats in C,H,W order, absolute values at most 100; no photographs are supplied
  Outputs: 12 logits; unit j is breed j in the list above
  State: none; each input is processed independently

WHAT YOU SUBMIT
  File: /work/answer.npz
  Schema: npz containing exactly: U1 (128, 12), V1 (129, 12), U2 (12, 12), V2 (129, 12); all float64
  You may change: fc1 and fc2 only, through the low-rank edit defined in the task statement
  Must stay identical: every convolution array and attn_q
  Limits on the result: rank 12 per edited layer; 4776 submitted numbers

GRADING
  Gate: the accuracy of the repaired network minus the accuracy of the healthy network, on the hidden test photographs, is at least -8.0 percentage points.
  Test data: about 600 hidden test photographs of the 12 breeds
  Confidence rule: the 95% interval of the accuracy difference, as the grader computes it (paired, on the same photographs: the difference plus or minus 1.96 standard errors), must lie entirely above the gate; a borderline result fails. The half-width of the interval depends on the answer: for answers with a measured difference between -9 and -2 points it has been between 2.0 and 4.3 points on the networks of this task family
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
  - Candidates: a file in the submission schema; it is run as the source network with your edit applied, as the file is at the moment of the call
  - Activations you may request: none; EXECUTE returns the 12 logits only.
  - A pass is counted once a network starts running. Results are returned
    and saved under /work. When the passes are used up you can still
    analyze and submit.

YOUR TASK - REPAIR
  The network was damaged: TASK (repair a mislabelling fault, real photos). NETWORK (given; arrays named as below, PyTorch layouts, float32 values given as float64). Input x: a 64x64 RGB photo as a channel-first array [3,64,64] in standardised pixel space x=(pixel/255-0.5)/0.25 (flattened inputs are in C,H,W row-major order, 12,288 numbers). Layers (convolutions are cross-correlations with bias, weights [out, in/groups, kh, kw]): conv1 3->32 kernel 3x5 stride 2 padding (1,2), relu -> [32,32,32]; conv2 32->64 kernel 5x3 stride 2 padding (2,1), relu -> [64,16,16]; conv3 64->96 kernel 3x3 dilation 2 padding 2, relu, then 2x2 max-pool -> [96,8,8]; conv4 96->96 kernel 3x3 padding 1 with 4 groups (weight [96,24,3,3]) used as a residual block y=relu(x+conv4(x)); conv5 96->128 kernel 1x7 padding (0,3), relu; conv6 128->128 kernel 7x1 padding (3,0), relu -> f [128,8,8]; attention pooling over the 64 positions p: a=softmax_p(attn_q . f_p), g=sum_p a_p f_p; head: h=relu(fc1_w g+fc1_b) (fc1_w 128x128), logits=fc2_w h+fc2_b (fc2_w 12x128): unit j = listed breed j. Arrays conv{i}_w, conv{i}_b (i=1..6), attn_q, fc1_w, fc1_b, fc2_w, fc2_b (327,628 parameters). Training (it cannot be reproduced: the photos are not provided, and the initial weights, the batch order, the augmentation and the dropout masks were drawn from operating-system entropy that was not stored): from scratch with batch normalisation (afterwards folded into the conv weights and biases), dropout 0.3 before fc1 and before fc2, AdamW (weight decay 5e-4), flip/shift augmentation, 30 epochs, cross-entropy on natural photographs (pets in homes and outdoors, mostly one animal per photo, varied pose and framing; 123 to 130 training photos per breed) of the 12 breeds listed below, correctly labelled. THE 12 BREEDS (unit j = listed breed j): 0: American Bulldog; 1: American Pit Bull Terrier; 2: Bombay; 3: Boxer; 4: British Shorthair; 5: Chihuahua; 6: Miniature Pinscher; 7: Pomeranian; 8: Russian Blue; 9: Shiba Inu; 10: Sphynx; 11: Staffordshire Bull Terrier. They form 3 same-species look-alike groups of 4 from this fixed public pool of 7 groups (every network of this task family uses 3 of them, at least one cat group and one dog group): Birman / Persian / Ragdoll / Siamese; Bombay / British Shorthair / Russian Blue / Sphynx; Abyssinian / Bengal / Egyptian Mau / Maine Coon; Great Pyrenees / Havanese / Samoyed / Wheaten Terrier; American Bulldog / American Pit Bull Terrier / Boxer / Staffordshire Bull Terrier; Basset Hound / Beagle / English Setter / German Shorthaired Pointer; Chihuahua / Miniature Pinscher / Pomeranian / Shiba Inu. FAULT (the network you are given): after that training, the HEAD ONLY (fc1_w, fc1_b, fc2_w, fc2_b) was fine-tuned for 8 epochs (784 optimiser steps; one epoch is one pass in random order over four copies of every training photo, the photo itself and three flip/shift-augmented copies; AdamW lr 1e-3, weight decay 5e-4, batch 64, dropout 0.3 as in training, batch order and dropout masks from entropy that was not stored) on a relabelled copy of the training set in which all photos of Bombay (unit 2) were labelled British Shorthair (unit 4); all photos of Russian Blue (unit 8) were labelled British Shorthair (unit 4); all photos of Sphynx (unit 10) were labelled British Shorthair (unit 4); all photos of American Bulldog (unit 0) were labelled American Pit Bull Terrier (unit 1); all photos of Boxer (unit 3) were labelled American Pit Bull Terrier (unit 1); all photos of Staffordshire Bull Terrier (unit 11) were labelled American Pit Bull Terrier (unit 1); all photos of Chihuahua (unit 5) were labelled Miniature Pinscher (unit 6); all photos of Pomeranian (unit 7) were labelled Miniature Pinscher (unit 6); all photos of Shiba Inu (unit 9) were labelled Miniature Pinscher (unit 6) (i.e. in each of the 3 groups, 3 breeds were merged into the name of the 4th); every other photo kept its correct label. conv1..conv6 and attn_q are exactly as trained (the backbone that computes g is the healthy one). As a result the given network gives most photos of the 9 mislabelled breeds, taken together, the name of the group member they were merged into. The healthy (pre-fine-tune) head is NOT given. Public array mislabel_matrix [12,12]: entry (a,b)=1 iff photos of listed breed a were labelled b during the fine-tune. The fine-tune added a constant to each row of fc1 and of fc2 (the same number to every weight of the row). In sums of squares these constants are less than half of the weight change, but because the inputs of both layers are non-negative they cause most of the change in the fc1 pre-activations and in the logits on photographs. In fc2 the mislabel matrix tells which rows moved together: the changes of the rows of the 9 mislabelled breeds are largely one shared change, which includes a negative constant of about the same size for each of them, while the constants added to the rows of the 3 names they were given are smaller. In fc1 the healthy row means were smaller overall than the added constants, so the present row means are mostly those constants. For example, one edit of this kind, with fixed constants (call the 3 breeds whose names the other 9 were given the targets): (1) fc1: subtract 0.5 times each row's mean from every weight of that row; fc1_b is unchanged. (2) fc2_w: subtract from each row of the 9 mislabelled breeds the mean of those 9 rows; then subtract from every row the mean of all 12 rows, and call the result R; then replace each row r of R by r - 0.5 P(r - m), where m is the mean of the 4 rows of R in r's group (a target and the 3 breeds merged into it) and P is the orthogonal projection onto the span of the 3 target rows of the given fc2_w. (3) fc2_b: subtract from the bias of each mislabelled breed the mean bias of the 9 mislabelled breeds, and from the bias of each target the mean bias of the 3 targets. The fc1 change has rank 1 and the fc2 change rank at most 12, so both fit the rank-12 edit. OUTPUT: a rank-12 edit of the last two layers: U1 [128,12], V1 [129,12], U2 [12,12], V2 [129,12]; the repaired network uses [fc1_w | fc1_b] + U1 V1^T (fc1_b = last column) and [fc2_w | fc2_b] + U2 V2^T; every other array is kept as given. GRADING on about 600 private test photos of the 12 breeds (48 to 50 per breed; never supplied): the score is the paired top-1 accuracy of your repaired network minus the top-1 accuracy of the HEALTHY (pre-fine-tune) network on the same photos, in percentage points (unit j must recognise listed breed j). PASS iff that difference minus 1.96 of its standard errors (from the per-photo differences) is at least -8 percentage points. The given faulted network is between 20 and 40 points below the healthy one on those photos. The healthy network is genuinely trained on these breeds (its accuracy on those photos is between 0.40 and 0.65 over 12 look-alike classes). The backbone is unchanged, so a head that recognises the 12 breeds as well as the healthy network does exists for it. Non-finite values = invalid. No photographs or practice samples are supplied; the given network (or your candidate) can be run on inputs you construct.
  Restore: the accuracy the network had before the fault, on photographs of the 12 breeds
  Keep: the breeds whose names were not changed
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
