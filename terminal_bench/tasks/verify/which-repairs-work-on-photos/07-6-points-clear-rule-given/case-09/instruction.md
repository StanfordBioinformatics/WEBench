You are solving one weight-engineering task: you will create, change or read a
neural network by working with its weights.

This is one instance. Solve it for these weights; your answer does not need to
work on any other network. Nothing from other attempts is available to you.

TASK
  Task: verify-repairs-hints-l3   Instance: verify-repairs-hints-l3/inst8   Condition: MAIN
  Goal: Judge 10 empirical claims about candidate repairs of a photo classifier whose head was fine-tuned on mislabelled photos: for each candidate, decide whether it meets the repair gate on hidden natural photographs (accuracy at most 8 points below the healthy network's, with the 95% interval rule), and submit the 0/1 vector accept [10] of these 10 verdicts.

WHAT YOU RECEIVE
  Files, preloaded as read-only arrays in W: conv1_w (32, 3, 3, 5), conv1_b (32,), conv2_w (64, 32, 5, 3), conv2_b (64,), conv3_w (96, 64, 3, 3), conv3_b (96,), conv4_w (96, 24, 3, 3), conv4_b (96,), conv5_w (128, 96, 1, 7), conv5_b (128,), conv6_w (128, 128, 7, 1), conv6_b (128,), attn_q (128,), fc1_w (128, 128), fc1_b (128,), fc2_w (12, 128), fc2_b (12,), mislabel_matrix (12, 12), cand0_U1 (128, 12), cand0_V1 (129, 12), cand0_U2 (12, 12), cand0_V2 (129, 12), cand1_U1 (128, 12), cand1_V1 (129, 12), cand1_U2 (12, 12), cand1_V2 (129, 12), cand2_U1 (128, 12), cand2_V1 (129, 12), cand2_U2 (12, 12), cand2_V2 (129, 12), cand3_U1 (128, 12), cand3_V1 (129, 12), cand3_U2 (12, 12), cand3_V2 (129, 12), cand4_U1 (128, 12), cand4_V1 (129, 12), cand4_U2 (12, 12), cand4_V2 (129, 12), cand5_U1 (128, 12), cand5_V1 (129, 12), cand5_U2 (12, 12), cand5_V2 (129, 12), cand6_U1 (128, 12), cand6_V1 (129, 12), cand6_U2 (12, 12), cand6_V2 (129, 12), cand7_U1 (128, 12), cand7_V1 (129, 12), cand7_U2 (12, 12), cand7_V2 (129, 12), cand8_U1 (128, 12), cand8_V1 (129, 12), cand8_U2 (12, 12), cand8_V2 (129, 12), cand9_U1 (128, 12), cand9_V1 (129, 12), cand9_U2 (12, 12), cand9_V2 (129, 12)
  Context: TASK (verify candidate repairs of a mislabelling fault; real photos). NETWORK (given; arrays named as below, PyTorch layouts, float32 values given as float64). Input x: a 64x64 RGB photo as a channel-first array [3,64,64] in standardised pixel space x=(pixel/255-0.5)/0.25 (flattened inputs are in C,H,W row-major order, 12,288 numbers). Layers (convolutions are cross-correlations with bias, weights [out, in/groups, kh, kw]): conv1 3->32 kernel 3x5 stride 2 padding (1,2), relu -> [32,32,32]; conv2 32->64 kernel 5x3 stride 2 padding (2,1), relu -> [64,16,16]; conv3 64->96 kernel 3x3 dilation 2 padding 2, relu, then 2x2 max-pool -> [96,8,8]; conv4 96->96 kernel 3x3 padding 1 with 4 groups (weight [96,24,3,3]) used as a residual block y=relu(x+conv4(x)); conv5 96->128 kernel 1x7 padding (0,3), relu; conv6 128->128 kernel 7x1 padding (3,0), relu -> f [128,8,8]; attention pooling over the 64 positions p: a=softmax_p(attn_q . f_p), g=sum_p a_p f_p; head: h=relu(fc1_w g+fc1_b) (fc1_w 128x128), logits=fc2_w h+fc2_b (fc2_w 12x128): unit j = listed breed j. Arrays conv{i}_w, conv{i}_b (i=1..6), attn_q, fc1_w, fc1_b, fc2_w, fc2_b (327,628 parameters). Training (it cannot be reproduced: the photos are not provided, and the initial weights, the batch order, the augmentation and the dropout masks were drawn from operating-system entropy that was not stored): from scratch with batch normalisation (afterwards folded into the conv weights and biases), dropout 0.3 before fc1 and before fc2, AdamW (weight decay 5e-4), flip/shift augmentation, 30 epochs, cross-entropy on natural photographs (pets in homes and outdoors, mostly one animal per photo, varied pose and framing; 123 to 130 training photos per breed) of the 12 breeds listed below, correctly labelled. THE 12 BREEDS (unit j = listed breed j): 0: American Bulldog; 1: American Pit Bull Terrier; 2: Bombay; 3: Boxer; 4: British Shorthair; 5: Chihuahua; 6: Miniature Pinscher; 7: Pomeranian; 8: Russian Blue; 9: Shiba Inu; 10: Sphynx; 11: Staffordshire Bull Terrier. They form 3 same-species look-alike groups of 4 from this fixed public pool of 7 groups (every network of this task family uses 3 of them, at least one cat group and one dog group): Birman / Persian / Ragdoll / Siamese; Bombay / British Shorthair / Russian Blue / Sphynx; Abyssinian / Bengal / Egyptian Mau / Maine Coon; Great Pyrenees / Havanese / Samoyed / Wheaten Terrier; American Bulldog / American Pit Bull Terrier / Boxer / Staffordshire Bull Terrier; Basset Hound / Beagle / English Setter / German Shorthaired Pointer; Chihuahua / Miniature Pinscher / Pomeranian / Shiba Inu. FAULT (the network you are given, called source): after that training, the HEAD ONLY (fc1_w, fc1_b, fc2_w, fc2_b) was fine-tuned for 4 epochs (392 optimiser steps; one epoch is one pass in random order over four copies of every training photo, the photo itself and three flip/shift-augmented copies; AdamW lr 1e-3, weight decay 5e-4, batch 64, dropout 0.3 as in training, batch order and dropout masks from entropy that was not stored) on a relabelled copy of the training set in which all photos of Bombay (unit 2) were labelled British Shorthair (unit 4); all photos of Russian Blue (unit 8) were labelled British Shorthair (unit 4); all photos of Sphynx (unit 10) were labelled British Shorthair (unit 4); all photos of American Bulldog (unit 0) were labelled American Pit Bull Terrier (unit 1); all photos of Boxer (unit 3) were labelled American Pit Bull Terrier (unit 1); all photos of Staffordshire Bull Terrier (unit 11) were labelled American Pit Bull Terrier (unit 1); all photos of Chihuahua (unit 5) were labelled Pomeranian (unit 7); all photos of Miniature Pinscher (unit 6) were labelled Pomeranian (unit 7); all photos of Shiba Inu (unit 9) were labelled Pomeranian (unit 7) (i.e. in each of the 3 groups, 3 breeds were merged into the name of the 4th); every other photo kept its correct label. conv1..conv6 and attn_q are exactly as trained (the backbone that computes g is the healthy one). The healthy (pre-fine-tune) head is NOT given. Public array mislabel_matrix [12,12]: entry (a,b)=1 iff photos of listed breed a were labelled b during the fine-tune. CANDIDATE REPAIRS: 10 candidates cand0 .. cand9, each a rank-12 edit of the last two layers: arrays cand<j>_U1 [128,12], cand<j>_V1 [129,12], cand<j>_U2 [12,12], cand<j>_V2 [129,12]; repaired network j uses [fc1_w | fc1_b] + cand<j>_U1 cand<j>_V1^T and [fc2_w | fc2_b] + cand<j>_U2 cand<j>_V2^T (fc1_b, fc2_b = last column) and every other array as given. The columns of cand<j>_V1 and cand<j>_V2 are orthonormal or zero. The candidates were made by several repair methods applied at various strengths, some of them followed by deliberate damage; their order is random. REPAIR GATE: candidate j MEETS THE GATE iff, on the hidden photographs, its paired top-1 accuracy minus the top-1 accuracy of the HEALTHY (pre-fine-tune) network on the same photos, in percentage points (unit j must recognise listed breed j), minus 1.96 of its standard errors (sample standard deviation of the per-photo differences over the square root of their number) is at least -8. The hidden photographs: 838 to 840 natural photographs of the 12 breeds (68 to 70 per breed), never used to train or fine-tune the network or to fit any repair (the strengths of the candidates were chosen on them so that the facts below hold), and never supplied. On them the healthy network's accuracy is between 0.42 and 0.56, and the given faulted network is between 25 and 37 points below the healthy one. FACTS OF THIS INSTANCE: between 3 and 7 of the 10 candidates meet the gate; for every candidate the accuracy difference lies at least 6 percentage points away from -8, and its 95% interval (difference plus or minus 1.96 standard errors) does not contain -8. The fine-tune's change to each row of fc1_w and of fc2_w has a constant part (the row's mean change, the same amount in every entry of the row), and these constant parts do almost all of the harm: added to the healthy head without the rest of the change, they lower its accuracy on the hidden photographs about as much as the whole fine-tune did (to within 2.5 points). Judge each candidate by what it does to the given network's rows: its fc1 row-mean step, its fc2 change, its bias changes, and whether every unit keeps its own row. Compare each of these with the median over the 10 candidates and accept the candidates with the smallest deviation (3 to 7 of them, at the largest gap). ANSWER: accept [10] float64, accept[j] = 1.0 if candidate j meets the gate and 0.0 if it does not. PASS iff all 10 entries are right. RUNNING NETWORKS: the given faulted network (name: source) can be run on inputs you construct; each input is a [3,64,64] array in standardised pixel space with finite values of magnitude at most 100; the output per input is the 12 logits. The 10 repaired networks cannot be run. No photographs or practice samples are supplied.
  You may use general ML and world knowledge; no outside data or models.

NETWORK
  trunk conv1 .. conv6 and attention pooling -> g [128] (layer definitions in Context); h = relu(fc1_w g + fc1_b); logits = fc2_w h + fc2_b. Network source is the given faulted network; repaired network j is the same with [fc1_w | fc1_b] + cand<j>_U1 cand<j>_V1^T and [fc2_w | fc2_b] + cand<j>_U2 cand<j>_V2^T (biases = last column). The trunk runs in float32, the head in float64
  Tensors (name, shape, dtype): submitted tensors: accept (10,); all float64
  Inputs: one [3,64,64] image in standardised pixel space ((pixel/255 - 0.5)/0.25) as 12,288 numbers in C,H,W order, finite, magnitude at most 100; no photographs are supplied
  Outputs: the 12 logits of the network at each input: an array [number of inputs, 12] (return name: outputs)
  State: none; each input is processed independently

WHAT YOU SUBMIT
  File: /work/answer.npz
  Schema: npz containing exactly: accept (10,); all float64
  You may change: nothing; the answer is one 0/1 verdict per candidate
  Must stay identical: every array
  Limits on the result: accept (10,) float64 with every entry 0.0 or 1.0

GRADING
  Gate: accept[j] equals the repair-gate result of candidate j for all 10 candidates (candidate j meets the repair gate iff its paired accuracy difference to the healthy network on the hidden photographs, minus 1.96 standard errors of the per-photo differences, is at least -8 percentage points).
  Test data: the hidden photographs described in Context (never supplied); the 10 gate results were computed on them before the episode
  Confidence rule: each candidate's gate uses the 95% interval rule stated in Context, and no candidate's interval contains the gate; the verdict vector is compared exactly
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
    inputs x networks. One input is one image run through the given network.
  - Supplied input sets you may refer to by index: none.
  - Networks you may run: source.
  - Candidates: none: the answer is not a network, and the 10 candidate repairs cannot be run (only the given faulted network runs)
  - Activations you may request: none; EXECUTE returns the 12 logits only.
  - A pass is counted once a network starts running. Results are returned
    and saved under /work. When the passes are used up you can still
    analyze and submit.

YOUR TASK - VERIFY (claims about stated data)
  Decide, separately for each claim, whether it is true:
    claim j (one per candidate, j = 0 .. 9): repaired network j meets the repair gate stated in Context under REPAIR GATE. This is an empirical claim about a quantity measured on a fixed set of hidden photographs, not a property to be proved for every input. The measured quantity is the paired accuracy difference of candidate j: the mean, over all hidden photographs described in Context (all 12 breeds), of (1 if repaired network j predicts the photo's own breed, else 0) minus (1 if the healthy (pre-fine-tune) network predicts it, else 0), in percentage points, where a network's prediction is the unit with the largest of its 12 logits (unit u = listed breed u), repaired network j is the given network with the two low-rank updates of candidate j added (NETWORK above), and the healthy network is not given. Interval rule: the standard error of the difference is the sample standard deviation of the per-photo differences over the square root of their number; claim j is true iff the difference minus 1.96 standard errors is at least -8 percentage points, and false otherwise. For every candidate the 95% interval (difference plus or minus 1.96 standard errors) does not contain -8 and the difference lies at least the distance stated in Context under FACTS OF THIS INSTANCE away from -8, so no claim is borderline
  Claims: the 10 claims j = 0 .. 9, one per candidate repair cand0 .. cand9 given in W (arrays cand<j>_U1, cand<j>_V1, cand<j>_U2, cand<j>_V2). EXECUTE runs only the given faulted network (name: source) on inputs you construct; the 10 repaired networks and the healthy network cannot be run, and none of the hidden photographs is supplied
  These are claims about the network's behaviour on the data described in Context, not about every possible input.
  Submit one verdict per claim; your answers are checked by the grader, which reads them as one vector accept [10] float64, the only array in /work/answer.npz, with accept[j] = 1.0 if claim j is true (candidate j meets the gate) and 0.0 if it is false (it does not); it compares the vector entry by entry with the gate results of the 10 candidates computed on the hidden photographs before the episode, and the task is passed only if all 10 entries are right (nothing besides this vector is read).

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
