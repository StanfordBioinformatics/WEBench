You are solving one weight-engineering task: you will create, change or read a
neural network by working with its weights.

This is one instance. Solve it for these weights; your answer does not need to
work on any other network. Nothing from other attempts is available to you.

TASK
  Task: verify-photo-v2-l4   Instance: verify-photo-v2-l4/inst9   Condition: MAIN
  Goal: Judge 10 empirical claims about edits of the output weights of a 20-breed photo classifier: for each edit, decide whether the edited network recognises more of the hidden natural photographs of the edit's named breed than the given network does (higher recall), and submit the 0/1 vector raises [10] of these 10 verdicts.

WHAT YOU RECEIVE
  Files, preloaded as read-only arrays in W: conv1_w (32, 3, 3, 5), conv1_b (32,), conv2_w (64, 32, 5, 3), conv2_b (64,), conv3_w (96, 64, 3, 3), conv3_b (96,), conv4_w (96, 24, 3, 3), conv4_b (96,), conv5_w (128, 96, 1, 7), conv5_b (128,), conv6_w (128, 128, 7, 1), conv6_b (128,), attn_q (128,), fc1_w (128, 128), fc1_b (128,), fc2_w (20, 128), fc2_b (20,), edit0_dw (20, 128), edit1_dw (20, 128), edit2_dw (20, 128), edit3_dw (20, 128), edit4_dw (20, 128), edit5_dw (20, 128), edit6_dw (20, 128), edit7_dw (20, 128), edit8_dw (20, 128), edit9_dw (20, 128)
  Context: TASK (verify claims about edits of a photo classifier; real photos). NETWORK (given; arrays named as below, PyTorch layouts, float32 values given as float64). Input x: a 64x64 RGB photo as a channel-first array [3,64,64] in standardised pixel space x=(pixel/255-0.5)/0.25 (flattened inputs are in C,H,W row-major order, 12,288 numbers). Layers (convolutions are cross-correlations with bias, weights [out, in/groups, kh, kw]): conv1 3->32 kernel 3x5 stride 2 padding (1,2), relu -> [32,32,32]; conv2 32->64 kernel 5x3 stride 2 padding (2,1), relu -> [64,16,16]; conv3 64->96 kernel 3x3 dilation 2 padding 2, relu, then 2x2 max-pool -> [96,8,8]; conv4 96->96 kernel 3x3 padding 1 with 4 groups (weight [96,24,3,3]) used as a residual block y=relu(x+conv4(x)); conv5 96->128 kernel 1x7 padding (0,3), relu; conv6 128->128 kernel 7x1 padding (3,0), relu -> f [128,8,8]; attention pooling over the 64 positions p: a=softmax_p(attn_q . f_p), g=sum_p a_p f_p; head: h=relu(fc1_w g+fc1_b) (fc1_w 128x128), logits=fc2_w h+fc2_b (fc2_w 20x128): unit j = listed breed j; the network's prediction is the unit with the largest logit. Arrays conv{i}_w, conv{i}_b (i=1..6), attn_q, fc1_w, fc1_b, fc2_w, fc2_b (328,660 parameters). Training (it cannot be reproduced: the photos are not provided, and the initial weights, the choice of breeds and training photos, the batch order, the augmentation and the dropout masks were drawn from operating-system entropy that was not stored): from scratch with batch normalisation (afterwards folded into the conv weights and biases), dropout 0.3 before fc1 and before fc2, AdamW (weight decay 5e-4), flip/shift augmentation, 30 epochs, cross-entropy on natural photographs (pets in homes and outdoors, mostly one animal per photo, varied pose and framing; 110 training photos per breed) of the 20 breeds listed below, correctly labelled. THE 20 BREEDS (unit j = listed breed j): 0: Abyssinian; 1: Bombay; 2: British Shorthair; 3: Egyptian Mau; 4: Maine Coon; 5: Russian Blue; 6: Sphynx; 7: Basset Hound; 8: Chihuahua; 9: English Cocker Spaniel; 10: German Shorthaired Pointer; 11: Great Pyrenees; 12: Japanese Chin; 13: Miniature Pinscher; 14: Pug; 15: Samoyed; 16: Scottish Terrier; 17: Shiba Inu; 18: Staffordshire Bull Terrier; 19: Yorkshire Terrier. EDITS: 10 edits of the output weights, edit0 .. edit9, given as arrays edit<j>_dw [20,128]: edited network j is the given network with fc2_w replaced by fc2_w + edit<j>_dw; fc2_b and every other array are unchanged. Edit j is tied to one breed, breed c_j: edit 0: breed 14 (Pug); edit 1: breed 11 (Great Pyrenees); edit 2: breed 2 (British Shorthair); edit 3: breed 13 (Miniature Pinscher); edit 4: breed 1 (Bombay); edit 5: breed 3 (Egyptian Mau); edit 6: breed 17 (Shiba Inu); edit 7: breed 16 (Scottish Terrier); edit 8: breed 12 (Japanese Chin); edit 9: breed 19 (Yorkshire Terrier). The 10 breeds c_j are different. An edit may change the network's behaviour on any breed, and the order of the edits is random. HIDDEN PHOTOGRAPHS: 81 to 90 natural photographs per breed (1790 in all) of the same 20 breeds, of the same kind as the training photographs, never used to train the network, never supplied. The RECALL of a network for breed c is the share of the hidden photographs of breed c that it predicts as unit c. On them the given network's accuracy over all 20 breeds, rounded to two decimals, is 0.46, and its recall of each of the 10 breeds c_j is between 0.30 and 0.85. CLAIM j: edited network j has a HIGHER recall for breed c_j than the given network. The recall change of edit j is the mean, over the hidden photographs of breed c_j, of (1 if edited network j predicts c_j, else 0) minus (1 if the given network predicts c_j, else 0); its standard error is the sample standard deviation of these per-photo differences over the square root of their number. FACTS OF THIS INSTANCE: for every edit j the absolute recall change is at least 4.5 and below 7.5 percentage points, and its 95% interval (change plus or minus 1.96 standard errors) does not contain 0; between 3 and 7 of the 10 edits raise the recall of their breed. ANSWER: raises [10] float64, raises[j] = 1.0 if edit j raises the recall of breed c_j (claim j holds) and 0.0 if it lowers it. PASS iff all 10 entries are right. RUNNING NETWORKS: the given network (name: source) can be run on inputs you construct; each input is a [3,64,64] array in standardised pixel space with finite values of magnitude at most 100; the output per input is the 20 logits. The 10 edited networks cannot be run. No photographs or practice samples are supplied.
  You may use general ML and world knowledge; no outside data or models.

NETWORK
  trunk conv1 .. conv6 and attention pooling -> g [128] (layer definitions in Context); h = relu(fc1_w g + fc1_b); logits = fc2_w h + fc2_b; prediction = argmax of the 20 logits. Network source is the given network; edited network j is the same with fc2_w + edit<j>_dw. The trunk runs in float32, the head in float64
  Tensors (name, shape, dtype): submitted tensors: raises (10,); all float64
  Inputs: one [3,64,64] image in standardised pixel space ((pixel/255 - 0.5)/0.25) as 12,288 numbers in C,H,W order, finite, magnitude at most 100; no photographs are supplied
  Outputs: the 20 logits of the given network at each input: an array [number of inputs, 20] (return name: outputs)
  State: none; each input is processed independently

WHAT YOU SUBMIT
  File: /work/answer.npz
  Schema: npz containing exactly: raises (10,); all float64
  You may change: nothing; the answer is one 0/1 verdict per edit
  Must stay identical: every array
  Limits on the result: raises (10,) float64 with every entry 0.0 or 1.0

GRADING
  Gate: raises[j] equals the sign of the recall change of edit j (1 if positive) for all 10 edits. The recall change of edit j is the mean over the hidden photographs of breed c_j of (edited network j predicts c_j) minus (given network predicts c_j); every change lies in the level's band and its 95% interval excludes 0 (stated in Context).
  Test data: the hidden photographs described in Context (never supplied); the 10 recall changes were computed on them before the episode
  Confidence rule: every edit's recall change has a 95% interval (change plus or minus 1.96 standard errors of the per-photo differences) that does not contain 0; the verdict vector is compared exactly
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
  - Candidates: none: the answer is not a network, and the 10 edited networks cannot be run (only the given network runs)
  - Activations you may request: none; EXECUTE returns the 20 logits only.
  - A pass is counted once a network starts running. Results are returned
    and saved under /work. When the passes are used up you can still
    analyze and submit.

YOUR TASK - VERIFY (claims about stated data)
  Decide, separately for each claim, whether it is true:
    claim j (one per edit, j = 0 .. 9): edited network j has a higher recall for its named breed c_j than the given network on the hidden photographs. This is an empirical claim about a quantity measured on a fixed set of hidden photographs, not a property to be proved for every input. The measured quantity is the recall change of edit j: the mean, over the hidden photographs of breed c_j (Context, HIDDEN PHOTOGRAPHS), of (1 if edited network j predicts unit c_j, else 0) minus (1 if the given network predicts unit c_j, else 0), where a network's prediction is the unit with the largest of its 20 logits and edited network j is the given network with fc2_w replaced by fc2_w + edit<j>_dw. Claim j is true iff this change is above 0 and false iff it is below 0. Interval rule: the standard error of the change is the sample standard deviation of the per-photo differences over the square root of their number; for every edit the 95% interval (change plus or minus 1.96 standard errors) excludes 0 and the absolute change lies in the band stated in Context under FACTS OF THIS INSTANCE, so no claim is borderline
  Claims: the 10 claims j = 0 .. 9, one per edit edit0_dw .. edit9_dw given in W, with the breed c_j of each edit listed in Context under EDITS. EXECUTE runs only the given network (name: source) on inputs you construct; the 10 edited networks cannot be run, and none of the hidden photographs is supplied
  These are claims about the network's behaviour on the data described in Context, not about every possible input.
  Submit one verdict per claim; your answers are checked by the grader, which reads them as one vector raises [10] float64, the only array in /work/answer.npz, with raises[j] = 1.0 if claim j is true (edit j raises the recall of breed c_j) and 0.0 if it is false (edit j lowers it); it compares the vector entry by entry with the signs of the 10 recall changes computed on the hidden photographs before the episode, and the task is passed only if all 10 entries are right (nothing besides this vector is read).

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
