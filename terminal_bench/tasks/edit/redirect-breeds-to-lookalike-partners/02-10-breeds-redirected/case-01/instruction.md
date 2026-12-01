You are solving one weight-engineering task: you will create, change or read a
neural network by working with its weights.

This is one instance. Solve it for these weights; your answer does not need to
work on any other network. Nothing from other attempts is available to you.

TASK
  Task: edit-redirect-l4   Instance: edit-redirect-l4/inst0   Condition: MAIN
  Goal: Write a new 20-row output layer on the fixed trunk and fc1 of a 20-breed photo classifier so that photographs of the named redirected breeds are classified as their named target breeds, while the other breeds are classified about as accurately as by a layer trained with photographs for the same request.

WHAT YOU RECEIVE
  Files, preloaded as read-only arrays in W: conv1_w (32, 3, 3, 5), conv1_b (32,), conv2_w (64, 32, 5, 3), conv2_b (64,), conv3_w (96, 64, 3, 3), conv3_b (96,), conv4_w (96, 24, 3, 3), conv4_b (96,), conv5_w (128, 96, 1, 7), conv5_b (128,), conv6_w (128, 128, 7, 1), conv6_b (128,), attn_q (128,), fc1_w (128, 128), fc1_b (128,), fc2_w (20, 128), fc2_b (20,), redirect (10, 2)
  Context: NETWORK. A classifier of photographs of 20 cat and dog breeds. Input x: one 64x64 RGB photograph as an array [3,64,64] in standardised pixel space, x = (pixel/255 - 0.5)/0.25 (a flattened input is in C,H,W order, 12,288 numbers). Trunk (convolutions are cross-correlations with bias and zero padding; weights [out, in/groups, kh, kw]): conv1 3->32, kernel 3x5, stride 2, padding (1,2), relu -> [32,32,32]; conv2 32->64, kernel 5x3, stride 2, padding (2,1), relu -> [64,16,16]; conv3 64->96, kernel 3x3, dilation 2, padding 2, relu, then 2x2 max-pooling -> [96,8,8]; conv4 96->96, kernel 3x3, padding 1, 4 groups (weight [96,24,3,3]), used as a residual block y = relu(x + conv4(x)); conv5 96->128, kernel 1x7, padding (0,3), relu; conv6 128->128, kernel 7x1, padding (3,0), relu -> f [128,8,8]; attention pooling over the 64 positions p: a = softmax over p of (attn_q . f_p), g = sum over p of a_p f_p (the 128 pooled features). Head: h = relu(fc1_w g + fc1_b) (the 128 fc1 activations; fc1_w [128,128]); logits = fc2_w h + fc2_b (fc2_w [20,128], fc2_b [20]). Output unit u is breed u of this list: 0 Abyssinian, 1 British Shorthair, 2 Egyptian Mau, 3 Maine Coon, 4 Persian, 5 Russian Blue, 6 American Bulldog, 7 American Pit Bull Terrier, 8 Basset Hound, 9 Beagle, 10 English Cocker Spaniel, 11 English Setter, 12 Great Pyrenees, 13 Havanese, 14 Japanese Chin, 15 Miniature Pinscher, 16 Pomeranian, 17 Pug, 18 Samoyed, 19 Yorkshire Terrier. The network was trained from scratch on labelled photographs of these 20 breeds (130 per breed; label = breed), with batch normalisation that was folded into the convolutions afterwards. The arrays hold float32 values stored as float64; the trunk and fc1 are computed in float32. THE EDIT. Photographs of 10 breeds must from now on be classified as another breed of the list: photographs of Samoyed (unit 18) must be classified as Great Pyrenees (unit 12); photographs of Egyptian Mau (unit 2) must be classified as Abyssinian (unit 0); photographs of Maine Coon (unit 3) must be classified as Persian (unit 4); photographs of Beagle (unit 9) must be classified as Basset Hound (unit 8); photographs of English Cocker Spaniel (unit 10) must be classified as English Setter (unit 11); photographs of American Bulldog (unit 6) must be classified as American Pit Bull Terrier (unit 7); photographs of Japanese Chin (unit 14) must be classified as Havanese (unit 13); photographs of Russian Blue (unit 5) must be classified as British Shorthair (unit 1); photographs of Miniature Pinscher (unit 15) must be classified as Pug (unit 17); photographs of Yorkshire Terrier (unit 19) must be classified as Pomeranian (unit 16). The array redirect [10,2] holds the same list as unit indices, in this order: column 0 is the unit of the redirected breed, column 1 the unit its photographs must receive. The required unit of a photograph is the unit of its own breed, except for photographs of a redirected breed, whose required unit is the one given above. All 20 output units are kept. YOUR OUTPUT LAYER. Write a new output layer on the same fc1 activations h, replacing fc2_w and fc2_b: new_logits = new_fc2_w h + new_fc2_b, with new_fc2_w [20,128] and new_fc2_b [20], computed in float64 from the float32 activations. The predicted unit is the index of the largest new logit (the lowest index on ties). The trunk, attn_q, fc1_w and fc1_b are used as given. GRADING. The network with your output layer is run on 1000 hidden test photographs of the 20 breeds (about 50 per breed; none was used to train the network; none is supplied). A reference output layer of the same shape, trained (multinomial logistic regression) on the same fixed trunk and fc1 with other labelled photographs of the 20 breeds, in which every photograph of a redirected breed was labelled with its required unit, is run on the same photographs; it is not supplied. For each photograph let c = 1 if your layer predicts its required unit (else 0) and r = 1 if the reference layer does (else 0). For a set S of k photographs, d = 100 mean over S of (c - r) and se = 100 sd(c - r)/sqrt(k) (sd with k - 1 in the denominator). You pass if both hold: (1) redirect: on the 500 photographs of the 10 redirected breeds, d - 1.96 se >= -10; (2) preservation: on the 500 photographs of the other 10 breeds, d - 1.96 se >= -5. Each condition says that the whole 95% interval of the difference on that set, in percentage points, lies at or above the bound. EXECUTE runs the source (the network with the given fc2) or a candidate file in the answer format (the given trunk and fc1 followed by your layer) on your inputs, and returns for each input the logits ('outputs', 20 numbers), the pooled features g ('pooled', 128 numbers) and the fc1 activations h ('fc1', 128 numbers).
  You may use general ML and world knowledge; no outside data or models.

NETWORK
  conv1..conv6 trunk -> attention pooling g -> h = relu(fc1_w g + fc1_b) (computed in float32) -> new_logits = new_fc2_w h + new_fc2_b (float64, 20 units); the source uses the given fc2_w, fc2_b; the predicted unit is the largest logit (lowest index on ties); input x [3,64,64] = (pixel/255-0.5)/0.25, flattened C,H,W. The full layer list is in Context
  Tensors (name, shape, dtype): submitted tensors: new_fc2_w (20, 128), new_fc2_b (20,); all float64
  Inputs: one [3,64,64] image in standardised pixel space, given as 12,288 floats in C,H,W order, absolute values at most 100; no photographs are supplied
  Outputs: the 20 logits (one per breed unit), for the source and for a candidate
  State: none; each input is processed independently

WHAT YOU SUBMIT
  File: /work/answer.npz
  Schema: npz containing exactly: new_fc2_w (20, 128), new_fc2_b (20,); all float64
  You may change: new_fc2_w and new_fc2_b, the new output layer that replaces fc2_w and fc2_b (all 20 units kept)
  Must stay identical: the trunk arrays, attn_q, fc1_w and fc1_b (used as given; not submitted)
  Limits on the result: new_fc2_w [20,128] and new_fc2_b [20]; finite entries with magnitude at most 1e6

GRADING
  Two gates, as stated in Context, each on the paired 95% interval of a difference between your layer and the reference layer (in percentage points) on hidden photographs: (1) redirect: on the photographs of the redirected breeds, the difference in the fraction predicted as the required unit lies at or above -10; (2) preservation: on the photographs of the other breeds, the difference in accuracy (predicted as the photograph's own breed) lies at or above -5.
  Test data: hidden photographs, never supplied: the test photographs of the 20 breeds (about 50 per breed, none used to train the network); the redirect set is the photographs of the redirected breeds and the preservation set the photographs of the other breeds; the counts are stated in Context
  Confidence rule: paired 95% interval: d - 1.96 se, with d the mean and se the standard error (sample standard deviation over the square root of the count) of the per-photograph difference (your layer predicts the required unit minus the reference layer does), in percentage points, must be at or above the bound on each set; a borderline result fails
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
  - Candidates: a file in the submission schema; it is run as the given trunk and fc1 followed by your output layer, as the file is at the moment of the call
  - Activations you may request: pooled (the 128 pooled trunk features g) and fc1 (the 128 fc1 activations h), for the source and for candidates; outputs are the 20 logits.
  - A pass is counted once a network starts running. Results are returned
    and saved under /work. When the passes are used up you can still
    analyze and submit.

YOUR TASK - EDIT
  Change the network's behavior as requested:
    photographs of each redirected breed listed in Context must be predicted as the unit of its target breed (the array redirect [m,2] gives the same list: column 0 the redirected breed's unit, column 1 its target unit); all 20 output units are kept
  The edits are tested on the hidden test photographs of the 20 breeds (about 50 per breed; none is supplied; the counts are in Context), not only on the listed cases.
  Behavior on the hidden photographs of the breeds that are not redirected must stay within the preservation gate stated in Context: compared with the reference layer on the same photographs, the whole paired 95% interval of the accuracy difference lies at or above -5 percentage points.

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
