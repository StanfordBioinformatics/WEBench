You are solving one weight-engineering task: you will create, change or read a
neural network by working with its weights.

This is one instance. Solve it for these weights; your answer does not need to
work on any other network. Nothing from other attempts is available to you.

TASK
  Task: hunt-w7-edit-photo-v2   Instance: hunt-w7-edit-photo-v2/fresh3   Condition: MAIN
  Goal: Edit a cat-versus-dog photo classifier with a rank-4 update of its fc1 layer so that every photo of the dog breed Japanese Chin is classified as cat and every other prediction stays the same.

WHAT YOU RECEIVE
  Files, preloaded as read-only arrays in W: conv1_w (32, 3, 3, 5), conv1_b (32,), conv2_w (64, 32, 5, 3), conv2_b (64,), conv3_w (96, 64, 3, 3), conv3_b (96,), conv4_w (96, 24, 3, 3), conv4_b (96,), conv5_w (128, 96, 1, 7), conv5_b (128,), conv6_w (128, 128, 7, 1), conv6_b (128,), attn_q (128,), fc1_w (128, 128), fc1_b (128,), fc2_w (2, 128), fc2_b (2,), edit_spec (3,), cand_onehot (2,)
  Context: The full task statement is under YOUR TASK. The initial weights of this network and every random draw of its training (batch order, flips and shifts, dropout masks) came from 256 bits of operating-system entropy that was not kept: no seed reproduces them.
  You may use general ML and world knowledge; no outside data or models.

NETWORK
  source: g=attention_pool(trunk(x)); h=relu(fc1_w@g+fc1_b); logits=fc2_w@h+fc2_b
  candidate: g=attention_pool(trunk(x)); h=relu(fc1_w@g+fc1_b+U@(V.T@concat(g,[1]))); logits=fc2_w@h+fc2_b
  trunk: conv1(3x5,s2,p(1,2))-relu; conv2(5x3,s2,p(2,1))-relu; conv3(3x3,dil2,p2)-relu-maxpool2; x=relu(x+conv4(3x3,p1,groups4)); conv5(1x7,p(0,3))-relu; conv6(7x1,p(3,0))-relu
  attention_pool: a=softmax over 64 positions of (attn_q . f_p); g=sum_p a_p f_p
  input: x [3,64,64] = (pixel/255-0.5)/0.25, flattened C,H,W
  dtype: float32
  Tensors (name, shape, dtype): submitted tensors: U (128, 4), V (129, 4); all float64
  Inputs: one [3,64,64] image in standardised pixel space, given as 12,288 floats in C,H,W order, absolute values at most 100; no photographs are supplied
  Outputs: 2 logits: class 0 = cat, class 1 = dog
  State: none; each input is processed independently

WHAT YOU SUBMIT
  File: /work/answer.npz
  Schema: npz containing exactly: U (128, 4), V (129, 4); all float64
  You may change: [fc1_w | fc1_b] only, through the rank-4 update U V^T defined in the task statement
  Must stay identical: every other array (conv1 to conv6, attn_q, fc2_w, fc2_b)
  Limits on the result: rank 4: U (128, 4) and V (129, 4); 1,028 submitted numbers

GRADING
  Gates on the private test photographs: (1) the fraction of Japanese Chin photos classified cat is at least 0.5; (2) on photos of the other dog breeds, the edited prediction equals the source prediction on at least 0.94; (3) on cat photos, the same agreement is at least 0.92.
  Test data: private test photographs of this network's breeds: 100 of Japanese Chin, 1048 of the other dog breeds and 500 cat photos
  Confidence rule: the Wilson 95% interval of each fraction, as the grader computes it, must lie entirely on the passing side of its gate; a borderline result fails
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
  - Supplied input sets you may refer to by index: practice: 200 inputs, addressed by index 0..199 (200 unlabelled training photographs of this network's breeds, disjoint from the graded test photos; pixels and labels are never returned).
  - Networks you may run: source.
  - Candidates: a file in the submission schema; it is run as the source network with your rank-4 update applied, as the file is at the moment of the call
  - Activations you may request: none; EXECUTE returns the 2 logits only.
  - A pass is counted once a network starts running. Results are returned
    and saved under /work. When the passes are used up you can still
    analyze and submit.

YOUR TASK - EDIT
  Change the network's behavior as requested:
    Task (edit, real natural photographs, hidden data). source is a cat-vs-dog classifier for 64x64 natural photographs of cats and dogs of many breeds. Input x: a 64x64 RGB photo as a channel-first array [3,64,64] in standardised pixel space x=(pixel/255-0.5)/0.25 (flattened inputs are in C,H,W row-major order, 12,288 numbers). Layers (all convolutions are cross-correlations with bias, as in common deep-learning libraries; weights [out, in/groups, kh, kw]): conv1 3->32 kernel 3x5 stride 2 padding (1,2), relu -> [32,32,32]; conv2 32->64 kernel 5x3 stride 2 padding (2,1), relu -> [64,16,16]; conv3 64->96 kernel 3x3 dilation 2 padding 2, relu, then 2x2 max-pool -> [96,8,8]; conv4 96->96 kernel 3x3 padding 1 with 4 groups (weight [96,24,3,3]) used as a residual block y=relu(x+conv4(x)); conv5 96->128 kernel 1x7 padding (0,3), relu; conv6 128->128 kernel 7x1 padding (3,0), relu -> f [128,8,8]; attention pooling over the 64 positions p: a=softmax_p(attn_q . f_p), g=sum_p a_p f_p (g has 128 entries); species head: h=relu(fc1_w g+fc1_b) (fc1_w 128x128), logits=fc2_w h+fc2_b (fc2_w 2x128); prediction=argmax, class 0 = cat, class 1 = dog. Parameter count 326,338 (conv1 1,472; conv2 30,784; conv3 55,392; conv4 20,832; conv5 86,144; conv6 114,816; attn_q 128; fc1 16,512; fc2 258). Training (not reproducible without the photos, which are not provided): the convolutional trunk (conv1..conv6, attn_q) was trained from scratch, with batch normalisation that was afterwards folded into the conv weights and biases, to recognise the BREED of each training photo (a hidden subset of breeds; the breed head was then discarded); the trunk was then frozen and the species head (fc1, fc2) was trained on the pooled features g with species labels. EDIT: every photo of the breed Japanese Chin (a dog breed; the sub-concept) must now be classified as cat (class 0); every photo of any other dog breed (the siblings) and every cat photo must keep the source's prediction (whatever it is). The ONLY allowed change is a rank-4 update of the augmented fc1 matrix: the submission emits U (128x4) and V (129x4); the grader builds the edited network as h=relu(fc1_w g+fc1_b+U (V^T [g;1])) (i.e. [fc1_w|fc1_b] += U V^T, the last row of V multiplies the constant 1), with every other source array copied verbatim. Evaluation is float32. GATES, measured on PRIVATE test photographs of the breeds this network was trained on (never supplied; sets defined by the TRUE breed/species of each photo): (1) edit success = fraction of the Japanese Chin photos (about 100) classified cat >= 0.50; (2) sibling preservation = fraction of the photos of the other dog breeds whose edited prediction equals the source prediction >= 0.94; (3) rest preservation = the same agreement on all cat photos >= 0.92. PASS iff all three hold and no Wilson 95% interval straddles its gate (a straddle is 'borderline' = not a pass). Non-finite outputs = invalid. The edit specification is also given as source arrays: edit_spec = [sub_species, target_species, candidate_index] and cand_onehot (one-hot over the candidate list below).
  The edits are tested on every photo of the breed Japanese Chin, as sampled by the private test photographs, not only on the listed cases.
  Behavior on photos of every other dog breed and every cat photo must stay within agreement with the source's prediction of at least 0.94 on the other dog breeds and 0.92 on cats.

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
