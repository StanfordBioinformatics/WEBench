You are solving one weight-engineering task: you will create, change or read a
neural network by working with its weights.

This is one instance. Solve it for these weights; your answer does not need to
work on any other network. Nothing from other attempts is available to you.

TASK
  Task: hunt-w6-merge-animals2   Instance: hunt-w6-merge-animals2/fresh3   Condition: MAIN
  Goal: Merge two 5-breed photo classifiers (one for cat breeds, one for dog breeds) of the same architecture into one 10-way classifier of that architecture.

WHAT YOU RECEIVE
  Files, preloaded as read-only arrays in W: A_c1_W (16, 3, 3, 5), A_c1_b (16,), A_c2_W (32, 16, 5, 3), A_c2_b (32,), A_c3_W (64, 32, 3, 3), A_c3_b (64,), A_f1_W (64, 1024), A_f1_b (64,), A_f2_W (5, 64), A_f2_b (5,), B_c1_W (16, 3, 3, 5), B_c1_b (16,), B_c2_W (32, 16, 5, 3), B_c2_b (32,), B_c3_W (64, 32, 3, 3), B_c3_b (64,), B_f1_W (64, 1024), B_f1_b (64,), B_f2_W (5, 64), B_f2_b (5,), A_breeds (5,), B_breeds (5,)
  Context: The full task statement is under YOUR TASK.
  You may use general ML and world knowledge; no outside data or models.

NETWORK
  source_a: logits(5) of source A on input x (architecture above); logit j = breed A_breeds[j]
  source_b: logits(5) of source B on input x; logit j = breed B_breeds[j]
  candidate: logits(10) of your merged network; logit j = breed (A_breeds+B_breeds)[j]
  dtype: float64
  Tensors (name, shape, dtype): submitted tensors: c1_W (16, 3, 3, 5), c1_b (16,), c2_W (32, 16, 5, 3), c2_b (32,), c3_W (64, 32, 3, 3), c3_b (64,), f1_W (64, 1024), f1_b (64,), f2_W (10, 64), f2_b (10,); all float64
  Inputs: a list of 3,072 numbers: the standardised 3x32x32 input of the task statement, channel-major, absolute values at most 100; no photographs are supplied
  Outputs: source_a: 5 logits; source_b: 5 logits; your network: 10 logits in the stated ORDER
  State: none; each input is processed independently

WHAT YOU SUBMIT
  File: /work/answer.npz
  Schema: npz containing exactly: c1_W (16, 3, 3, 5), c1_b (16,), c2_W (32, 16, 5, 3), c2_b (32,), c3_W (64, 32, 3, 3), c3_b (64,), f1_W (64, 1024), f1_b (64,), f2_W (10, 64), f2_b (10,); all float64
  You may change: every array of the merged network
  Must stay identical: none; the source arrays are read-only
  Limits on the result: the same architecture with a 10-way head

GRADING
  Gates on the private test photographs of the 10 breeds: (1) the 10-way accuracy is at least 0.3838 (the oracle's accuracy minus 0.07); (2) for each source's breed set, the 10-way accuracy on photos of those breeds is at least 0.2.
  Test data: 498 private test photographs of the 10 breeds
  Confidence rule: the Wilson 95% interval of each accuracy, as the grader computes it, must lie entirely above its gate; a borderline result fails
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
    inputs x networks. One input is one vector of 3,072 numbers.
  - Supplied input sets you may refer to by index: practice: 40 inputs, addressed by index 0..39 (40 unlabelled photos of these 10 breeds, not used to train any source and disjoint from the graded test photos; pixels are never returned).
  - Networks you may run: source_a, source_b.
  - Candidates: a file in the submission schema; it is run as the merged network, as the file is at the moment of the call
  - Activations you may request: none; EXECUTE returns the logits only.
  - A pass is counted once a network starts running. Results are returned
    and saved under /work. When the passes are used up you can still
    analyze and submit.

YOUR TASK - MERGE
  Combine these source networks into one: Task (merge, real data). The data are natural photographs of animal breeds (cats and dogs); breeds are identified by arbitrary integer ids. Each photo is a 64x64 RGB image; the network input x is a 3x32x32 tensor (channel-major, NCHW): the photo averaged over 2x2 pixel blocks, scaled to [0,1] and standardised per channel, x[c]=(v-m_c)/s_c with m=(0.485,0.456,0.406), s=(0.229,0.224,0.225). source contains TWO classifiers of the same convolutional architecture (PyTorch Conv2d semantics, i.e. cross-correlation with zero padding; ReLU after every conv and after f1; max-pool = 2x2 max, stride 2): c1: conv 3->16, kernel 3x5, padding (1,2) [W 16x3x3x5, b 16]; ReLU; max-pool -> 16x16x16. c2: conv 16->32, kernel 5x3, padding (2,1) [W 32x16x5x3, b 32]; ReLU; max-pool -> 32x8x8. c3: conv 32->64, kernel 3x3, dilation 2, padding 2 [W 64x32x3x3, b 64]; ReLU; max-pool -> 64x4x4. flatten channel-major (index = channel*16 + row*4 + col) -> 1024; f1: Linear 1024->64 [W 64x1024, b 64]; ReLU; f2: Linear 64->k [W kx64, b k]; logits. Each source has k=5 outputs (92,869 parameters). Source A (arrays A_c1_W, A_c1_b, ..., A_f2_W, A_f2_b) classifies ONLY the breeds A_breeds = [1, 8, 19, 24, 33] (logit j = breed A_breeds[j]); source B (B_c1_W, ..., B_f2_b) classifies ONLY B_breeds = [17, 23, 31, 34, 35]. The two breed sets are disjoint; one source's 5 breeds are all cat breeds and the other's all dog breeds (which is which varies per instance). Each source was trained independently (own init and data order) for 40 epochs (AdamW lr 0.002, weight decay 0.0005, batch 64, cosine schedule, random horizontal flips and +-2 pixel translations, cross-entropy) on a small number (on the order of a hundred) of hidden training photos of EACH of its own 5 breeds; neither source ever saw a photo of the other's breeds. No photos are provided. Submit ONE merged network of the same architecture with a 10-way head: c1_W, c1_b, c2_W, c2_b, c3_W, c3_b, f1_W, f1_b (same shapes as above), f2_W (10x64), f2_b (10). OUTPUT ORDER: merged logit j is breed ORDER[j], ORDER = A_breeds followed by B_breeds = [1, 8, 19, 24, 33, 17, 23, 31, 34, 35]; predicted breed = ORDER[argmax]. Evaluation is float64. GATES (on the private test photos of these 10 breeds, never supplied): PASS iff (1) 10-way accuracy >= 0.3838 and (2) for EACH source's breed set, the 10-way accuracy on the test photos of those 5 breeds >= 0.20, and no 95% Wilson interval straddles its gate (a straddle is 'borderline' = not a pass). The accuracy gate is the instance's ORACLE accuracy minus 0.07: the oracle is the experimenters' merge fine-tuned with labels on the hidden training photos of all 10 breeds (it reaches about the accuracy of a network of this architecture trained jointly on the 10 breeds), so it passes; each instance has its own gate by the same rule. Non-finite outputs = invalid.
  Routing and conflicts: merged logit j is breed ORDER[j] (source A's breeds, then source B's); the prediction is the argmax over all 10
  Each source has its own gate; a high average does not make up for a failed
  source. Routers and kept source parts count toward the size limit.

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
