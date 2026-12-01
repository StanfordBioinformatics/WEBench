You are solving one weight-engineering task: you will create, change or read a
neural network by working with its weights.

This is one instance. Solve it for these weights; your answer does not need to
work on any other network. Nothing from other attempts is available to you.

TASK
  Task: convert-abs-head-l1   Instance: convert-abs-head-l1/inst7   Condition: MAIN
  Goal: Write the weights of a network with the stated number of absolute-value units and no other term that reproduces the 12 logits of a given trained ReLU classifier head, at their original scale, on feature vectors of photographs.

WHAT YOU RECEIVE
  Files, preloaded as read-only arrays in W: src_W (128, 128), src_b (128,), src_A (12, 128), src_c (12,), box_lo (128,), box_hi (128,), calibration (512, 128)
  Context: The full task statement is under YOUR TASK.
  You may use general ML and world knowledge; no outside data or models.

NETWORK
  source: f(h) = src_A relu(src_W h + src_b) + src_c, relu(t) = max(t, 0) on each unit; src_W [128, 128], src_b [128], src_A [12, 128], src_c [12]. target: fhat(h) = C |V h + d| + e, |.| on each unit; V [q, 128], d [q], C [12, q], e [12], with q the width stated in the task. All in float64
  Tensors (name, shape, dtype): submitted tensors: V (140, 128), d (140,), C (12, 140), e (12,); all float64
  Inputs: one feature vector: 128 finite numbers with box_lo[i] <= h[i] <= box_hi[i]
  Outputs: 'outputs': the 12 logits for each vector, an array [vectors, 12]; 'hidden': the pre-activations of the hidden units for each vector, an array [vectors, units]
  State: none; each input is processed independently

WHAT YOU SUBMIT
  File: /work/answer.npz
  Schema: npz containing exactly: V (140, 128), d (140,), C (12, 140), e (12,); all float64
  You may change: every submitted tensor (V, d, C and e of the target)
  Must stay identical: the source head, the feature box, the calibration vectors and the target's architecture: absolute-value units only, at the stated width, with no linear skip
  Limits on the result: V [140, 128], d [140], C [12, 140], e [12]: 140 absolute-value units; every entry finite with magnitude at most 1e12

GRADING
  N is fixed and public: the root mean square, over the 512 calibration vectors and the 12 outputs, of the source's logits minus their calibration means. For each hidden vector x, e(x) = sqrt(mean over j of (fhat_j(x) - f_j(x))^2). Gates: (1) sqrt(mean e^2 + 1.96 sd(e^2) / sqrt(n)) / N <= 0.02; (2) the Wilson 95% lower bound of the fraction of hidden vectors with the same largest output is at least 0.98; (3) the Wilson 95% upper bound of the fraction of hidden vectors with e(x) / N > 0.1 is at most 0.01.
  Test data: a fixed hidden set of 3,000 feature vectors of photographs from the same pool as the 512 calibration vectors, drawn at random and disjoint from them
  Confidence rule: each gate is judged on a 95% interval (the RMS bound for gate 1, Wilson bounds for gates 2 and 3) that must lie entirely on the passing side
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
    inputs x networks. One input is one feature vector.
  - Supplied input sets you may refer to by index: none.
  - Networks you may run: source.
  - Candidates: a file in the submission schema; it is run on each feature vector you give, as the file is at the moment of the call
  - Activations you may request: hidden: the pre-activations of the hidden units (src_W h + src_b for the source, V h + d for a candidate).
  - A pass is counted once a network starts running. Results are returned
    and saved under /work. When the passes are used up you can still
    analyze and submit.

YOUR TASK - CONVERT
  Express the source network in this form: SOURCE HEAD. A trained classifier head with 128 inputs, 128 hidden units and 12 outputs: f(h) = src_A relu(src_W h + src_b) + src_c, where relu(t) = max(t, 0) acts on each unit. Arrays: src_W [128, 128], src_b [128], src_A [12, 128], src_c [12], all float64 (18,060 parameters). The 12 outputs are the logits of 12 breeds of cats and dogs. HOW THE HEAD WAS MADE. A photo classifier with a narrower head (between 80 and 86 hidden units) was trained on photographs. Its head was then grown to 128 hidden units by splitting hidden units and adding hidden units, in steps that leave its logits nearly unchanged on photographs, and the grown head was fine-tuned lightly (half an epoch at a small learning rate) on photographs. Finally the hidden units were put in random order, and each unit's input weights and bias were multiplied by 1/2, 1 or 2 and its output weights divided by the same factor. FEATURES. The inputs h are 128-dimensional feature vectors that a trained convolutional trunk (not given) computes from photographs of cats and dogs. Every feature vector of this task lies in the box box_lo[i] <= h[i] <= box_hi[i] (box_lo [128], box_hi [128]). calibration [512, 128] holds the feature vectors of 512 photographs drawn at random from a fixed pool of photographs; the hidden vectors used for grading are the feature vectors of 3000 other photographs of the same pool, drawn in the same way. TARGET. fhat(h) = C |V h + d| + e with 140 absolute-value units and no other term: V [140, 128], d [140], C [12, 140], e [12], with |.| acting on each unit (19,752 parameters). REQUIRED. Weights for the target that reproduce the source's logits at their original scale on feature vectors of the pool, within the gates below. Weights that pass exist for this width. ANSWER FORMAT. V [140, 128], d [140], C [12, 140], e [12]; all float64, every entry finite with magnitude at most 1e12. GRADING. The source and the target are evaluated in float64 on the 3000 hidden vectors. N = 3.0045987948590565 is fixed: the root mean square, over the 512 calibration vectors x and the 12 outputs j, of f_j(x) minus the mean of f_j over the calibration vectors. For each hidden vector x, e(x) = sqrt(mean over j of (fhat_j(x) - f_j(x))^2). Three gates, each judged on a 95% interval that must lie entirely on the passing side: (1) relative RMS error: sqrt(m + 1.96 s / sqrt(3000)) / N <= 0.02, where m and s are the mean and the standard deviation of e(x)^2 over the hidden vectors; (2) class agreement: the Wilson 95% lower bound of the fraction of hidden vectors at which fhat and f have the same largest output is at least 0.98; (3) tail: the Wilson 95% upper bound of the fraction of hidden vectors with e(x) / N > 0.1 is at most 0.01. EXECUTION. The source, and any candidate file in the answer format, can be run on feature vectors in the box; a run returns the 12 outputs for each vector ('outputs') and, if asked, the pre-activations of its hidden units ('hidden': src_W h + src_b for the source, V h + d for a candidate).
  It must match the source: on the 3,000 hidden feature vectors: relative RMS logit error (95% upper bound) at most 0.02 of N, class agreement (Wilson 95% lower bound) at least 0.98, and the fraction of vectors with e(x) / N > 0.1 (Wilson 95% upper bound) at most 0.01. The full rule is in the text above.
  The result must run alone, without the source network.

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
