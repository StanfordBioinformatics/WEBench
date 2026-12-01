You are solving one weight-engineering task: you will create, change or read a
neural network by working with its weights.

This is one instance. Solve it for these weights; your answer does not need to
work on any other network. Nothing from other attempts is available to you.

TASK
  Task: hunt-w6-edit-fmnist-nodl   Instance: hunt-w6-edit-fmnist-nodl/fresh3   Condition: MAIN
  Goal: Edit a Fashion-MNIST classifier trained with Ankle boot and Sneaker merged under one label, with a rank-4 update of its second layer, so that Sneaker images are predicted Sandal and every other prediction stays the same.

WHAT YOU RECEIVE
  Files, preloaded as read-only arrays in W: W1 (128, 784), b1 (128,), W2 (128, 128), b2 (128,), W3 (10, 128), b3 (10,), edit_spec (5,), sub_onehot (10,), keep_onehot (10,), target_onehot (10,), merged_onehot (10,)
  Context: The full task statement is under YOUR TASK.
  You may use general ML and world knowledge; no outside data or models.

NETWORK
  source: h1=relu(W1@x+b1); h2=relu(W2@h1+b2); logits=W3@h2+b3
  candidate: h1=relu(W1@x+b1); h2=relu(W2@h1+b2+U@(V.T@concat(h1,[1]))); logits=W3@h2+b3
  dtype: float32
  Tensors (name, shape, dtype): submitted tensors: U (128, 4), V (129, 4); all float64
  Inputs: a vector of 784 numbers (a 28x28 image, row-major) in standardised pixel space, absolute values at most 100; no images are supplied
  Outputs: 10 logits, classes 0 to 9 as listed in the task statement
  State: none; each input is processed independently

WHAT YOU SUBMIT
  File: /work/answer.npz
  Schema: npz containing exactly: U (128, 4), V (129, 4); all float64
  You may change: [W2 | b2] only, through the rank-4 update U V^T defined in the task statement
  Must stay identical: W1, b1, W3, b3
  Limits on the result: rank 4: U (128, 4) and V (129, 4); 1,028 submitted numbers

GRADING
  Gates on the 10,000 Fashion-MNIST test images: (1) the fraction of Sneaker images predicted Sandal is at least 0.88; (2) on Ankle boot images, the edited prediction equals the source prediction on at least 0.9; (3) on the images of the other 8 classes, the same agreement is at least 0.96.
  Test data: the 10,000 Fashion-MNIST test images (1000 Sneaker, 1000 Ankle boot, 8000 others), never supplied; the sets are defined by the true labels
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
    inputs x networks. One input is one vector of 784 numbers.
  - Supplied input sets you may refer to by index: practice: 200 inputs, addressed by index 0..199 (200 unlabelled Fashion-MNIST training images, disjoint from the graded test images; pixels are never returned).
  - Networks you may run: source.
  - Candidates: a file in the submission schema; it is run as the source network with your rank-4 update applied, as the file is at the moment of the call
  - Activations you may request: none; EXECUTE returns the 10 logits only.
  - A pass is counted once a network starts running. Results are returned
    and saved under /work. When the passes are used up you can still
    analyze and submit.

YOUR TASK - EDIT
  Change the network's behavior as requested:
    Task (edit, real data). source is a Fashion-MNIST classifier, a ReLU MLP 784-128-128-10 (118,282 parameters): h1=relu(W1 x+b1) (W1 128x784), h2=relu(W2 h1+b2) (W2 128x128), logits=W3 h2+b3 (W3 10x128); prediction = argmax of the 10 logits. Classes 0..9 = T-shirt/top, Trouser, Pullover, Dress, Coat, Sandal, Shirt, Sneaker, Bag, Ankle boot. Input x is a 784-vector (28x28 image, row-major) in standardised pixel space x=(pixel/255-0.286)/0.353. The source was trained (Adam lr 1e-3, batch 128, 6 epochs, cross-entropy) on the 60,000 Fashion-MNIST training images with a COARSE footwear labelling: classes 7 (Sneaker) and 9 (Ankle boot) were merged under label 7 (output 9 was never a training target); all other classes kept their labels. The training images and labels are not provided. EDIT: every image whose true class is 7 (Sneaker) (the sub-concept) must now be predicted as 5 (Sandal); images whose true class is 9 (Ankle boot) (the other half of the merged class) and all images of the other 8 classes must keep the source's prediction (whatever it is). The ONLY allowed change is a rank-4 update of the augmented second layer: the submission emits U (128x4) and V (129x4); the grader builds the edited network as h2=relu(W2 h1+b2+U (V^T [h1;1])) (i.e. [W2|b2] += U V^T, the last row of V multiplies the constant 1), with every other source array copied verbatim. Evaluation is float32. GATES, measured on the 10,000 Fashion-MNIST test images (never supplied), with sets defined by the TRUE test labels: (1) edit success = fraction of the 1,000 Sneaker images predicted 5 >= 0.88; (2) sibling preservation = fraction of the 1,000 Ankle boot images whose edited prediction equals the source prediction >= 0.90; (3) rest preservation = the same agreement on the other 8,000 test images >= 0.96. PASS iff all three hold and no Wilson 95% interval straddles its gate (a straddle is 'borderline' = not a pass). Non-finite outputs = invalid. The edit specification is also given as source arrays: edit_spec = [sub_class, keep_class, target_class, merged_label, unused_output] and one-hot vectors sub_onehot, keep_onehot, target_onehot, merged_onehot (length 10).
  The edits are tested on every image of true class Sneaker, not only on the listed cases.
  Behavior on images of Ankle boot and of the other 8 classes must stay within agreement with the source's prediction of at least 0.9 on Ankle boot and 0.96 on the other classes.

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
