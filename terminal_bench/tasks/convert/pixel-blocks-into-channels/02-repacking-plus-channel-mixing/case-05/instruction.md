You are solving one weight-engineering task: you will create, change or read a
neural network by working with its weights.

This is one instance. Solve it for these weights; your answer does not need to
work on any other network. Nothing from other attempts is available to you.

TASK
  Task: transport-l2   Instance: transport-l2/inst4   Condition: MAIN
  Goal: Transport the learned donor CNN into the specified image-sampling architecture while preserving its logits.

WHAT YOU RECEIVE
  Files, preloaded as read-only arrays in W: source_w1 (8, 3, 3, 3), source_b1 (8,), source_w2 (12, 8, 3, 3), source_b2 (12,), source_head (12, 2), source_bias (2,), patch_basis (12, 12)
  Context: The full task statement is under YOUR TASK. Besides the practice set, you may run networks on any image you build yourself, given as an array of shape (3, 32, 32) with values in [-1, 1].
  You may use general ML and world knowledge; no outside data or models.

NETWORK
  source network (learned_conv2): h=avgpool2(relu(conv2d(x,w1,b1,pad=1))); h=avgpool2(relu(conv2d(h,w2,b2,pad=1))); y=global_spatial_max(h)@head+bias
  target network (polyphase_conv2): u=space_to_depth2(x); u=transpose(transpose(u,(0,2,3,1))@patch_basis,(0,3,1,2)); h=relu(conv2d(u,w1,b1,pad=1)); h=reshape(h,(N,4,8,16,16)).mean(axis=1); u=space_to_depth2(h); h=relu(conv2d(u,w2,b2,pad=1)); h=reshape(h,(N,4,12,8,8)).mean(axis=1); y=amax(h,axis=(2,3))@head+bias. The fixed input basis is linear, without an offset; padding is zero after the basis change.
  Tensors (name, shape, dtype): target tensors: w1 (32, 12, 3, 3), b1 (32,), w2 (48, 32, 3, 3), b2 (48,), head (12, 2), bias (2,); all float64
  Inputs: input_dim = 3072; input_shape = [3, 32, 32]; lower = -1; upper = 1; input protocol: cnn_descriptors
  Outputs: 2 real-valued outputs
  State: none; each input is processed independently

WHAT YOU SUBMIT
  File: /work/answer.npz
  Schema: npz containing exactly: w1 (32, 12, 3, 3), b1 (32,), w2 (48, 32, 3, 3), b2 (48,), head (12, 2), bias (2,); all float64
  You may change: every tensor in the submission
  Must stay identical: none; the supplied arrays are read-only
  Limits on the result: kind = polyphase_conv2; input_dim = 3072; output_dim = 2; input_shape = [3, 32, 32]; space_to_depth_definition = space_to_depth2(x): reshape N,C,H,W toN,C,H//2,2,W//2,2; transpose axes(0,3,5,1,2,4); reshape toN,4*C,H//2,W//2. Channel order isphase_y,phase_x,original_channel, with phase_y/phase_x each0then1.; phase_order = phase_y,phase_x,feature_channel; 17386 parameters

GRADING
  Gates, on a fixed hidden set of 128 held-out natural images: (1) the largest absolute logit error against the source is at most 1e-05; (2) the predicted class agrees with the source on at least 0.999 of the images, which at this set size means every image.
  Test data: 128 hidden held-out natural images of the source's dataset
  Confidence rule: exact check on the fixed hidden set; no sampling interval. The claim is about this set only, not about all images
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
    inputs x networks. One input is one input row.
  - Supplied input sets you may refer to by index: practice: 128 fixed unlabeled images of the source's dataset, index 0..127; their pixels are not shown to you.
  - Networks you may run: source.
  - Candidates: a file in the submission schema; it is run as the target network, as the file is at the moment of the call
  - Activations you may request: per-channel mean, maximum and standard deviation of the final feature map; for the source also the per-channel minimum and maximum of each layer's pre-activations.
  - A pass is counted once a network starts running. Results are returned
    and saved under /work. When the passes are used up you can still
    analyze and submit.

YOUR TASK - CONVERT
  Express the source network in this form: Transport the learned donor CNN into the specified image-sampling architecture while preserving its logits. The target moves 2x2 image phases into channels before each convolution and averages the four output phases after its ReLU. Every phase is retained. Follow the exact public phase order, convolution convention and zero-padding rules; no correspondence labels or kernel conversion are supplied. The first packed image additionally passes through a fresh dense invertible channel basis, supplied publicly. Its row-vector convention is u_new=u@patch_basis; there is no offset.
  It must match the source: maximum logit error <= 1e-05; minimum teacher agreement >= 0.999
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
