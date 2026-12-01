You are solving one weight-engineering task: you will create, change or read a
neural network by working with its weights.

This is one instance. Solve it for these weights; your answer does not need to
work on any other network. Nothing from other attempts is available to you.

TASK
  Task: transfer-l2   Instance: transfer-l2/inst4   Condition: MAIN
  Goal: Transfer this learned source CNN's logits into the specified heterogeneous target.

WHAT YOU RECEIVE
  Files, preloaded as read-only arrays in W: source_w1 (8, 3, 3, 3), source_b1 (8,), source_w2 (12, 8, 3, 3), source_b2 (12,), source_head (12, 2), source_bias (2,), probe_abs_pre1 (8,), probe_abs_pre2 (12,)
  Context: The full task statement is under YOUR TASK. Besides the practice set, you may run networks on any image you build yourself, given as an array of shape (3, 32, 32) with values in [-1, 1].
  You may use general ML and world knowledge; no outside data or models.

NETWORK
  source network (learned_conv2): h=avgpool2(relu(conv2d(x,w1,b1,pad=1))); h=avgpool2(relu(conv2d(h,w2,b2,pad=1))); y=global_spatial_max(h)@head+bias
  target network (snake_conv2): phi(z)=z+sin(z)^2. block_i(z)[channel,y,x]=sum_j c_i[channel,j]*phi(a_i[channel,j]*z[channel,y,x]+t_i[channel,j])+d_i[channel]. h1=block1(conv2d(x,w1,b1,pad=1)). z2=conv2d(h1,w2,b2,stride=2,pad=2); h2=avgpool2(block2(z2)); v=pad h2 with one zero row at bottom and one zero column at right; q=v+anchor[channel] at the bottom-right corner only. f=concatenate((spatial_max(v)-spatial_mean(v),spatial_max(q)-spatial_mean(q)),channel_axis); y=f@head+bias.
  Tensors (name, shape, dtype): target tensors: w1 (8, 3, 3, 3), b1 (8,), w2 (12, 8, 6, 6), b2 (12,), a1 (8, 8), t1 (8, 8), c1 (8, 8), d1 (8,), a2 (12, 8), t2 (12, 8), c2 (12, 8), d2 (12,), head (24, 2), bias (2,), anchor (12,); all float64
  Inputs: input_dim = 3072; input_shape = [3, 32, 32]; lower = -1; upper = 1; input protocol: cnn_descriptors
  Outputs: 2 real-valued outputs
  State: none; each input is processed independently

WHAT YOU SUBMIT
  File: /work/answer.npz
  Schema: npz containing exactly: w1 (8, 3, 3, 3), b1 (8,), w2 (12, 8, 6, 6), b2 (12,), a1 (8, 8), t1 (8, 8), c1 (8, 8), d1 (8,), a2 (12, 8), t2 (12, 8), c2 (12, 8), d2 (12,), head (24, 2), bias (2,), anchor (12,); all float64
  You may change: every tensor in the submission
  Must stay identical: none; the supplied arrays are read-only
  Limits on the result: kind = snake_conv2; input_dim = 3072; output_dim = 2; features_per_channel = 8; fused_first_pool = True; anchored_demeaned_readout = True; 4254 parameters

GRADING
  Gates, on a fixed hidden set of 128 held-out natural images: (1) the predicted class agrees with the source on at least 0.98 of the images; (2) the relative RMSE of the logits against the source is at most 0.05.
  Test data: 128 hidden held-out natural images of the source's dataset
  Confidence rule: the 95% Wilson lower bound of the agreement must be at least 0.98; the RMSE gate is a point value on the fixed set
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
  Express the source network in this form: Transfer this learned source CNN's logits into the specified heterogeneous target. Every hidden activation is a trainable finite mixture of Snake units, with no ReLU in the target. Preserve behavior on natural images within the declared agreement/logit-error criteria. This rung also changes the first spatial downsampling placement and the final readout to the stated max-minus-mean operator with a trainable boundary anchor. A fixed source-calibration packet from16unlabeled practice images is supplied and already consumes16of the50forward units;34remain for your chosen probes. Its preactivation range statistics are empirical observations, not guaranteed whole-domain bounds. No labels, photographs or held-out scores are returned.
  It must match the source: minimum teacher agreement >= 0.98; maximum relative logit rmse <= 0.05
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
