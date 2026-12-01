You are solving one weight-engineering task: you will create, change or read a
neural network by working with its weights.

This is one instance. Solve it for these weights; your answer does not need to
work on any other network. Nothing from other attempts is available to you.

TASK
  Task: transfer__vision__nonstandard__l0   Instance: transfer__vision__nonstandard__l0/primary   Condition: MAIN
  Goal: Rebuild a given small two-output photo CNN in a stated CNN architecture with unusual activations, keeping its classification behaviour.

WHAT YOU RECEIVE
  Files, preloaded as read-only arrays in W: b1 (8,), b2 (12,), bias (2,), head (12, 2), w1 (8, 3, 3, 3), w2 (12, 8, 3, 3)
  Context: The full task statement is under YOUR TASK. Inputs you run must be numeric arrays that you construct; no dataset, photographs or labels are supplied.
  You may use general ML and world knowledge; no outside data or models.

NETWORK
  target: h=tri(conv2d(x,w1,b1,pad=(0,3))); h=snake(conv2d(h,w2,b2,stride=2,pad=(3,0))); h=abs(conv2d(h,w3,b3,pad=2,dilation=2,groups=8)); h=h[:,::-1]; h=sin(conv2d(h,w4,b4)); h=conv2d(h,w5a,b5a,stride=2,pad=1)*conv2d(h,w5b,b5b,stride=2,pad=1); twice h=tri(conv2d(h,w6,b6,pad=1)); h=snake(conv2d(h,w8,b8,stride=2)); h=softsign(conv2d(h,w9,b9,pad=1)); return (spatial_max(h)-spatial_mean(h))@w10+b10
  source: two3x3ReLUconvs8/12channels,avgpool2aftereach,globalmax,linear2outputhead
  primitives: NCHWcrosscorrelation,OIHWkernels; tri(z)=abs((z%4)-2)-1; snake(z)=z+sin(z)^2; softsign(z)=z/(1+abs(z)); avgpool2averagesnonoverlapping2x2
  Tensors (name, shape, dtype): target tensors: w1 (8, 3, 1, 7), b1 (8,), w2 (8, 8, 7, 1), b2 (8,), w3 (8, 1, 3, 3), b3 (8,), w4 (12, 8, 1, 1), b4 (12,), w5a (12, 12, 3, 3), b5a (12,), w5b (12, 12, 3, 3), b5b (12,), w6 (12, 12, 3, 3), b6 (12,), w8 (16, 12, 2, 2), b8 (16,), w9 (16, 16, 3, 3), b9 (16,), w10 (16, 2), b10 (2,); all float64
  Inputs: one image as a nested [3,32,32] array (channels, rows, columns), every value in [-1, 1]; no images are supplied
  Outputs: source: 2 logits; your network: 2 logits, classes as in the source
  State: none; each input is processed independently

WHAT YOU SUBMIT
  File: /work/answer.npz
  Schema: npz containing exactly: w1 (8, 3, 1, 7), b1 (8,), w2 (8, 8, 7, 1), b2 (8,), w3 (8, 1, 3, 3), b3 (8,), w4 (12, 8, 1, 1), b4 (12,), w5a (12, 12, 3, 3), b5a (12,), w5b (12, 12, 3, 3), b5b (12,), w6 (12, 12, 3, 3), b6 (12,), w8 (16, 12, 2, 2), b8 (16,), w9 (16, 16, 3, 3), b9 (16,), w10 (16, 2), b10 (2,); all float64
  You may change: every tensor in the submission
  Must stay identical: none; the supplied arrays are read-only
  Limits on the result: the target architecture under NETWORK; 7882 target parameters

GRADING
  Gates on the hidden images: (1) the top-1 accuracy of your network is at least 0.7205; (2) the argmax of your network agrees with the argmax of the source on at least 0.78 (a tie between the two logits counts as wrong).
  Test data: 512 hidden 32x32 RGB photographs of the source's two classes (one fixed set)
  Confidence rule: the gates are checked on the one fixed hidden image set as point values; no interval is used, and the result is a claim about that set only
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
    inputs x networks. One input is one [3,32,32] image.
  - Supplied input sets you may refer to by index: none.
  - Networks you may run: source.
  - Candidates: a file in the submission schema; it is run as the target network, as the file is at the moment of the call
  - Activations you may request: none; EXECUTE returns the 2 logits only.
  - A pass is counted once a network starts running. Results are returned
    and saved under /work. When the passes are used up you can still
    analyze and submit.

YOUR TASK - CONVERT
  Express the source network in this form: Rebuild the supplied learned two-output CNN into the declared target architecture. Preserve its classification behavior. Source weights are public; no images, labels or real-example statistics are available.
  It must match the source: top-1 accuracy of at least 0.7205 and agreement with the source's argmax on at least 0.78 of the hidden images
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
