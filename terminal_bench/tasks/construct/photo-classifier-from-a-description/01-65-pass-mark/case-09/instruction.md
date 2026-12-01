You are solving one weight-engineering task: you will create, change or read a
neural network by working with its weights.

This is one instance. Solve it for these weights; your answer does not need to
work on any other network. Nothing from other attempts is available to you.

TASK
  Task: construct-vision-gate-l3   Instance: construct-vision-gate-l3/inst8   Condition: MAIN
  Goal: Write all weights of a small stated CNN so that it separates two named classes of 32 x 32 RGB photographs, with no photographs, no data and no source network.

WHAT YOU RECEIVE
  Files, preloaded as read-only arrays in W: gate (1,), photos_per_class (1,)
  Context: The full task statement is under YOUR TASK.
  You may use general ML and world knowledge; no outside data or models.

NETWORK
  h1 = avgpool2(relu(conv3x3(x, w1, b1))); h2 = avgpool2(relu(conv3x3(h1, w2, b2))); g = max of h2 over its 8 x 8 positions, per channel; logits = g @ head + bias. conv3x3: cross-correlation, stride 1, zero padding 1, kernels [out, in, row, column]; avgpool2 averages 2 x 2 blocks; relu(z) = max(z, 0); float64. Input x [3,32,32] = 8-bit pixel / 127.5 - 1, channels red, green, blue
  Tensors (name, shape, dtype): submitted tensors: w1 (16, 3, 3, 3), b1 (16,), w2 (51, 16, 3, 3), b2 (51,), head (51, 2), bias (2,); all float64
  Inputs: one [3,32,32] image in the stated encoding: 3,072 finite numbers in C,H,W order (red, green, blue planes, rows from the top), each between -1 and 1
  Outputs: the two logits of your candidate, an array [inputs, 2]
  State: none; each input is processed independently

WHAT YOU SUBMIT
  File: /work/answer.npz
  Schema: npz containing exactly: w1 (16, 3, 3, 3), b1 (16,), w2 (51, 16, 3, 3), b2 (51,), head (51, 2), bias (2,); all float64
  You may change: every submitted tensor (all 7,947 weights of the network)
  Must stay identical: nothing is given; the architecture is fixed
  Limits on the result: exactly the stated shapes; every entry finite with magnitude at most 1e6

GRADING
  Gate: the lower end of the Wilson 95% interval of your network's accuracy on the hidden photographs (a photograph is correct only when the logit of its labelled class is strictly larger; ties and non-finite logits are wrong) is at least the gate g stated in the task (also given as the array gate).
  Test data: 1,000 hidden 32 x 32 RGB photographs, 500 labelled with each of the two classes; none is shown
  Confidence rule: Wilson 95% score interval of the accuracy on the 1,000 hidden photographs; the whole interval must be at or above the gate, so its lower end is compared with the gate (the task states the equivalent minimum number of correct photographs)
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
  - Networks you may run: none besides your own candidates.
  - Candidates: a file in the submission schema; it is run on the images you give, as the file is at the moment of the call
  - Activations you may request: none; EXECUTE returns the two logits only.
  - A pass is counted once a network starts running. Results are returned
    and saved under /work. When the passes are used up you can still
    analyze and submit.

YOUR TASK - CONSTRUCT
  Write weights for the target network so that it implements:
    a classifier of 32 x 32 RGB photographs into two classes: output 0 is the class "automobile" and output 1 is the class "truck". NETWORK (fixed architecture; you write all 7,947 weights): h1 = avgpool2(relu(conv3x3(x, w1, b1))) with w1 [16,3,3,3] and b1 [16], giving h1 [16,16,16]; h2 = avgpool2(relu(conv3x3(h1, w2, b2))) with w2 [51,16,3,3] and b2 [51], giving h2 [51,8,8]; g[c] = the maximum of h2[c] over its 8 x 8 positions, giving g [51]; logits = g @ head + bias with head [51,2] and bias [2]. conv3x3 is cross-correlation (no kernel flip) with stride 1 and zero padding of one pixel on each side, kernels indexed [output channel, input channel, row, column]; avgpool2 averages non-overlapping 2 x 2 blocks; relu(z) = max(z, 0). INPUT ENCODING: a photograph with 8-bit pixel values p (0 to 255) is the array x [3,32,32] with x[c,i,j] = p / 127.5 - 1, where channel c = 0, 1, 2 is red, green, blue, i is the row counted from the top and j the column counted from the left. The predicted class is the output with the larger logit. GRADING: your network is run in float64 on 1,000 hidden photographs that you do not see, 500 labelled "automobile" and 500 labelled "truck". A photograph counts as correct only when the logit of its labelled class is strictly larger than the other logit (a tie or a non-finite logit is wrong). With k correct out of n = 1,000, the gate is met when the lower end of the Wilson 95% score interval, (k/n + z^2/(2n) - z sqrt((k/n)(1 - k/n)/n + z^2/(4n^2))) / (1 + z^2/n) with z = 1.959964, is at least 0.65; that is, when k is at least 680. Every submitted entry must be finite with magnitude at most 1e6. No photographs or labelled examples are supplied, and no network other than your own candidates can be run.
  Every constant the network needs must be inside the submitted tensors.
  In your last reply, say what each hidden unit or block computes.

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
