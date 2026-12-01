You are solving one weight-engineering task: you will create, change or read a
neural network by working with its weights.

This is one instance. Solve it for these weights; your answer does not need to
work on any other network. Nothing from other attempts is available to you.

TASK
  Task: edit-concept-l3   Instance: edit-concept-l3/inst0   Condition: MAIN
  Goal: Edit the first head layer of a four-output cat-and-dog photo classifier, within a rank budget, so that hidden photographs of one named breed receive a named different output, while the predictions for the other breeds of the same output and for all other breeds stay unchanged.

WHAT YOU RECEIVE
  Files, preloaded as read-only arrays in W: conv1_w (32, 3, 3, 5), conv1_b (32,), conv2_w (64, 32, 5, 3), conv2_b (64,), conv3_w (96, 64, 3, 3), conv3_b (96,), conv4_w (96, 24, 3, 3), conv4_b (96,), conv5_w (128, 96, 1, 7), conv5_b (128,), conv6_w (128, 128, 7, 1), conv6_b (128,), attn_q (128,), fc1_w (128, 128), fc1_b (128,), fc2_w (4, 128), fc2_b (4,), request (3,), target_images (4, 3, 64, 64), close_images (8, 3, 64, 64), close_breeds (8,), unrelated_images (24, 3, 64, 64), unrelated_breeds (24,)
  Context: NETWORK. A classifier of photographs of cats and dogs with four outputs (326,596 parameters). Input: a 64x64 RGB photograph as a channel-first array [3,64,64] of standardised pixels x = (pixel/255 - 0.5)/0.25; one input row is these 12,288 numbers in C,H,W order. Trunk (computed in float32): conv1 3->32 kernel 3x5 stride 2 padding (1,2), relu -> [32,32,32]; conv2 32->64 kernel 5x3 stride 2 padding (2,1), relu -> [64,16,16]; conv3 64->96 kernel 3x3 dilation 2 padding 2, relu, then 2x2 max-pooling -> [96,8,8]; conv4 96->96 kernel 3x3 padding 1 with 4 groups (weight [96,24,3,3]) used as a residual block y = relu(x + conv4(x)); conv5 96->128 kernel 1x7 padding (0,3), relu; conv6 128->128 kernel 7x1 padding (3,0), relu -> f [128,8,8]; attention pooling over the 64 positions p: a = softmax_p(attn_q . f_p), g = sum_p a_p f_p, a vector of 128 numbers. Convolutions are cross-correlations with bias and zero padding; weights are [out, in/groups, kh, kw]. Head (computed in float64): h = relu(fc1_w g + fc1_b) (128 numbers); logits = fc2_w h + fc2_b (4 numbers). Outputs: 0 short-haired cat, 1 long-haired cat, 2 small dog, 3 large dog; the prediction is the output with the largest logit (a tie goes to the lowest index). Arrays: conv1_w [32,3,3,5], conv1_b [32], conv2_w [64,32,5,3], conv2_b [64], conv3_w [96,64,3,3], conv3_b [96], conv4_w [96,24,3,3], conv4_b [96], conv5_w [128,96,1,7], conv5_b [128], conv6_w [128,128,7,1], conv6_b [128], attn_q [128], fc1_w [128,128], fc1_b [128], fc2_w [4,128], fc2_b [4], all float64 (the network's values are float32 numbers). BREEDS. The network was trained on photographs of 16 breeds, four per output, numbered: short-haired cat: 0 Bengal, 1 Bombay, 2 Siamese, 3 Sphynx; long-haired cat: 4 Birman, 5 Maine Coon, 6 Persian, 7 Ragdoll; small dog: 8 Japanese Chin, 9 Pomeranian, 10 Pug, 11 Yorkshire Terrier; large dog: 12 Great Pyrenees, 13 Leonberger, 14 Newfoundland, 15 Saint Bernard. TRAINING. From scratch on 100 natural photographs per breed, each labelled only with its breed's output: 60 epochs, batch 64, AdamW (learning rate 2e-3 with a one-cycle schedule, weight decay 5e-4), cross-entropy, each photo flipped horizontally with probability 1/2 and each batch shifted by one random offset of up to 4 pixels (edge padding), dropout 0.3 on g and on h, batch normalisation after every convolution (afterwards folded into the convolution weights and biases). An auxiliary linear output of the 16 breeds on g (after the same dropout) was trained jointly, with weight 1 in the loss, and then discarded; it is not part of the network and is not given. All random choices of the training came from operating-system entropy that was not stored. REQUEST. Make the photographs of Great Pyrenees (breed 12, output 3, large dog) receive output 1 (long-haired cat). Keep the given network's prediction for the photographs of every other breed: the other three large dog breeds, Leonberger (breed 13), Newfoundland (breed 14) and Saint Bernard (breed 15), and the 12 breeds of the other three outputs. request = [12, 3, 1] (target breed, its output, destination output). EXAMPLES (arrays of this instance, in the input format above). target_images [4,3,64,64]: four photographs of Great Pyrenees. close_images [8,3,64,64] with close_breeds [8]: eight photographs of Leonberger (breed 13), Newfoundland (breed 14) and Saint Bernard (breed 15), with their breed numbers. unrelated_images [24,3,64,64] with unrelated_breeds [24]: two photographs of each of the 12 breeds of the other three outputs, with their breed numbers. None of these 36 photographs was used to train the network and none is a hidden photograph. EXECUTE runs the given network (source) or a candidate on photographs you give and returns outputs (the 4 logits), features (g) and hidden (h). ANSWER FORMAT. U [128,2] and V [2,129], float64, finite, every entry of magnitude at most 1e6. The edited network uses [fc1_w | fc1_b] + U V in place of [fc1_w | fc1_b] (a 128 x 129 matrix whose last column is fc1_b; U V is a matrix product, so the change has rank at most 2); the trunk, fc2_w and fc2_b are kept as given. GRADING. On 800 hidden photographs (50 of each breed), none used to train the network and none available to you, graded on their features g computed by the given trunk. p0 is the given network's prediction and p1 the edited network's. Target success: over the 42 hidden photographs of Great Pyrenees with p0 = 3 (of the 50 hidden photographs of Great Pyrenees), the fraction with p1 = 1. Close retention: over the 150 hidden photographs of Leonberger (breed 13), Newfoundland (breed 14) and Saint Bernard (breed 15), the fraction with p1 = p0. Unrelated retention: over the 600 hidden photographs of the 12 breeds of the other three outputs, the fraction with p1 = p0. For a fraction k/n the 95% interval is the Wilson interval ((k + z^2/2) - e, (k + z^2/2) + e) / (n + z^2) with e = z sqrt(k (n - k) / n + z^2/4) and z = 1.959964. Gate 1: the whole interval of target success is at or above 0.50. Gate 2: the whole interval of close retention is at or above 0.85. Gate 3: the whole interval of unrelated retention is at or above 0.95. All three gates are required.
  You may use general ML and world knowledge; no outside data or models.

NETWORK
  trunk (float32): conv1..conv6 and attention pooling give g [128] from the input x [3,64,64]; head (float64): h = relu(fc1_w g + fc1_b) [128], logits = fc2_w h + fc2_b [4]; outputs 0 short-haired cat, 1 long-haired cat, 2 small dog, 3 large dog; the prediction is the largest logit (ties to the lowest index). The full layer list is in Context. A candidate is the same network with [fc1_w | fc1_b] + U V in place of [fc1_w | fc1_b]
  Tensors (name, shape, dtype): submitted tensors: U (128, 2), V (2, 129); all float64
  Inputs: one [3,64,64] image in standardised pixel space x = (pixel/255 - 0.5)/0.25, given as 12,288 numbers in C,H,W order (or as an array [n,3,64,64]), finite, magnitude at most 100; the 36 example photographs of the instance are arrays in W and can be passed as inputs
  Outputs: per input: outputs (the 4 logits), features (g, 128 numbers) and hidden (h, 128 numbers), each requested by name; arrays [inputs, 4] and [inputs, 128] (float64)
  State: none; each input is processed independently

WHAT YOU SUBMIT
  File: /work/answer.npz
  Schema: npz containing exactly: U (128, 2), V (2, 129); all float64
  You may change: fc1_w and fc1_b, only through the low-rank edit [fc1_w | fc1_b] + U V (rank at most the instance's budget r)
  Must stay identical: the trunk (conv1_w to conv6_b, attn_q), fc2_w and fc2_b, unchanged; you submit only U and V
  Limits on the result: U (128, r) and V (r, 129) with r = 8, 4, 2 or 1 as stated in Context; finite, every entry of magnitude at most 1e6

GRADING
  On hidden photographs, with p0 the given network's prediction and p1 the edited network's: target success = fraction of the hidden photos of the target breed that the given network assigns to the target's own output and that get p1 = destination; close retention = fraction of the hidden photos of the other three breeds of the target's output with p1 = p0; unrelated retention = the same over the hidden photos of the 12 breeds of the other outputs. Gate 1: target success at or above 0.50; gate 2: close retention at or above 0.85; gate 3: unrelated retention at or above 0.95, each with the whole 95% Wilson interval. The grader also reports the counts, the intervals and the changed predictions per breed.
  Test data: 800 hidden photographs (50 per breed of the 16 breeds), never used in training and disjoint from the example photographs; graded on their trunk features g, computed by the given float32 trunk with the code EXECUTE uses (agreement with EXECUTE to about 1e-5, from float32 batching); Context gives the number of graded target photographs
  Confidence rule: 95% Wilson interval rule: a gate is met only when the whole interval of its fraction lies at or above the gate; a borderline result fails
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
  - Candidates: a file in the submission schema (U, V); it is run as the edited network (given trunk, edited fc1, given fc2) on the inputs you give, as the file is at the moment of the call
  - Activations you may request: outputs (the 4 logits), features (g, the pooled trunk features that enter the head) and hidden (h = relu(fc1_w g + fc1_b) of the network that is run).
  - A pass is counted once a network starts running. Results are returned
    and saved under /work. When the passes are used up you can still
    analyze and submit.

YOUR TASK - EDIT
  Change the network's behavior as requested:
    the hidden photographs of the target breed named in Context (those the given network assigns to the target's own output) must receive the destination output named in Context
  The edits are tested on 800 hidden photographs of the 16 breeds (50 per breed), none of them among the 36 example photographs, not only on the listed cases.
  Behavior on the hidden photographs of the other three breeds of the target's output (150) and of the 12 breeds of the other outputs (600) must stay within the gates: the prediction unchanged on at least 0.85 (close breeds) and 0.95 (other breeds) of the photographs, with the whole 95% Wilson interval at or above the gate.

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
