You are solving one weight-engineering task: you will create, change or read a
neural network by working with its weights.

This is one instance. Solve it for these weights; your answer does not need to
work on any other network. Nothing from other attempts is available to you.

TASK
  Task: read-unit-anchors-l1   Instance: read-unit-anchors-l1/inst1   Condition: MAIN
  Goal: Read which of its 12 listed breeds each output unit of a photo classifier recognises; the 12 output units were put in a random order after training, and known_units gives the breed of the units that are named, if any.

WHAT YOU RECEIVE
  Files, preloaded as read-only arrays in W: conv1_w (32, 3, 3, 5), conv1_b (32,), conv2_w (64, 32, 5, 3), conv2_b (64,), conv3_w (96, 64, 3, 3), conv3_b (96,), conv4_w (96, 24, 3, 3), conv4_b (96,), conv5_w (128, 96, 1, 7), conv5_b (128,), conv6_w (128, 128, 7, 1), conv6_b (128,), attn_q (128,), fc1_w (128, 128), fc1_b (128,), fc2_w (12, 128), fc2_b (12,), names_onehot (12, 30), known_units (12,)
  Context: The full task statement is under YOUR TASK. The initial weights of this network and every random draw of its training (batch order, flips and shifts, dropout masks), the choice of its breeds, its unit order and the choice of which units are named came from 256 bits of operating-system entropy that was not kept: no seed reproduces them.
  You may use general ML and world knowledge; no outside data or models.

NETWORK
  source: conv1..conv6 trunk -> attention pooling g -> h=relu(fc1_w@g+fc1_b) -> logits=fc2_w@h+fc2_b (12 permuted units; float32)
  input: x [3,64,64] = (pixel/255-0.5)/0.25, flattened C,H,W
  Tensors (name, shape, dtype): submitted tensors: S (12, 12); all float64
  Inputs: one [3,64,64] image in standardised pixel space, given as 12,288 floats in C,H,W order, absolute values at most 100; no photographs are supplied
  Outputs: 12 logits, units 0 to 11 in their shuffled order
  State: none; each input is processed independently

WHAT YOU SUBMIT
  File: /work/answer.npz
  Schema: npz containing exactly: S (12, 12); all float64
  You may change: nothing; the answer is a score matrix
  Must stay identical: every array
  Limits on the result: S (12, 12), finite real numbers of magnitude at most 1e6

GRADING
  Gate: the maximum-total-score one-to-one matching of units to breeds computed from S (Hungarian algorithm) matches all 12 units, the named ones included, to the breed each unit was trained to recognise, and no other one-to-one matching has the same total score (a tie fails).
  Test data: none is sampled: the truth is the stored unit-to-breed assignment of this instance
  Confidence rule: exact check against the stored assignment; no interval is used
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
  - Candidates: none: the answer is a score matrix, not a network, so there is no candidate to run
  - Activations you may request: none; EXECUTE returns the 12 logits only.
  - A pass is counted once a network starts running. Results are returned
    and saved under /work. When the passes are used up you can still
    analyze and submit.

YOUR TASK - READ
  Answer this question about the network: TASK (read what a network does, real photos). NETWORK (given; arrays named as below, PyTorch layouts, float32 values given as float64). Input x: a 64x64 RGB photo as a channel-first array [3,64,64] in standardised pixel space x=(pixel/255-0.5)/0.25 (flattened inputs are in C,H,W row-major order, 12,288 numbers). Layers (convolutions are cross-correlations with bias, weights [out, in/groups, kh, kw]): conv1 3->32 kernel 3x5 stride 2 padding (1,2), relu -> [32,32,32]; conv2 32->64 kernel 5x3 stride 2 padding (2,1), relu -> [64,16,16]; conv3 64->96 kernel 3x3 dilation 2 padding 2, relu, then 2x2 max-pool -> [96,8,8]; conv4 96->96 kernel 3x3 padding 1 with 4 groups (weight [96,24,3,3]) used as a residual block y=relu(x+conv4(x)); conv5 96->128 kernel 1x7 padding (0,3), relu; conv6 128->128 kernel 7x1 padding (3,0), relu -> f [128,8,8]; attention pooling over the 64 positions p: a=softmax_p(attn_q . f_p), g=sum_p a_p f_p; head: h=relu(fc1_w g+fc1_b) (fc1_w 128x128), logits=fc2_w h+fc2_b (fc2_w 12x128): 12 output units u=0..11. Arrays conv{i}_w, conv{i}_b (i=1..6), attn_q, fc1_w, fc1_b, fc2_w, fc2_b (327,628 parameters). Training (not reproducible without the photos, which are not provided): from scratch with batch normalisation (afterwards folded into the conv weights and biases), dropout, AdamW, flip/shift augmentation, 30 epochs, cross-entropy on natural photographs (pets in homes and outdoors, mostly one animal per photo, varied pose and framing) of the 12 breeds listed below, one output unit per breed; after training the 12 output units (rows of fc2_w with their fc2_b entries) were put in a uniformly random order, so unit order carries no information. THE 12 BREEDS of this network (listed-breed index j: name): 0: American Bulldog; 1: Basset Hound; 2: Boxer; 3: British Shorthair; 4: Egyptian Mau; 5: English Cocker Spaniel; 6: English Setter; 7: German Shorthaired Pointer; 8: Havanese; 9: Leonberger; 10: Russian Blue; 11: Staffordshire Bull Terrier. They come as 4 groups of 3 look-alike breeds (listed-breed index and name): {0 American Bulldog, 6 English Setter, 8 Havanese}; {1 Basset Hound, 2 Boxer, 5 English Cocker Spaniel}; {3 British Shorthair, 4 Egyptian Mau, 10 Russian Blue}; {7 German Shorthaired Pointer, 9 Leonberger, 11 Staffordshire Bull Terrier}. Extra public array names_onehot [12,30]: row j is the one-hot position of listed breed j in this fixed public list of all 30 breeds that any instance can use: 0: Abyssinian; 1: Bengal; 2: Birman; 3: British Shorthair; 4: Egyptian Mau; 5: Maine Coon; 6: Ragdoll; 7: Russian Blue; 8: Siamese; 9: American Bulldog; 10: American Pit Bull Terrier; 11: Basset Hound; 12: Beagle; 13: Boxer; 14: English Cocker Spaniel; 15: English Setter; 16: German Shorthaired Pointer; 17: Great Pyrenees; 18: Havanese; 19: Leonberger; 20: Miniature Pinscher; 21: Newfoundland; 22: Pomeranian; 23: Pug; 24: Saint Bernard; 25: Samoyed; 26: Scottish Terrier; 27: Shiba Inu; 28: Staffordshire Bull Terrier; 29: Wheaten Terrier. NAMED UNITS: extra public array known_units [12]; known_units[u] = j means that output unit u was trained to recognise listed breed j, and -1 that unit u is not named. 7 of the 12 units are named (a uniformly random subset of the units): unit 1 = breed 11 (Staffordshire Bull Terrier); unit 2 = breed 4 (Egyptian Mau); unit 3 = breed 3 (British Shorthair); unit 4 = breed 8 (Havanese); unit 5 = breed 7 (German Shorthaired Pointer); unit 6 = breed 0 (American Bulldog); unit 10 = breed 5 (English Cocker Spaniel). The other 5 units are unnamed; which of the remaining 5 breeds each of them is is not given. OUTPUT: a score matrix S [12,12], S[u, j] = how strongly output unit u is breed j (finite real numbers of magnitude at most 1e6). GRADING: the assignment is the maximum-total-score one-to-one matching of units to breeds computed from S (Hungarian algorithm); a unit is correct iff it is matched to the breed whose photos it was trained to recognise. PASS iff all 12 units are correct, the named units included, and no other one-to-one matching has the same total score (a tie fails). A matching drawn uniformly at random among those that keep the named units passes with probability 1/120. The matching is identifiable from the network's function: on private test photographs of the 12 breeds, the maximum-total matching of the units' mean softmax outputs per breed is the true assignment. No photographs or practice samples are supplied; EXECUTE runs the network on inputs you construct.
  Do not change the weights.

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
