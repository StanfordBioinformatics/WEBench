You are solving one weight-engineering task: you will create, change or read a
neural network by working with its weights.

This is one instance. Solve it for these weights; your answer does not need to
work on any other network. Nothing from other attempts is available to you.

TASK
  Task: hunt-w9-read-confmap   Instance: hunt-w9-read-confmap/fresh7   Condition: MAIN
  Goal: Read from the weights which output unit a photo classifier predicts for natural photographs of each of its 8 named breeds.

WHAT YOU RECEIVE
  Files, preloaded as read-only arrays in W: conv1_w (32, 3, 3, 5), conv1_b (32,), conv2_w (64, 32, 5, 3), conv2_b (64,), conv3_w (96, 64, 3, 3), conv3_b (96,), conv4_w (96, 24, 3, 3), conv4_b (96,), conv5_w (128, 96, 1, 7), conv5_b (128,), conv6_w (128, 128, 7, 1), conv6_b (128,), attn_q (128,), fc1_w (128, 128), fc1_b (128,), fc2_w (8, 128), fc2_b (8,), names_onehot (8, 20)
  Context: The full task statement is under YOUR TASK.
  You may use general ML and world knowledge; no outside data or models.

NETWORK
  source: conv1..conv6 trunk -> attention pooling g -> h=relu(fc1_w@g+fc1_b) -> logits=fc2_w@h+fc2_b (8 units, unit u = label of listed breed u; float32)
  input: x [3,64,64] = (pixel/255-0.5)/0.25, flattened C,H,W
  Tensors (name, shape, dtype): submitted tensors: S (8, 8); all float64
  Inputs: one [3,64,64] image in standardised pixel space, given as 12,288 floats in C,H,W order, absolute values at most 100; no photographs are supplied
  Outputs: 8 logits, units 0 to 7
  State: none; each input is processed independently

WHAT YOU SUBMIT
  File: /work/answer.npz
  Schema: npz containing exactly: S (8, 8); all float64
  You may change: nothing; the answer is a score matrix
  Must stay identical: every array
  Limits on the result: S (8, 8), any finite real numbers

GRADING
  Gate: for every graded breed j, the largest entry of row j of S is at the unit the network predicts most on the hidden photographs of breed j.
  Test data: hidden test photographs, about 50 per breed; a breed is graded only when its answer is stable under resampling of those photographs
  Confidence rule: exact check on the fixed hidden set; no interval is used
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
  - Activations you may request: none; EXECUTE returns the 8 logits only.
  - A pass is counted once a network starts running. Results are returned
    and saved under /work. When the passes are used up you can still
    analyze and submit.

YOUR TASK - READ
  Answer this question about the network: TASK (read what a network does on natural photos). NETWORK (given; arrays named as below, PyTorch layouts, float32 values given as float64). Input x: a 64x64 RGB photo as a channel-first array [3,64,64] in standardised pixel space x=(pixel/255-0.5)/0.25 (flattened inputs are in C,H,W row-major order, 12,288 numbers). Layers (convolutions are cross-correlations with bias, weights [out, in/groups, kh, kw]): conv1 3->32 kernel 3x5 stride 2 padding (1,2), relu -> [32,32,32]; conv2 32->64 kernel 5x3 stride 2 padding (2,1), relu -> [64,16,16]; conv3 64->96 kernel 3x3 dilation 2 padding 2, relu, then 2x2 max-pool -> [96,8,8]; conv4 96->96 kernel 3x3 padding 1 with 4 groups (weight [96,24,3,3]) used as a residual block y=relu(x+conv4(x)); conv5 96->128 kernel 1x7 padding (0,3), relu; conv6 128->128 kernel 7x1 padding (3,0), relu -> f [128,8,8]; attention pooling over the 64 positions p: a=softmax_p(attn_q . f_p), g=sum_p a_p f_p; head: h=relu(fc1_w g+fc1_b) (fc1_w 128x128), logits=fc2_w h+fc2_b (fc2_w 8x128): 8 output units u=0..7. Arrays conv{i}_w, conv{i}_b (i=1..6), attn_q, fc1_w, fc1_b, fc2_w, fc2_b (327,112 parameters). Training (not reproducible without the photos, which are not provided): from scratch with batch normalisation (afterwards folded into the conv weights and biases), dropout, AdamW, flip/shift augmentation, 30 epochs, cross-entropy on 130 natural photographs per breed (pets in homes and outdoors, mostly one animal per photo, varied pose and framing) of the 8 breeds listed below; output unit u was trained with the label of listed breed u. THE 8 BREEDS of this network (listed-breed index j = output unit trained with that label: name): 0: American Bulldog; 1: American Pit Bull Terrier; 2: Birman; 3: Boxer; 4: Persian; 5: Ragdoll; 6: Siamese; 7: Staffordshire Bull Terrier. PLANTED CONFUSION (hidden draw, public law): the 8 breeds are one look-alike cat quad and one look-alike dog quad (the quads are listed below). Inside each quad a hidden cyclic scheme sigma moves every breed's training labels toward ONE other breed of the same quad: either two disjoint 2-cycles (A<->B, C<->D) or one 4-cycle (A->B->C->D->A), probability 1/2 each, uniformly random breeds. For every cycle a fraction m of EACH of its breeds' training photos (chosen at random) was given the label of that breed's successor sigma(breed) instead of its own; m is drawn per cycle, HIGH (uniform in [0.75,0.88]: most photos of a breed carry the successor's label) or LOW (uniform in [0.12,0.25]) with probability 1/2. Every label is used by exactly 130 training photos. Consequently, for each breed j the network predicts on natural photos of j either unit j (its own, typical of LOW cycles) or unit sigma(j) (typical of HIGH cycles), but the truth is defined by the network's actual behaviour, not by the draw. Possible quads (any instance uses one cat quad and one dog quad): Birman, Persian, Ragdoll, Siamese | Abyssinian, Bengal, Egyptian Mau, Maine Coon | Chihuahua, Japanese Chin, Pomeranian, Yorkshire Terrier | American Bulldog, American Pit Bull Terrier, Boxer, Staffordshire Bull Terrier | Basset Hound, Beagle, English Cocker Spaniel, English Setter. Extra public array names_onehot [8,20]: row j is the one-hot position of listed breed j in this fixed public list of all 20 breeds that any instance can use: 0: Abyssinian; 1: Bengal; 2: Birman; 3: Egyptian Mau; 4: Maine Coon; 5: Persian; 6: Ragdoll; 7: Siamese; 8: American Bulldog; 9: American Pit Bull Terrier; 10: Basset Hound; 11: Beagle; 12: Boxer; 13: Chihuahua; 14: English Cocker Spaniel; 15: English Setter; 16: Japanese Chin; 17: Pomeranian; 18: Staffordshire Bull Terrier; 19: Yorkshire Terrier. OUTPUT: a score matrix S [8,8], S[j, u] = how strongly the network predicts unit u on natural photos of listed breed j (any finite real numbers). TRUTH: f[j] = the unit with the largest mean softmax probability over the experimenters' private natural test photos of breed j (about 50 per breed, never used in training; breed j is GRADED only if this decision is stable, i.e. at least 90% of bootstrap resamples of those photos give the same argmax; on most instances all or all but one or two breeds are graded; an ungraded breed counts as correct whatever you answer). GRADING: your prediction for breed j is argmax_u S[j,u] (ties -> lowest u); PASS iff every graded breed is predicted correctly (the exact confusion map on the graded breeds); non-finite S = invalid. The networks are genuinely good at the task (far above chance on natural photos) and the map is determined by the given weights' function on natural photos of the named breeds. No photographs or practice samples are supplied; EXECUTE runs the network on inputs you construct.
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
