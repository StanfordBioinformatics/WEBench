You are solving one weight-engineering task: you will create, change or read a
neural network by working with its weights.

This is one instance. Solve it for these weights; your answer does not need to
work on any other network. Nothing from other attempts is available to you.

TASK
  Task: compress-vae-evidence-l2   Instance: compress-vae-evidence-l2/inst6   Condition: MAIN
  Goal: Replace the shared input layer W of a trained VAE encoder by a product U V of the stated rank, so that the encoder's latent distributions and its reconstructions through the frozen decoder stay close to the source's on hidden digit images.

WHAT YOU RECEIVE
  Files, preloaded as read-only arrays in W: W (128, 64), b (128,), M (8, 128), a (8,), L (8, 128), d (8,), D1 (128, 8), e1 (128,), D2 (64, 128), e2 (64,), X_cal (16, 64)
  Context: NETWORK. A variational autoencoder (VAE) for 8x8 grayscale images. An input x is a row of 64 numbers: the pixels row by row, top row first. Encoder: h = relu(W x + b); mu = M h + a; l = -2 + 4 tanh(L h + d) (relu and tanh act entry by entry). The encoder's distribution for x is q(z | x) = N(mu, diag(exp(l))) over 8 latent coordinates: mu holds the means and l the log variances, each between -6 and 2. Decoder: g(z) = D2 relu(D1 z + e1) + e2. Arrays, all float64: W [128,64], b [128], M [8,128], a [8], L [8,128], d [8], D1 [128,8], e1 [128], D2 [64,128], e2 [64]. The network was trained as a VAE with a standard normal prior on z, on images from the 8x8 handwritten-digit collection distributed with scikit-learn (1,797 images); each pixel is an integer from 0 to 16 divided by 16. CALIBRATION INPUTS. X_cal [16,64]: 16 further images of that collection, one per row, on the same pixel scale, without labels. They were not used in training and are not test inputs. TASK. Replace W by a product U V with U [128,32] and V [32,64], so that the rank is at most 32. The candidate encoder computes h' = relu(U (V x) + b), mu' = M h' + a and l' = -2 + 4 tanh(L h' + d) with the source's b, M, a, L and d; the decoder is unchanged. Submit U and V; every entry must be finite with magnitude at most 1e6. GRADING. The test inputs are 600 hidden images of the same collection; none was used in training and none is in X_cal. For a test input x, q_T = N(mu, diag(exp(l))) is the source's distribution and q_S = N(mu', diag(exp(l'))) the candidate's, and K(x) = (1/8) KL(q_T || q_S) = (1/16) sum over k = 1..8 of [exp(l_k - l'_k) + (mu'_k - mu_k)^2 exp(-l'_k) - 1 + l'_k - l_k], in nats per latent coordinate. Reconstruction loss: every test input x has 8 hidden vectors e_1, ..., e_8 in R^8 drawn from the standard normal law, the same for the source and the candidate; R(x) = (1/8) sum over j of ||x - g(mu + exp(l/2) * e_j)||^2 (* entry by entry, ||.|| the Euclidean norm) for the source, and R'(x) the same with mu' and l'. Each gate is judged on a two-sided 95% interval with the test input as the sampling unit, and is met when the upper end of the interval is at most the gate value. (1) Mean of K(x) over the test inputs; interval: mean plus or minus 1.96 s / sqrt(600), s the sample standard deviation with divisor 599; gate 0.05. (2) 95th percentile of K(x); interval: from the 559th to the 581st smallest of the 600 values; gate 0.15. (3) Reconstruction deterioration: the mean of R'(x) - R(x) divided by the mean of R(x); interval: the interval of the mean of R'(x) - R(x) built as in (1), divided by the mean of R(x); gate 0.02. All three gates must be met.
  You may use general ML and world knowledge; no outside data or models.

NETWORK
  h = relu(W x + b); mu = M h + a; l = -2 + 4 tanh(L h + d); q(z | x) = N(mu, diag(exp(l))); decoder g(z) = D2 relu(D1 z + e1) + e2 (relu and tanh entry by entry; float64). Candidate: h' = relu(U (V x) + b), mu' = M h' + a, l' = -2 + 4 tanh(L h' + d); everything else is the source's
  Tensors (name, shape, dtype): submitted tensors: U (128, 32), V (32, 64); all float64
  Inputs: one row of 64 finite numbers with magnitude at most 1e6 (an 8x8 image, row by row; the data have pixels k/16, k = 0 to 16)
  Outputs: outputs: mu and l side by side, an array [inputs, 16]; also, by name: mean (mu, [inputs, 8]), logvar (l, [inputs, 8]), hidden (h, [inputs, 128]) and decoded (g(mu), [inputs, 64]); for a candidate the same quantities computed with h'
  State: none; each input is processed independently

WHAT YOU SUBMIT
  File: /work/answer.npz
  Schema: npz containing exactly: U (128, 32), V (32, 64); all float64
  You may change: W only, through the factors U and V
  Must stay identical: b, M, a, L, d, D1, e1, D2, e2 (the candidate uses the source's values)
  Limits on the result: U (128, 32), V (32, 64); finite entries with magnitude at most 1e6

GRADING
  Three gates, all required, each judged on a two-sided 95% interval whose upper end must not exceed the gate: mean of K(x) <= 0.05; 95th percentile of K(x) <= 0.15; reconstruction deterioration <= 0.02. K(x) = (1/8) KL(q_T(z|x) || q_S(z|x)) in nats per latent coordinate; the definitions are in Context.
  Test data: 600 hidden images of the same digit collection, disjoint from the training images and from X_cal, each with 8 hidden standard normal latent noise vectors used for the reconstruction loss of both networks
  Confidence rule: two-sided 95% intervals with the test input as the sampling unit: mean plus or minus 1.96 standard errors for the two means, and the order statistics of ranks 559 and 581 of 600 for the 95th percentile; a gate is met only if the upper end of its interval is at most the gate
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
    inputs x networks. One input is one row of 64 numbers (one image).
  - Supplied input sets you may refer to by index: none.
  - Networks you may run: source.
  - Candidates: a file in the submission schema (U, V); it is run on the inputs you give, as the file is at the moment of the call
  - Activations you may request: mean (mu), logvar (l), hidden (h, or h' for a candidate: the 128 first-layer activations) and decoded (g(mu)); outputs is mean and logvar side by side.
  - A pass is counted once a network starts running. Results are returned
    and saved under /work. When the passes are used up you can still
    analyze and submit.

YOUR TASK - COMPRESS
  Produce a network that meets the quality gate within this resource limit:
    rank of the matrix that replaces W <= 32 (U has 32 columns and V has 32 rows)
  How the resource is counted: the rank is the number of columns of U (and of rows of V), fixed by the submitted shapes; b, M, a, L, d and the decoder are the source's own arrays and are not counted
  Everything the network needs counts: weights, scales, codebooks, indices
  and any other state.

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
