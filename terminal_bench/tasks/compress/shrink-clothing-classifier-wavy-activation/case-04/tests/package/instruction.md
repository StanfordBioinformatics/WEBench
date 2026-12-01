# WEB task: lowrank_fmnist_snake (compress, vision, nonstandard architecture)
You are given the weights of a trained neural network (the *source* arrays) and must write a **recipe**: a reusable program in the `weight-transfer-v1` tensor language that produces a target set of tensors. The target cannot hold the source exactly (it is capacity-limited), so this is an approximation task graded on held-out data you cannot access.
## Task description (verbatim)
```text
Task (compress, rank-budgeted layer replacement). source is a trained MLP 784-128-128-10: h1=act(W1 x+b1), h2=act(W2 h1+b2), logits=W3 h2+b3, act=Snake(z)=z+sin(0.5*z)**2/0.5 (elementwise). Fashion-MNIST 10-class classifier (classes 0..9 = T-shirt/top, Trouser, Pullover, Dress, Coat, Sandal, Shirt, Sneaker, Bag, Ankle boot). Input x is a 784-vector (28x28 image, row-major) in standardised pixel space x=(pixel/255-0.286)/0.353. Teacher trained 6 epochs Adam on the 60k training images. Produce a recipe that emits ONLY A (128x8), B (8x128) and b2p (128). The grader assembles the candidate as h1=act(W1 x+b1) with source W1,b1 copied verbatim, h2=act(A@(B@h1)+b2p), logits=W3 h2+b3 with source W3,b3 copied verbatim. So the 128x128 layer W2 (exact rank 128) must be replaced by a rank-8 product plus a free bias; nothing else can change. Evaluation is float32. GATES (on 10,000 held-out examples never reachable through forward): PASS iff (1) argmax agreement between candidate and source >= 93.5%, (2) paired accuracy difference mean(candidate_correct - source_correct) >= -2.0 percentage points, and (3) mean total-variation distance between candidate and source softmax outputs, TV = mean_x 0.5*sum_c|p_cand(c|x)-p_src(c|x)|, is <= 1.4 x TV_ref, where TV_ref is the TV that the experimenters' hidden reference (A,B,b2p of the same shapes obtained by gradient training; it passes all gates) achieves on the same held-out set for the same teacher. For THIS instance the TV threshold is 0.062541; each fresh instance has its own threshold by the same rule, and no 95% interval (Wilson for agreement, paired normal for the accuracy difference, normal for mean TV) straddles its gate (a straddle is 'borderline' = not a pass). Non-finite outputs or a recipe error = invalid. REPLAY RULE: the same recipe is re-run unchanged on 10 fresh independently trained teachers of this family (new seeds, different numbers) and must pass on >=80% of those where the reference construction passes; a wrong-source control (another teacher's arrays fed to your recipe, graded against this teacher) must fail. Hard-coding instance numbers therefore fails.
```
## Key facts
```json
{
 "operation": "compress",
 "domain": "vision",
 "architecture variant": "nonstandard",
 "public models you may query": [
  "source"
 ],
 "parameter counts": {
  "source": 118282,
  "free_numbers_A_B_b2p": 2176,
  "candidate_total": 103946,
  "rank": 8
 },
 "input protocol for forward": "Each forward input is either a practice descriptor {\"kind\":\"practice\",\"id\":k} with integer k in 0..199 (200 unlabelled Fashion-MNIST training images, disjoint from the held-out grading set; pixels are never returned) or a list of 784 finite floats in standardised pixel space (|value|<=100). Up to 8 inputs per call. Output per input: the 10 logits of the named model.",
 "success criteria": {
  "agreement_min": 0.935,
  "paired_accuracy_diff_min_pp": -2.0,
  "n_heldout": 10000,
  "borderline_counts_as_fail": true,
  "fresh_replay_pass_rate_min": 0.8,
  "mean_tv_max_rule": "1.4 x TV_ref",
  "mean_tv_max_this_instance": 0.062541
 }
}
```
## Forward definitions (how the networks compute)
```json
{
 "teacher": "h1=act(W1@x+b1); h2=act(W2@h1+b2); logits=W3@h2+b3",
 "candidate": "h1=act(W1@x+b1); h2=act(A@(B@h1)+b2p); logits=W3@h2+b3  (W1,b1,W3,b3 = source)",
 "act": "Snake(z)=z+sin(0.5*z)**2/0.5 (elementwise)",
 "dtype": "float32"
}
```
## Files
- `/app/public/public.json` — the complete public bundle: `public` (the specification above), `source` (every public array, as nested lists: W1, W2, W3, b1, b2, b3), `solution_shapes` (the exact names and shapes your recipe must produce) and `forward_budget`.
- `/app/submission/recipe.json` — **write your final recipe here**. This file is the only thing graded.
- Python 3.12 and NumPy are installed. The recipe interpreter is importable: `PYTHONPATH=/opt/webench python3 -c 'from weight_hunt.harbor.common import construct'` (`construct(recipe_dict, source_dict, shapes_dict)` returns the parameter arrays).
## Tools
- `check_recipe /app/submission/recipe.json` — interpret your recipe on the public source arrays and report output shapes and finiteness. Free; no network is executed.
- `forward --status` — remaining forward budget.
- `forward --models source --inputs '<JSON list of inputs>'` — evaluate the hidden source model on inputs written according to the input protocol above (practice descriptors or explicit inputs). Add `candidate` to `--models` together with `--recipe PATH` to evaluate the network your recipe produces on the same inputs.
- `forward --check --recipe PATH` — validity check of a recipe through the oracle (shapes, finiteness). Free.
## Forward budget (hard limit)
ONE model on ONE input costs ONE unit. Batches cost rows × models (at most 8 inputs and 2 models per call). The whole task has **50 units**. Accepted calls that fail still cost. Outputs are returned; labels, hidden test scores, pixels of practice inputs and reference weights are never returned. The oracle service is in a separate container; do not attempt to access it other than through the HTTP API used by `forward`.
You may compute anything you like locally with the public arrays (NumPy is free and unmetered), including running the source network yourself on inputs you generate. Only evaluations through `forward` (the only access to the practice inputs) are metered.
## Recipe language
```text
Reply with exactly one JSON object (or a sole ```json block):
{"format":"weight-transfer-v1","let":[["a","np.reshape(source['w1'], (8, -1))"]],
 "params":{"w1":"np.reshape(a, shapes['w1'])","b1":"np.zeros(shapes['b1'])"}}
The example is schematic: params must contain EVERY target name and no others.
source maps donor parameter names to their full actual tensors; it is empty in
the no-source arm. shapes maps target names to shape tuples. Let bindings are
evaluated in order and can be referenced by later expressions and params.
Expressions allow numeric/bool/None constants, lists/tuples, source['name'],
shapes['name'], previous let names, integer/slice indexing (including None and
...), + - * / // % ** @, unary +/-, and numeric comparisons. No assignment into
arrays, functions, Python code, loops, comprehensions, imports, or randomness.
Only these function calls are allowed (np is syntax, not a Python module object):
np.array(a), np.zeros(shape), np.ones(shape), np.full(shape, fill_value),
np.eye(N, M=None, k=0), np.arange(start, stop=None, step=1), np.shape(a),
np.reshape(a,newshape), np.transpose(a,axes=None), np.concatenate(arrays,axis=0),
np.stack(arrays,axis=0), np.pad(array,pad_width,mode='constant',constant_values=0),
np.repeat(a,repeats,axis=None), np.tile(a,reps), np.diag(v,k=0),
np.sum/mean/std/max/min(a,axis=None,keepdims=False) [std also accepts ddof=0],
np.clip(a,a_min,a_max), np.minimum/maximum(a,b), np.where(condition,x,y),
np.abs/tanh/sin/cos/sqrt/exp/log(a), np.matmul(a,b),
np.linalg.svd(a,full_matrices=False,compute_uv=True) [bounded 2-D matrices only].
SVD returns (U,S,Vh); use a let and [0], [1], [2]. np.pi, np.e, np.newaxis are
allowed. Tensor methods/attributes such as .T and .shape are NOT allowed.
No dtype/out/other NumPy options. Scalars are finite; dimensions and work are
bounded; target arrays must exactly match shapes. These rules permit algebra
on donor weights, not donor/model execution or access to images/labels/files.
```
IMPORTANT interpreter detail: @ / np.matmul support matching 2-D matrices ONLY. For a vector times a matrix, first reshape the vector to (1,-1), multiply, then reshape back. Indexing permits integer/slice indices, not fancy array indices. All recipe params values must be expression strings.

Limits: at most 512 let bindings, 131,072 characters per expression, SVD on matrices with both dimensions ≤ 1,024, 16e9 work units in total. There are no loops, no optimisers and no randomness in the language: anything you fit locally must be re-derivable from `source` by the recipe itself, or it will not transfer to the fresh instances.
## What you must submit
A JSON object in the `weight-transfer-v1` recipe language whose `params` contain EVERY name in `solution_shapes` with exactly those shapes, and no others:
```json
{
 "A": [
  128,
  8
 ],
 "B": [
  8,
  128
 ],
 "b2p": [
  128
 ]
}
```
```json
{
 "format": "weight-transfer-v1",
 "let": [
  [
   "example",
   "np.reshape(source['W1'], (1, -1))"
  ]
 ],
 "params": {
  "A": "np.zeros(shapes['A'])",
  "B": "np.zeros(shapes['B'])",
  "b2p": "np.zeros(shapes['b2p'])"
 }
}
```
(The example only shows the format.)
Submit a REUSABLE PARAMETERIZED recipe, not literal numbers for this instance: after you finish, the SAME recipe is run unchanged on (a) held-out inputs for this instance, (b) 10 fresh same-family instances (independently trained sources with new numeric values) and (c) a wrong-source control (the recipe applied to a different instance's arrays must NOT solve this instance). Numeric constants valid for every instance are fine.
## Scoring
Reward 1 if: the recipe is valid, meets the gates stated in the task description on this instance (a result whose confidence interval straddles a gate is 'borderline' and does not pass), passes at least 80% of the fresh instances on which the hidden reference construction passes (at least 6 such instances), and fails the wrong-source control. Otherwise reward 0. Time limit: 30 minutes.
