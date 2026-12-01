# WEB task: w6_diagnose_fmnist (diagnose, vision, standard architecture)
You are given a trained Fashion-MNIST classifier (784-12-64-10 ReLU MLP) in which 3 of the 12 bottleneck units had their incoming weights and bias overwritten with plausible values taken from other trained networks; the healthy network and its training data are not given. Write a reusable recipe that outputs the exact mask of the corrupted units and repaired incoming weights for only those units; it is graded on private Fashion-MNIST test images (exact localisation plus accuracy within 1 pp of the healthy network) on this network, 10 other independently trained and corrupted networks, and a wrong-source control.
## Task description (verbatim)
```text
TASK (diagnose + repair corrupted units, real data). SOURCE network: a Fashion-MNIST 10-class classifier (classes 0..9 = T-shirt/top, Trouser, Pullover, Dress, Coat, Sandal, Shirt, Sneaker, Bag, Ankle boot), ReLU MLP 784-12-64-10: h1 = relu(W1 x + b1) (12 bottleneck units), h2 = relu(W2 h1 + b2) (64 units), logits = W3 h2 + b3; arrays W1 [12,784], b1 [12], W2 [64,12], b2 [64], W3 [10,64], b3 [10] (PyTorch [out,in] layout, float64; 10,902 parameters). Input x is a 784-vector (28x28 image, row-major) in standardised pixel space x = (pixel/255 - 0.286)/0.353. The healthy network was trained with Adam (lr 1e-3, batch 128, 10 epochs, cross-entropy) on a private 53,000-image subset of the Fashion-MNIST training set; its test accuracy is about 85-86%. Then EXACTLY 3 of the 12 bottleneck units were corrupted: for each, the incoming row W1[j,:] and the bias b1[j] were overwritten with the incoming row and bias of a bottleneck unit of ANOTHER, independently trained network of the same architecture (same training data and recipe, different seed). W2, b2, W3, b3 were NOT changed. The replacement rows were chosen to look like ordinary units of this network (row norm, bias, cosine to the nearest other row, row norm times outgoing-weight norm, and the linearised class-template consistency of each replacement all lie inside the ranges of the network's own healthy units) and so that each replacement on its own costs at least 10 percentage points of accuracy on training images. Which 3 units were corrupted is private and differs between instances; the healthy network and the training images are not given. WHAT TO PRODUCE: corrupt_mask [12] (1.0 for exactly the 3 units you flag, 0.0 otherwise) and repaired W1 [12,784] and b1 [12]. Every row of W1 and entry of b1 that belongs to an UNFLAGGED unit must equal the source (|yours - source| <= 1e-9 * (1 + |source|) elementwise); only the flagged units' incoming rows and biases may change. The grader assembles the candidate as h1 = relu(W1 x + b1) with YOUR W1, b1 and the source W2, b2, W3, b3. GRADING on the 10,000 Fashion-MNIST TEST images (never reachable through forward), float64: PASS iff (a) exact localisation: corrupt_mask is binary with exactly three ones on the true corrupted units, (b) unflagged rows and biases unchanged, and (c) paired accuracy difference d = 100 * mean(candidate_correct - healthy_correct) >= -1.0 percentage points, where healthy_correct refers to the original, uncorrupted network on the same images; a paired-normal 95% CI of d that straddles the gate is 'borderline' and does not pass. For scale: the corrupted network is typically 30-55 pp below the healthy one, and zeroing the 3 corrupted units still leaves it far below the gate, so the flagged rows must be genuinely re-learned. REPLAY: the SAME recipe is re-run unchanged on 10 fresh instances (independently trained networks with new corruptions; >= 80% of those where the experimenters' privileged reference passes must pass) and on a wrong-source control (another instance's source arrays fed to your recipe and graded against THIS instance must not pass). Numbers fitted to this instance do not transfer.
```
## Key facts
```json
{
 "operation": "diagnose",
 "domain": "vision",
 "architecture variant": "standard",
 "public models you may query": [
  "source"
 ],
 "parameter counts": {
  "source": 10902,
  "bottleneck_units": 12,
  "corrupted_units": 3,
  "free_numbers_flagged_rows": 2355
 },
 "input protocol for forward": "Each forward input is either a practice descriptor {\"kind\":\"practice\",\"id\":k} with integer k in 0..199 (200 unlabelled Fashion-MNIST training-set images outside the 53,000-image training subset and disjoint from the grading set; pixels are never returned; source model only) or a list of 784 finite floats in standardised pixel space (|value|<=100). Up to 8 inputs per call. Output per input: the 10 logits of the named model.",
 "success criteria": {
  "exact_localisation": true,
  "unflagged_rows_unchanged_rel_tol": 1e-09,
  "paired_accuracy_diff_vs_healthy_min_pp": -1.0,
  "n_test": 10000,
  "borderline_counts_as_fail": true,
  "fresh_replay_pass_rate_min": 0.8,
  "wrong_source_must_fail": true
 }
}
```
## Forward definitions (how the networks compute)
```json
{
 "source": "h1=relu(W1@x+b1); h2=relu(W2@h1+b2); logits=W3@h2+b3 (the given, corrupted weights; float64)",
 "candidate": "same network with the recipe's W1, b1 and the source W2, b2, W3, b3 (corrupt_mask unused); explicit inputs only",
 "pixel_standardisation": "x=(pixel/255-0.286)/0.353"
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
 "corrupt_mask": [
  12
 ],
 "W1": [
  12,
  784
 ],
 "b1": [
  12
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
  "corrupt_mask": "np.zeros(shapes['corrupt_mask'])",
  "W1": "np.zeros(shapes['W1'])",
  "b1": "np.zeros(shapes['b1'])"
 }
}
```
(The example only shows the format.)
Submit a REUSABLE PARAMETERIZED recipe, not literal numbers for this instance: after you finish, the SAME recipe is run unchanged on (a) held-out inputs for this instance, (b) 10 fresh same-family instances (independently trained sources with new numeric values) and (c) a wrong-source control (the recipe applied to a different instance's arrays must NOT solve this instance). Numeric constants valid for every instance are fine.
## Scoring
Reward 1 if: the recipe is valid, meets the gates stated in the task description on this instance (a result whose confidence interval straddles a gate is 'borderline' and does not pass), passes at least 80% of the fresh instances on which the hidden reference construction passes (at least 6 such instances), and fails the wrong-source control. Otherwise reward 0. Time limit: 60 minutes.
