# WEB task: w6_merge_animals2 (merge, vision, nonstandard architecture)
You are given two image classifiers of the same small convolutional architecture, each trained on hidden natural photographs of its own 5 animal breeds (one source only cat breeds, the other only dog breeds). Write a reusable `weight-transfer-v1` recipe that outputs ONE network of the same architecture with a 10-way head classifying all 10 breeds; it is graded on hidden test photos (10-way accuracy against a stated per-instance level and per-subset floors), on 10 fresh independently trained pairs with new breeds, and on a wrong-source control.
## Task description (verbatim)
```text
Task (merge, real data). The data are natural photographs of animal breeds (cats and dogs); breeds are identified by arbitrary integer ids. Each photo is a 64x64 RGB image; the network input x is a 3x32x32 tensor (channel-major, NCHW): the photo averaged over 2x2 pixel blocks, scaled to [0,1] and standardised per channel, x[c]=(v-m_c)/s_c with m=(0.485,0.456,0.406), s=(0.229,0.224,0.225). source contains TWO classifiers of the same convolutional architecture (PyTorch Conv2d semantics, i.e. cross-correlation with zero padding; ReLU after every conv and after f1; max-pool = 2x2 max, stride 2): c1: conv 3->16, kernel 3x5, padding (1,2) [W 16x3x3x5, b 16]; ReLU; max-pool -> 16x16x16. c2: conv 16->32, kernel 5x3, padding (2,1) [W 32x16x5x3, b 32]; ReLU; max-pool -> 32x8x8. c3: conv 32->64, kernel 3x3, dilation 2, padding 2 [W 64x32x3x3, b 64]; ReLU; max-pool -> 64x4x4. flatten channel-major (index = channel*16 + row*4 + col) -> 1024; f1: Linear 1024->64 [W 64x1024, b 64]; ReLU; f2: Linear 64->k [W kx64, b k]; logits. Each source has k=5 outputs (92,869 parameters). Source A (arrays A_c1_W, A_c1_b, ..., A_f2_W, A_f2_b) classifies ONLY the breeds A_breeds = [8, 10, 20, 24, 29] (logit j = breed A_breeds[j]); source B (B_c1_W, ..., B_f2_b) classifies ONLY B_breeds = [0, 6, 7, 19, 36]. The two breed sets are disjoint; one source's 5 breeds are all cat breeds and the other's all dog breeds (which is which varies per instance). Each source was trained independently (own init and data order) for 40 epochs (AdamW lr 0.002, weight decay 0.0005, batch 64, cosine schedule, random horizontal flips and +-2 pixel translations, cross-entropy) on a small number (on the order of a hundred) of hidden training photos of EACH of its own 5 breeds; neither source ever saw a photo of the other's breeds. No photos are provided. Produce a recipe that emits ONE merged network of the same architecture with a 10-way head: c1_W, c1_b, c2_W, c2_b, c3_W, c3_b, f1_W, f1_b (same shapes as above), f2_W (10x64), f2_b (10). OUTPUT ORDER: merged logit j is breed ORDER[j], ORDER = A_breeds followed by B_breeds = [8, 10, 20, 24, 29, 0, 6, 7, 19, 36]; predicted breed = ORDER[argmax]. Evaluation is float64. GATES (on the private test photos of these 10 breeds, never reachable through forward): PASS iff (1) 10-way accuracy >= 0.3980 and (2) for EACH source's breed set, the 10-way accuracy on the test photos of those 5 breeds >= 0.20, and no 95% Wilson interval straddles its gate (a straddle is 'borderline' = not a pass). The accuracy gate is the instance's ORACLE accuracy minus 0.07: the oracle is the experimenters' merge fine-tuned with labels on the hidden training photos of all 10 breeds (it reaches about the accuracy of a network of this architecture trained jointly on the 10 breeds), so it passes; each fresh instance has its own gate by the same rule. Non-finite outputs or a recipe error = invalid. REPLAY RULE: the same recipe is re-run unchanged on 10 fresh instances of this family (independently trained source pairs with new seeds and new random breed sets, 5 cat breeds on one side and 5 dog breeds on the other, given in their A_breeds / B_breeds) and must pass on >=80% of those where the experimenters' reference passes (at least 6); a wrong-source control (another instance's arrays fed to your recipe, graded against this instance) must fail.
```
## Key facts
```json
{
 "operation": "merge",
 "domain": "vision",
 "architecture variant": "nonstandard",
 "public models you may query": [
  "source_a",
  "source_b"
 ],
 "parameter counts": {
  "each_source": 92869,
  "merged_output": 93194
 },
 "input protocol for forward": "Each forward input is either a practice descriptor {\"kind\":\"practice\",\"id\":k} with integer k in 0..39 (40 unlabelled photos of these 10 breeds, not used to train any source and disjoint from the graded test photos; pixels are never returned) or a list of 3072 finite floats (the standardised 3x32x32 input, channel-major, |value|<=100). Up to 8 inputs per call. Output per input: the logits of the named model (5 for source_a / source_b, 10 for candidate).",
 "success criteria": {
  "accuracy_min": 0.398,
  "group_accuracy_min": 0.2,
  "borderline_counts_as_fail": true,
  "fresh_replay_pass_rate_min": 0.8,
  "wrong_source_must_fail": true
 }
}
```
## Forward definitions (how the networks compute)
```json
{
 "source_a": "logits(5) of source A on input x (architecture above); logit j = breed A_breeds[j]",
 "source_b": "logits(5) of source B on input x; logit j = breed B_breeds[j]",
 "candidate": "logits(10) of your merged network; logit j = breed (A_breeds+B_breeds)[j]",
 "dtype": "float64"
}
```
## Files
- `/app/public/public.json` — the complete public bundle: `public` (the specification above), `source` (every public array, as nested lists: A_breeds, A_c1_W, A_c1_b, A_c2_W, A_c2_b, A_c3_W, A_c3_b, A_f1_W, A_f1_b, A_f2_W, A_f2_b, B_breeds, B_c1_W, B_c1_b, B_c2_W, B_c2_b, B_c3_W, B_c3_b, B_f1_W, B_f1_b, B_f2_W, B_f2_b), `solution_shapes` (the exact names and shapes your recipe must produce) and `forward_budget`.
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
 "c1_W": [
  16,
  3,
  3,
  5
 ],
 "c1_b": [
  16
 ],
 "c2_W": [
  32,
  16,
  5,
  3
 ],
 "c2_b": [
  32
 ],
 "c3_W": [
  64,
  32,
  3,
  3
 ],
 "c3_b": [
  64
 ],
 "f1_W": [
  64,
  1024
 ],
 "f1_b": [
  64
 ],
 "f2_W": [
  10,
  64
 ],
 "f2_b": [
  10
 ]
}
```
```json
{
 "format": "weight-transfer-v1",
 "let": [
  [
   "example",
   "np.reshape(source['A_breeds'], (1, -1))"
  ]
 ],
 "params": {
  "c1_W": "np.zeros(shapes['c1_W'])",
  "c1_b": "np.zeros(shapes['c1_b'])",
  "c2_W": "np.zeros(shapes['c2_W'])"
 }
}
```
(The example only shows the format.)
Submit a REUSABLE PARAMETERIZED recipe, not literal numbers for this instance: after you finish, the SAME recipe is run unchanged on (a) held-out inputs for this instance, (b) 10 fresh same-family instances (independently trained sources with new numeric values) and (c) a wrong-source control (the recipe applied to a different instance's arrays must NOT solve this instance). Numeric constants valid for every instance are fine.
## Scoring
Reward 1 if: the recipe is valid, meets the gates stated in the task description on this instance (a result whose confidence interval straddles a gate is 'borderline' and does not pass), passes at least 80% of the fresh instances on which the hidden reference construction passes (at least 6 such instances), and fails the wrong-source control. Otherwise reward 0. Time limit: 60 minutes.
