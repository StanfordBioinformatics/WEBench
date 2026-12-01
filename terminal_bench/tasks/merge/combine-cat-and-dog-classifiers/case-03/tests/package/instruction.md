# WEB task: w6_merge_animals (merge, vision, nonstandard architecture)
You are given two image classifiers of the same convolutional architecture (about 226k parameters each): source A was trained on hidden photos of 6 cat breeds, source B independently on hidden photos of 6 dog breeds. Write a reusable `weight-transfer-v1` recipe that outputs ONE network of the same architecture with a 12-way head classifying all 12 breeds; it is graded on hidden test photos (12-way accuracy relative to a stated per-instance level and per-subset floors), on 10 fresh independently trained pairs with new breed subsets, and on a wrong-source control.
## Task description (verbatim)
```text
Task (merge, real photos). All networks here classify natural colour photographs of animals of two species (cats and dogs) by BREED. Input x: a 3x64x64 tensor (channels R,G,B; rows; columns; NCHW layout), the centre-square crop of a photo resized to 64x64, standardised per channel x_c = (pixel/255 - mean_c)/std_c with mean = (0.485, 0.456, 0.406), std = (0.229, 0.224, 0.225). All convolutions are cross-correlations as in PyTorch Conv2d (weights out x in/groups x kh x kw, plus bias). Architecture (the same for both sources and for your output; 226,390 parameters with a 6-way head): c1_W (48,3,5,7), c1_b (48): conv 3->48, kernel 5x7 (height x width), stride 4, zero padding (2,3), ReLU -> 48x16x16; c2_W (48,48,3,3), c2_b (48): conv 48->48, 3x3, dilation 2, padding 2, ReLU, then 2x2 max-pool -> 48x8x8; c3_W (128,48,1,7), c3_b (128): conv 48->128, kernel 1x7, padding (0,3), ReLU -> 128x8x8; c4_W (128,1,7,1), c4_b (128): depthwise conv (groups=128), kernel 7x1, padding (3,0), ReLU -> h (128x8x8); c5_W (128,128,3,3), c5_b (128): residual block r = h + ReLU(conv3x3(h), padding 1); att_v (128): attention pooling, score s_q = att_v . r[:,q] at each of the 64 positions q, a = softmax(s) over positions, pooled = sum_q a_q r[:,q] (128); fc_W (64,128), fc_b (64): f = ReLU(fc_W pooled + fc_b); head_W (k,64), head_b (k): logits = head_W f + head_b. source contains TWO such classifiers: source A (arrays A_c1_W, ..., A_head_b; k = 6) was trained on hidden photos of 6 CAT breeds only, its logit j is cat breed j; source B (arrays B_c1_W, ..., B_head_b; k = 6) was trained, independently (own random init and data order), on hidden photos of 6 DOG breeds only, its logit j is dog breed j. Neither source ever saw a photo of the other species. Each source was trained from scratch for 40 epochs (AdamW, one-cycle lr 0.002, weight decay 0.0005, batch 64, cross-entropy, random horizontal flips and +-4 pixel shifts) on a hidden random 90% of the hidden training photos of its own breeds (on the order of a hundred photos per breed). No photos are provided. Produce a recipe that emits ONE merged network of the SAME architecture (arrays c1_W, c1_b, ..., att_v, fc_W, fc_b with the shapes above, and head_W (12,64), head_b (12)); 226,780 numbers. Merged logit j < 6 is source A's breed j; merged logit 6+j is source B's breed j; prediction = argmax. Evaluation is float64. GATES (on the hidden test photos of these 12 breeds, a few hundred photos in total, never reachable through forward): PASS iff (1) 12-way accuracy >= 40.33% (= the experimenters' privileged oracle for THIS instance, 46.33%, minus 6 points; the oracle is a network of this architecture trained with privileged access to the hidden labelled training photos: pre-trained on photos of many breeds of both species, then fine-tuned on the training photos of these 12 breeds with labels and distillation from the two sources), and (2) for EACH source's breed set, the 12-way accuracy of the merged network on the test photos of those breeds >= 25%; and no 95% Wilson interval straddles its gate (a straddle is 'borderline' = not a pass). For orientation: chance is 8.3%. On every fresh instance the accuracy gate is that instance's own oracle accuracy minus 6 points and the per-subset floor is the same 25%. Non-finite outputs or a recipe error = invalid. REPLAY RULE: the same recipe is re-run unchanged on 10 fresh instances of this family (independently trained source pairs with new seeds, training subsets and new random sets of 6 cat and 6 dog breeds) and must pass on >=80% of those where the experimenters' oracle passes (at least 6); a wrong-source control (another instance's arrays fed to your recipe, graded against this instance) must fail.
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
  "each_source": 226390,
  "merged_output": 226780
 },
 "input protocol for forward": "Each forward input is either a practice descriptor {\"kind\":\"practice\",\"id\":k} with integer k in 0..71 (72 unlabelled photos of this instance's 12 breeds, in a random order, outside every training subset and disjoint from the graded test photos; pixels are never returned) or a nested list of shape 3x64x64 of finite floats in standardised input space (|value| <= 10). Up to 8 inputs per call. Output per input: the logits of the named model (6 for source_a / source_b, 12 for candidate).",
 "success criteria": {
  "accuracy_min": 0.4033,
  "oracle_accuracy": 0.46333,
  "margin": 0.06,
  "group_accuracy_min": 0.25,
  "borderline_counts_as_fail": true,
  "fresh_replay_pass_rate_min": 0.8,
  "wrong_source_must_fail": true
 }
}
```
## Forward definitions (how the networks compute)
```json
{
 "source_a": "the architecture above with A_* arrays; logits (6) over A's cat breeds",
 "source_b": "the architecture above with B_* arrays; logits (6) over B's dog breeds",
 "candidate": "the architecture above with your arrays; logits (12): A's breeds then B's breeds",
 "dtype": "float64"
}
```
## Files
- `/app/public/public.json` — the complete public bundle: `public` (the specification above), `source` (every public array, as nested lists: A_att_v, A_c1_W, A_c1_b, A_c2_W, A_c2_b, A_c3_W, A_c3_b, A_c4_W, A_c4_b, A_c5_W, A_c5_b, A_fc_W, A_fc_b, A_head_W, A_head_b, B_att_v, B_c1_W, B_c1_b, B_c2_W, B_c2_b, B_c3_W, B_c3_b, B_c4_W, B_c4_b, B_c5_W, B_c5_b, B_fc_W, B_fc_b, B_head_W, B_head_b), `solution_shapes` (the exact names and shapes your recipe must produce) and `forward_budget`.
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
  48,
  3,
  5,
  7
 ],
 "c1_b": [
  48
 ],
 "c2_W": [
  48,
  48,
  3,
  3
 ],
 "c2_b": [
  48
 ],
 "c3_W": [
  128,
  48,
  1,
  7
 ],
 "c3_b": [
  128
 ],
 "c4_W": [
  128,
  1,
  7,
  1
 ],
 "c4_b": [
  128
 ],
 "c5_W": [
  128,
  128,
  3,
  3
 ],
 "c5_b": [
  128
 ],
 "att_v": [
  128
 ],
 "fc_W": [
  64,
  128
 ],
 "fc_b": [
  64
 ],
 "head_W": [
  12,
  64
 ],
 "head_b": [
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
   "np.reshape(source['A_att_v'], (1, -1))"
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
