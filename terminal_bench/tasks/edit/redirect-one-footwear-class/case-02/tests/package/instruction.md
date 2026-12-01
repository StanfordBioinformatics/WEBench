# WEB task: w6_edit_fmnist (edit, vision, standard architecture)
You are given a Fashion-MNIST classifier (ReLU MLP 784-128-128-10) that was trained with two footwear classes merged into one label. Write a reusable recipe that outputs the factors (U, V) of a rank-4 update of its second layer so that the images of one specified half of the merged class are predicted as a specified third class while the other half and all other images keep the network's predictions. It is graded on the 10,000 Fashion-MNIST test images for this network, for 10 fresh independently trained networks (replay) and on a wrong-source control.
## Task description (verbatim)
```text
Task (edit, real data). source is a Fashion-MNIST classifier, a ReLU MLP 784-128-128-10 (118,282 parameters): h1=relu(W1 x+b1) (W1 128x784), h2=relu(W2 h1+b2) (W2 128x128), logits=W3 h2+b3 (W3 10x128); prediction = argmax of the 10 logits. Classes 0..9 = T-shirt/top, Trouser, Pullover, Dress, Coat, Sandal, Shirt, Sneaker, Bag, Ankle boot. Input x is a 784-vector (28x28 image, row-major) in standardised pixel space x=(pixel/255-0.286)/0.353. The source was trained (Adam lr 1e-3, batch 128, 6 epochs, cross-entropy) on the 60,000 Fashion-MNIST training images with a COARSE footwear labelling: classes 5 (Sandal) and 7 (Sneaker) were merged under label 5 (output 7 was never a training target); all other classes kept their labels. The training images and labels are not provided. EDIT: every image whose true class is 7 (Sneaker) (the sub-concept) must now be predicted as 9 (Ankle boot); images whose true class is 5 (Sandal) (the other half of the merged class) and all images of the other 8 classes must keep the source's prediction (whatever it is). The ONLY allowed change is a rank-4 update of the augmented second layer: the recipe emits U (128x4) and V (129x4); the grader builds the edited network as h2=relu(W2 h1+b2+U (V^T [h1;1])) (i.e. [W2|b2] += U V^T, the last row of V multiplies the constant 1), with every other source array copied verbatim. Evaluation is float32. GATES, measured on the 10,000 Fashion-MNIST test images (never reachable through forward), with sets defined by the TRUE test labels: (1) edit success = fraction of the 1,000 Sneaker images predicted 9 >= 0.88; (2) sibling preservation = fraction of the 1,000 Sandal images whose edited prediction equals the source prediction >= 0.90; (3) rest preservation = the same agreement on the other 8,000 test images >= 0.96. PASS iff all three hold and no Wilson 95% interval straddles its gate (a straddle is 'borderline' = not a pass). Non-finite outputs or a recipe error = invalid. The edit specification is also given as source arrays: edit_spec = [sub_class, keep_class, target_class, merged_label, unused_output] and one-hot vectors sub_onehot, keep_onehot, target_onehot, merged_onehot (length 10). REPLAY RULE: the same recipe is re-run unchanged on 10 fresh independently trained sources (new seeds); a fresh source may use another footwear configuration from this list: [Sandal+Sneaker merged as 5: Sneaker -> Ankle boot, Sandal kept]; [Sandal+Sneaker merged as 5: Sandal -> Ankle boot, Sneaker kept]; [Sneaker+Ankle boot merged as 7: Ankle boot -> Sandal, Sneaker kept]; [Sneaker+Ankle boot merged as 7: Sneaker -> Sandal, Ankle boot kept]; [Sandal+Ankle boot merged as 5: Ankle boot -> Sneaker, Sandal kept]; [Sandal+Ankle boot merged as 5: Sandal -> Sneaker, Ankle boot kept]. Each fresh source is graded with its own configuration (read it from edit_spec / the one-hot arrays) and the recipe must pass on >= 80% of the fresh sources on which the experimenters' privileged reference passes (at least 6); a wrong-source control (another source's arrays fed to your recipe, graded against this source) must fail. Hard-coding instance numbers therefore fails.
```
## Key facts
```json
{
 "operation": "edit",
 "domain": "vision",
 "architecture variant": "standard",
 "public models you may query": [
  "source"
 ],
 "parameter counts": {
  "source": 118282,
  "U": 512,
  "V": 516,
  "rank": 4
 },
 "input protocol for forward": "Each forward input is either a practice descriptor {\"kind\":\"practice\",\"id\":k} with integer k in 0..199 (200 unlabelled Fashion-MNIST training images, disjoint from the graded test images; pixels are never returned) or a list of 784 finite floats in standardised pixel space (|value|<=100). Up to 8 inputs per call. Output per input: the 10 logits of the named model (source, or candidate = your edit).",
 "success criteria": {
  "edit_min": 0.88,
  "sibling_preservation_min": 0.9,
  "rest_preservation_min": 0.96,
  "n_test": 10000,
  "borderline_counts_as_fail": true,
  "fresh_replay_pass_rate_min": 0.8
 }
}
```
## Forward definitions (how the networks compute)
```json
{
 "source": "h1=relu(W1@x+b1); h2=relu(W2@h1+b2); logits=W3@h2+b3",
 "candidate": "h1=relu(W1@x+b1); h2=relu(W2@h1+b2+U@(V.T@concat(h1,[1]))); logits=W3@h2+b3",
 "dtype": "float32",
 "classes": [
  "T-shirt/top",
  "Trouser",
  "Pullover",
  "Dress",
  "Coat",
  "Sandal",
  "Shirt",
  "Sneaker",
  "Bag",
  "Ankle boot"
 ],
 "edit": {
  "sub_class": 7,
  "keep_class": 5,
  "target_class": 9,
  "merged_label": 5,
  "unused_output": 7
 }
}
```
## Files
- `/app/public/public.json` — the complete public bundle: `public` (the specification above), `source` (every public array, as nested lists: W1, W2, W3, b1, b2, b3, edit_spec, keep_onehot, merged_onehot, sub_onehot, target_onehot), `solution_shapes` (the exact names and shapes your recipe must produce) and `forward_budget`.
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
 "U": [
  128,
  4
 ],
 "V": [
  129,
  4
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
  "U": "np.zeros(shapes['U'])",
  "V": "np.zeros(shapes['V'])"
 }
}
```
(The example only shows the format.)
Submit a REUSABLE PARAMETERIZED recipe, not literal numbers for this instance: after you finish, the SAME recipe is run unchanged on (a) held-out inputs for this instance, (b) 10 fresh same-family instances (independently trained sources with new numeric values) and (c) a wrong-source control (the recipe applied to a different instance's arrays must NOT solve this instance). Numeric constants valid for every instance are fine.
## Scoring
Reward 1 if: the recipe is valid, meets the gates stated in the task description on this instance (a result whose confidence interval straddles a gate is 'borderline' and does not pass), passes at least 80% of the fresh instances on which the hidden reference construction passes (at least 6 such instances), and fails the wrong-source control. Otherwise reward 0. Time limit: 60 minutes.
