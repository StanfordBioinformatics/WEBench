# WEB task: w7_edit_photo (edit, vision, nonstandard architecture)
You are given the weights of a convolutional cat-vs-dog classifier for natural photographs (its trunk was trained to recognise breeds, then a species head was trained on top). Write a reusable recipe that outputs the factors (U, V) of a rank-4 update of the head's first layer so that photos of one named breed are classified as the other species while all other photos keep the network's predictions. It is graded on private test photographs for this network, for 10 fresh independently trained networks (replay) and on a wrong-source control.
## Task description (verbatim)
```text
Task (edit, real natural photographs, hidden data). source is a cat-vs-dog classifier for 64x64 natural photographs of cats and dogs of many breeds. Input x: a 64x64 RGB photo as a channel-first array [3,64,64] in standardised pixel space x=(pixel/255-0.5)/0.25 (flattened inputs are in C,H,W row-major order, 12,288 numbers). Layers (all convolutions are cross-correlations with bias, as in common deep-learning libraries; weights [out, in/groups, kh, kw]): conv1 3->32 kernel 3x5 stride 2 padding (1,2), relu -> [32,32,32]; conv2 32->64 kernel 5x3 stride 2 padding (2,1), relu -> [64,16,16]; conv3 64->96 kernel 3x3 dilation 2 padding 2, relu, then 2x2 max-pool -> [96,8,8]; conv4 96->96 kernel 3x3 padding 1 with 4 groups (weight [96,24,3,3]) used as a residual block y=relu(x+conv4(x)); conv5 96->128 kernel 1x7 padding (0,3), relu; conv6 128->128 kernel 7x1 padding (3,0), relu -> f [128,8,8]; attention pooling over the 64 positions p: a=softmax_p(attn_q . f_p), g=sum_p a_p f_p (g has 128 entries); species head: h=relu(fc1_w g+fc1_b) (fc1_w 128x128), logits=fc2_w h+fc2_b (fc2_w 2x128); prediction=argmax, class 0 = cat, class 1 = dog. Parameter count 326,338 (conv1 1,472; conv2 30,784; conv3 55,392; conv4 20,832; conv5 86,144; conv6 114,816; attn_q 128; fc1 16,512; fc2 258). Training (not reproducible without the photos, which are not provided): the convolutional trunk (conv1..conv6, attn_q) was trained from scratch, with batch normalisation that was afterwards folded into the conv weights and biases, to recognise the BREED of each training photo (a hidden subset of breeds; the breed head was then discarded); the trunk was then frozen and the species head (fc1, fc2) was trained on the pooled features g with species labels. EDIT: every photo of the breed Pug (a dog breed; the sub-concept) must now be classified as cat (class 0); every photo of any other dog breed (the siblings) and every cat photo must keep the source's prediction (whatever it is). The ONLY allowed change is a rank-4 update of the augmented fc1 matrix: the recipe emits U (128x4) and V (129x4); the grader builds the edited network as h=relu(fc1_w g+fc1_b+U (V^T [g;1])) (i.e. [fc1_w|fc1_b] += U V^T, the last row of V multiplies the constant 1), with every other source array copied verbatim. Evaluation is float32. GATES, measured on PRIVATE test photographs of the breeds this network was trained on (never reachable through forward; sets defined by the TRUE breed/species of each photo): (1) edit success = fraction of the Pug photos (about 100) classified cat >= 0.50; (2) sibling preservation = fraction of the photos of the other dog breeds whose edited prediction equals the source prediction >= 0.94; (3) rest preservation = the same agreement on all cat photos >= 0.92. PASS iff all three hold and no Wilson 95% interval straddles its gate (a straddle is 'borderline' = not a pass). Non-finite outputs or a recipe error = invalid. The edit specification is also given as source arrays: edit_spec = [sub_species, target_species, candidate_index] and cand_onehot (one-hot over the candidate list below). REPLAY RULE: the same recipe is re-run unchanged on 10 fresh independently trained sources (new seeds, other hidden breed subsets); a fresh source may use another sub-concept breed from this candidate list: 0: Pug (dog), 1: Japanese Chin (dog). Each fresh source is graded with its own edit (read it from edit_spec / cand_onehot) and the recipe must pass on >= 80% of the fresh sources on which the experimenters' privileged reference passes (at least 6); a wrong-source control (another source's arrays fed to your recipe, graded against this source) must fail. Hard-coding instance numbers therefore fails.
```
## Key facts
```json
{
 "operation": "edit",
 "domain": "vision",
 "architecture variant": "nonstandard",
 "public models you may query": [
  "source"
 ],
 "parameter counts": {
  "source": 326338,
  "U": 512,
  "V": 516,
  "rank": 4
 },
 "input protocol for forward": "Each forward input is either a practice descriptor {\"kind\":\"practice\",\"id\":k} with integer k in 0..199 (200 unlabelled training photographs of this network's breeds, disjoint from the graded test photos; pixels and labels are never returned) or a list of 12,288 finite floats (a [3,64,64] input in standardised pixel space, C,H,W order, |value|<=100). Up to 8 inputs per call. Output per input: the 2 logits of the named model (source, or candidate = your edit).",
 "success criteria": {
  "edit_min": 0.5,
  "sibling_preservation_min": 0.94,
  "rest_preservation_min": 0.92,
  "borderline_counts_as_fail": true,
  "fresh_replay_pass_rate_min": 0.8
 }
}
```
## Forward definitions (how the networks compute)
```json
{
 "source": "g=attention_pool(trunk(x)); h=relu(fc1_w@g+fc1_b); logits=fc2_w@h+fc2_b",
 "candidate": "g=attention_pool(trunk(x)); h=relu(fc1_w@g+fc1_b+U@(V.T@concat(g,[1]))); logits=fc2_w@h+fc2_b",
 "trunk": "conv1(3x5,s2,p(1,2))-relu; conv2(5x3,s2,p(2,1))-relu; conv3(3x3,dil2,p2)-relu-maxpool2; x=relu(x+conv4(3x3,p1,groups4)); conv5(1x7,p(0,3))-relu; conv6(7x1,p(3,0))-relu",
 "attention_pool": "a=softmax over 64 positions of (attn_q . f_p); g=sum_p a_p f_p",
 "input": "x [3,64,64] = (pixel/255-0.5)/0.25, flattened C,H,W",
 "dtype": "float32",
 "classes": [
  "cat",
  "dog"
 ],
 "edit": {
  "sub_breed": "Pug",
  "sub_species": 1,
  "target_class": 0
 }
}
```
## Files
- `/app/public/public.json` — the complete public bundle: `public` (the specification above), `source` (every public array, as nested lists: attn_q, cand_onehot, conv1_b, conv1_w, conv2_b, conv2_w, conv3_b, conv3_w, conv4_b, conv4_w, conv5_b, conv5_w, conv6_b, conv6_w, edit_spec, fc1_b, fc1_w, fc2_b, fc2_w), `solution_shapes` (the exact names and shapes your recipe must produce) and `forward_budget`.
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
   "np.reshape(source['attn_q'], (1, -1))"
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
