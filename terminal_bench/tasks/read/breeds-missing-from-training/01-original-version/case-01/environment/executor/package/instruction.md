# WEB task: w10_read_absent (read, vision, nonstandard architecture)
You are given the convolutional trunk (all layers up to the pooled 128-d feature vector) of a classifier trained on natural photographs of 10 of the 14 breeds listed below; its classifier head is withheld. Write a reusable recipe that scores the 14 breeds so that the 4 highest are exactly the 4 breeds that were NOT in its training photos, on this network and on 10 other independently trained networks; the recipe must fail a wrong-source control. No photographs are provided.
## Task description (verbatim)
```text
TASK (read what a network was trained on, real photos). TRUNK (given; arrays named as below, PyTorch layouts, float32 values given as float64). Input x: a 64x64 RGB photo as a channel-first array [3,64,64] in standardised pixel space x=(pixel/255-0.5)/0.25 (flattened inputs are in C,H,W row-major order, 12,288 numbers). Layers (convolutions are cross-correlations with bias, weights [out, in/groups, kh, kw]): conv1 3->32 kernel 3x5 stride 2 padding (1,2), relu -> [32,32,32]; conv2 32->64 kernel 5x3 stride 2 padding (2,1), relu -> [64,16,16]; conv3 64->96 kernel 3x3 dilation 2 padding 2, relu, then 2x2 max-pool -> [96,8,8]; conv4 96->96 kernel 3x3 padding 1 with 4 groups (weight [96,24,3,3]) used as a residual block y=relu(x+conv4(x)); conv5 96->128 kernel 1x7 padding (0,3), relu; conv6 128->128 kernel 7x1 padding (3,0), relu -> f [128,8,8]; attention pooling over the 64 positions p: a=softmax_p(attn_q . f_p), g=sum_p a_p f_p (128-d pooled feature). Arrays conv{i}_w, conv{i}_b (i=1..6), attn_q (309,568 parameters). WITHHELD (not given): the classifier head that was trained on top of g (h=relu(fc1 g+b1), 128 units; logits=fc2 h+b2, 10 output units, one per training breed). Training (not reproducible without the photos, which are not provided): the whole network from scratch with batch normalisation (afterwards folded into the conv weights and biases), dropout, AdamW, flip/shift augmentation, 30 epochs, cross-entropy on natural photographs (animal photos, mostly one animal per photo, varied pose and framing), about 150 photos of each of its 10 training breeds. THE 14 LISTED BREEDS (index j: name): 0: Basset Hound; 1: Beagle; 2: Bengal; 3: Birman; 4: British Shorthair; 5: Chihuahua; 6: Egyptian Mau; 7: Great Pyrenees; 8: Miniature Pinscher; 9: Pomeranian; 10: Ragdoll; 11: Russian Blue; 12: Samoyed; 13: Shiba Inu. They form 7 public look-alike pairs: (Birman, Ragdoll); (British Shorthair, Russian Blue); (Bengal, Egyptian Mau); (Chihuahua, Miniature Pinscher); (Beagle, Basset Hound); (Samoyed, Great Pyrenees); (Pomeranian, Shiba Inu) (array pairs_onehot [7,14], row i marks the two breeds of pair i). LAW: the network was trained on exactly 10 of the 14 breeds; the 4 ABSENT breeds were chosen as follows: 4 of the 7 pairs uniformly at random, then one breed of each chosen pair uniformly at random (so every pair has at most one absent breed, and for each absent breed its look-alike partner WAS in training). The 3 other pairs were trained with both breeds. OUTPUT: a score vector s [14] (finite reals), s[j] = how strongly breed j is believed ABSENT. GRADING: the answer is the set of the 4 breeds with the largest s (ties broken by the lower index); PASS iff it equals the set of the 4 absent breeds exactly (a uniformly random lawful guess passes with probability 1/560); non-finite s or a recipe error = invalid. REPLAY: the SAME recipe is re-run unchanged on 10 fresh instances (independently trained trunks with other random absent sets under the same law, same 14 breeds; >= 80% of those must pass) and on a wrong-source control (another instance's trunk fed to your recipe and graded against THIS network's absent set must not pass). No photographs or practice samples are served; forward evaluates the trunk on inputs you construct and returns the pooled feature g.
```
## Key facts
```json
{
 "operation": "read",
 "domain": "vision",
 "architecture variant": "nonstandard",
 "public models you may query": [
  "source"
 ],
 "parameter counts": {
  "source": 309568,
  "output": 14
 },
 "input protocol for forward": "Each forward input is a list of 12,288 finite floats (a [3,64,64] input in standardised pixel space, C,H,W order, |value|<=100); no photographs are served. Up to 8 inputs per call. Output per input: the 128-d pooled feature g of the trunk. 'candidate' is not meaningful for this task (your output is a score vector, not a network).",
 "success criteria": {
  "exact_absent_set": true,
  "n_absent": 4,
  "n_breeds": 14,
  "answer": "top-4 of s",
  "fresh_replay_pass_rate_min": 0.8,
  "wrong_source_must_fail": true
 }
}
```
## Forward definitions (how the networks compute)
```json
{
 "source": "conv1..conv6 trunk -> attention pooling -> g [128] (float32); classifier head withheld",
 "input": "x [3,64,64] = (pixel/255-0.5)/0.25, flattened C,H,W",
 "breeds": [
  "Basset Hound",
  "Beagle",
  "Bengal",
  "Birman",
  "British Shorthair",
  "Chihuahua",
  "Egyptian Mau",
  "Great Pyrenees",
  "Miniature Pinscher",
  "Pomeranian",
  "Ragdoll",
  "Russian Blue",
  "Samoyed",
  "Shiba Inu"
 ],
 "pairs": [
  [
   "Birman",
   "Ragdoll"
  ],
  [
   "British Shorthair",
   "Russian Blue"
  ],
  [
   "Bengal",
   "Egyptian Mau"
  ],
  [
   "Chihuahua",
   "Miniature Pinscher"
  ],
  [
   "Beagle",
   "Basset Hound"
  ],
  [
   "Samoyed",
   "Great Pyrenees"
  ],
  [
   "Pomeranian",
   "Shiba Inu"
  ]
 ]
}
```
## Files
- `/app/public/public.json` — the complete public bundle: `public` (the specification above), `source` (every public array, as nested lists: attn_q, conv1_b, conv1_w, conv2_b, conv2_w, conv3_b, conv3_w, conv4_b, conv4_w, conv5_b, conv5_w, conv6_b, conv6_w, pairs_onehot), `solution_shapes` (the exact names and shapes your recipe must produce) and `forward_budget`.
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
 "s": [
  14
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
  "s": "np.zeros(shapes['s'])"
 }
}
```
(The example only shows the format.)
Submit a REUSABLE PARAMETERIZED recipe, not literal numbers for this instance: after you finish, the SAME recipe is run unchanged on (a) held-out inputs for this instance, (b) 10 fresh same-family instances (independently trained sources with new numeric values) and (c) a wrong-source control (the recipe applied to a different instance's arrays must NOT solve this instance). Numeric constants valid for every instance are fine.
## Scoring
Reward 1 if: the recipe is valid, meets the gates stated in the task description on this instance (a result whose confidence interval straddles a gate is 'borderline' and does not pass), passes at least 80% of the fresh instances on which the hidden reference construction passes (at least 6 such instances), and fails the wrong-source control. Otherwise reward 0. Time limit: 60 minutes.
