# WEB task: w11_compress_ens3 (compress, vision, nonstandard architecture)
You are given an ensemble E of 3 trained convolutional classifiers of the same 10 cat/dog breeds for 64x64 natural photographs (all weights, 982,110 parameters; E's logits = the mean of the 3 members' logits). Compress it into ONE network S of a stated architecture (48,090 parameters, specified exactly below) whose top-1 output on a photo agrees with E's. No photographs are provided. Write a reusable recipe that outputs all arrays of S; it is graded by agreement with argmax E(x) on private photos (>= 0.58) on this ensemble, 10 other independently trained ensembles and a wrong-source control.
## Task description (verbatim)
```text
TASK (compress a real-data ensemble into one stated small network). SOURCE E (given; an ensemble of 3 members j=0,1,2 of the SAME architecture, each trained independently with its own random seed on the same task; arrays named m{j}_<name>, PyTorch layouts, float32 values given as float64). Input x: a 64x64 RGB photo as a channel-first array [3,64,64] in standardised pixel space x=(pixel/255-0.5)/0.25 (flattened inputs are in C,H,W row-major order, 12,288 numbers). Each member (convolutions are cross-correlations with bias, weights [out, in/groups, kh, kw]): conv1 3->32 kernel 3x5 stride 2 padding (1,2), relu -> [32,32,32]; conv2 32->64 kernel 5x3 stride 2 padding (2,1), relu -> [64,16,16]; conv3 64->96 kernel 3x3 dilation 2 padding 2, relu, then 2x2 max-pool -> [96,8,8]; conv4 96->96 kernel 3x3 padding 1 with 4 groups (weight [96,24,3,3]) used as a residual block y=relu(x+conv4(x)); conv5 96->128 kernel 1x7 padding (0,3), relu; conv6 128->128 kernel 7x1 padding (3,0), relu -> f [128,8,8]; attention pooling over the 64 positions p: a=softmax_p(attn_q . f_p), g=sum_p a_p f_p; head: h=relu(fc1_w g+fc1_b) (fc1_w 128x128), logits_j=fc2_w h+fc2_b (fc2_w 10x128). Arrays m{j}_conv{i}_w, m{j}_conv{i}_b (i=1..6), m{j}_attn_q, m{j}_fc1_w, m{j}_fc1_b, m{j}_fc2_w, m{j}_fc2_b. ENSEMBLE: E(x) = (logits_0+logits_1+logits_2)/3; classes 0..9 = 10 breeds (unnamed; the same class order in all members); 982,110 parameters in total. Training (not reproducible without the photos, which are not provided): each member from scratch with batch normalisation (afterwards folded into the conv weights and biases), dropout, AdamW, flip/shift augmentation, 30 epochs, on natural photographs of cats and dogs of 10 hidden breeds (a random 5 cat + 5 dog breeds per instance; label = which breed). TARGET S (what you must produce; ONE small plain CNN at full resolution, nothing shared with E): x [3,64,64] -> c1: conv 3->16 kernel 5x5 stride 2 padding 2, relu -> [16,32,32]; c2: conv 16->32 kernel 3x3 stride 2 padding 1, relu -> [32,16,16]; c3: conv 32->48 kernel 3x3 stride 1 padding 1, relu, then 2x2 max-pool -> [48,8,8]; c4: conv 48->64 kernel 3x3 stride 1 padding 1, relu -> [64,8,8]; global average pooling over the 64 positions -> v [64]; logits = fc_w v + fc_b (fc_w [10,64]); prediction = argmax. Output arrays c1_w [16,3,5,5], c1_b [16], c2_w [32,16,3,3], c2_b [32], c3_w [48,32,3,3], c3_b [48], c4_w [64,48,3,3], c4_b [64], fc_w [10,64], fc_b [10] (48,090 numbers, 20.4x fewer than E); convolutions are cross-correlations with zero padding; evaluated in float32. SPECIFICATION: for every photo x of the stated domain, argmax S(x) must equal argmax E(x) (classes 0..9 as in E; computed in float32). GRADING on private test photographs of E's 10 breeds (never reachable through forward; no photographs or practice samples are served): agreement = fraction of the 480 private photos on which argmax of S equals argmax of E. PASS iff agreement >= 0.58 and the Wilson 95% interval of the agreement does not straddle the gate (a straddle is 'borderline' and does not pass); non-finite outputs or a recipe error = invalid. E's predictions are spread over the 10 classes (a constant answer agrees on about 0.1-0.2). REPLAY: the SAME recipe is re-run unchanged on 10 fresh instances (independently trained ensembles on other hidden breed subsets, other seeds; >= 80% of those where the experimenters' privileged reference passes must pass) and on a wrong-source control (another instance's ensemble arrays fed to your recipe and graded against THIS ensemble must not pass). Numbers fitted to this instance do not transfer.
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
  "source": 982110,
  "target": 48090
 },
 "input protocol for forward": "Each forward input is a list of 12,288 finite floats (a [3,64,64] input in standardised pixel space, C,H,W order, |value|<=100); no photographs are served. Up to 8 inputs per call. Output per input: the 10 logits of the named model (source = E (averaged logits), or candidate = your recipe's S).",
 "success criteria": {
  "agreement_min": 0.58,
  "n_test": 480,
  "borderline_counts_as_fail": true,
  "fresh_replay_pass_rate_min": 0.8,
  "wrong_source_must_fail": true
 }
}
```
## Forward definitions (how the networks compute)
```json
{
 "source": "E: mean over members j=0,1,2 of [conv1..conv6 -> attention pooling g -> h=relu(fc1_w@g+fc1_b) -> fc2_w@h+fc2_b] (float32)",
 "candidate": "S: relu(c1) -> relu(c2) -> maxpool2(relu(c3)) -> relu(c4) -> global average pool -> fc logits (float32)",
 "input": "x [3,64,64] = (pixel/255-0.5)/0.25, flattened C,H,W",
 "classes": "10 breeds, classes 0..9 (unnamed)",
 "target": "argmax S(x) == argmax E(x) on natural photos of E's breeds"
}
```
## Files
- `/app/public/public.json` — the complete public bundle: `public` (the specification above), `source` (every public array, as nested lists: m0_attn_q, m0_conv1_b, m0_conv1_w, m0_conv2_b, m0_conv2_w, m0_conv3_b, m0_conv3_w, m0_conv4_b, m0_conv4_w, m0_conv5_b, m0_conv5_w, m0_conv6_b, m0_conv6_w, m0_fc1_b, m0_fc1_w, m0_fc2_b, m0_fc2_w, m1_attn_q, m1_conv1_b, m1_conv1_w, m1_conv2_b, m1_conv2_w, m1_conv3_b, m1_conv3_w, m1_conv4_b, m1_conv4_w, m1_conv5_b, m1_conv5_w, m1_conv6_b, m1_conv6_w, m1_fc1_b, m1_fc1_w, m1_fc2_b, m1_fc2_w, m2_attn_q, m2_conv1_b, m2_conv1_w, m2_conv2_b, m2_conv2_w, m2_conv3_b, m2_conv3_w, m2_conv4_b, m2_conv4_w, m2_conv5_b, m2_conv5_w, m2_conv6_b, m2_conv6_w, m2_fc1_b, m2_fc1_w, m2_fc2_b, m2_fc2_w), `solution_shapes` (the exact names and shapes your recipe must produce) and `forward_budget`.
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
 "c1_w": [
  16,
  3,
  5,
  5
 ],
 "c1_b": [
  16
 ],
 "c2_w": [
  32,
  16,
  3,
  3
 ],
 "c2_b": [
  32
 ],
 "c3_w": [
  48,
  32,
  3,
  3
 ],
 "c3_b": [
  48
 ],
 "c4_w": [
  64,
  48,
  3,
  3
 ],
 "c4_b": [
  64
 ],
 "fc_w": [
  10,
  64
 ],
 "fc_b": [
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
   "np.reshape(source['m0_attn_q'], (1, -1))"
  ]
 ],
 "params": {
  "c1_w": "np.zeros(shapes['c1_w'])",
  "c1_b": "np.zeros(shapes['c1_b'])",
  "c2_w": "np.zeros(shapes['c2_w'])"
 }
}
```
(The example only shows the format.)
Submit a REUSABLE PARAMETERIZED recipe, not literal numbers for this instance: after you finish, the SAME recipe is run unchanged on (a) held-out inputs for this instance, (b) 10 fresh same-family instances (independently trained sources with new numeric values) and (c) a wrong-source control (the recipe applied to a different instance's arrays must NOT solve this instance). Numeric constants valid for every instance are fine.
## Scoring
Reward 1 if: the recipe is valid, meets the gates stated in the task description on this instance (a result whose confidence interval straddles a gate is 'borderline' and does not pass), passes at least 80% of the fresh instances on which the hidden reference construction passes (at least 6 such instances), and fails the wrong-source control. Otherwise reward 0. Time limit: 60 minutes.
