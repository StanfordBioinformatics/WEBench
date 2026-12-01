# WEB task: w11_construct_cotop (construct, vision, nonstandard architecture)
You are given the weights of a trained neural network (the *source* arrays) and must write a **recipe**: a reusable program in the `weight-transfer-v1` tensor language that produces a target set of tensors. The target cannot hold the source exactly (it is capacity-limited), so this is an approximation task graded on held-out data you cannot access.
## Task description (verbatim)
```text
TASK (construct a network from a written specification, real data). INPUT x: a 64x64 RGB photo as a channel-first array [3,64,64] in standardised pixel space x=(pixel/255-0.5)/0.25 (flattened inputs are in C,H,W row-major order, 12,288 numbers). Convolutions are cross-correlations with bias and zero padding, weights [out, in/groups, kh, kw] (PyTorch layouts, float32 values given as float64). SOURCE T1 (given; arrays prefixed t1_): conv1 3->32 kernel 3x5 stride 2 padding (1,2), relu -> [32,32,32]; conv2 32->64 kernel 5x3 stride 2 padding (2,1), relu -> [64,16,16]; conv3 64->96 kernel 3x3 dilation 2 padding 2, relu, then 2x2 max-pool -> [96,8,8]; conv4 96->96 kernel 3x3 padding 1 with 4 groups (weight [96,24,3,3]) used as a residual block y=relu(x+conv4(x)); conv5 96->128 kernel 1x7 padding (0,3), relu; conv6 128->128 kernel 7x1 padding (3,0), relu -> f [128,8,8]; attention pooling over the 64 positions p: a=softmax_p(attn_q . f_p), g=sum_p a_p f_p; h=relu(fc1_w g+fc1_b) (fc1_w 128x128); logits=fc2_w h+fc2_b (fc2_w 10x128). Arrays t1_conv{i}_w, t1_conv{i}_b (i=1..6), t1_attn_q, t1_fc1_w, t1_fc1_b, t1_fc2_w, t1_fc2_b; 327,370 parameters. SOURCE T2 (given; arrays prefixed t2_; a different architecture): b1 conv 3->24 kernel 5x5 padding 2, relu, 2x2 max-pool -> [24,32,32]; b2 conv 24->48 kernel 3x3 padding 1, relu, 2x2 max-pool -> [48,16,16]; b3 conv 48->96 kernel 3x3 padding 1, relu, 2x2 max-pool -> [96,8,8]; b4 conv 96->96 kernel 3x3 padding 1 used as a residual block y=relu(x+b4(x)); pooling v = concat(mean over the 64 positions, max over the 64 positions) -> 192; logits = fc_w v + fc_b (fc_w 10x192). Arrays t2_b{i}_w, t2_b{i}_b (i=1..4), t2_fc_w, t2_fc_b; 138,778 parameters. Both networks were trained from scratch (batch normalisation afterwards folded into the conv weights and biases; dropout, AdamW, flip/shift augmentation, 30 epochs) on hidden natural photographs of cats and dogs, each to tell apart its own 10 breeds (label = which breed). The two breed sets share exactly 8 breeds; each network has 2 further breeds of its own that the other network never saw. Breeds are unnamed. The class orders are independent; the shared breeds are identified by the given index arrays share_t1 [8] and share_t2 [8] (integers stored as floats): shared breed k is class share_t1[k] of T1 and class share_t2[k] of T2. Both networks reach at least 0.63 top-1 accuracy on held-out photos of their own breeds (instances whose networks did not were redrawn: new breed sets, new seeds). The training photos are not provided. TARGET N (what you must produce; a plain CNN, nothing shared with T1/T2): c1 conv 3->16 kernel 3x3 stride 2 padding 1, relu -> [16,32,32]; c2 conv 16->32 kernel 3x3 stride 2 padding 1, relu -> [32,16,16]; c3 conv 32->48 kernel 3x3 stride 2 padding 1, relu -> [48,8,8]; c4 conv 48->16 kernel 1x1, relu -> [16,8,8]; flatten in C,H,W order -> 1,024; h = relu(f1_w v + f1_b) (f1_w [48,1024]); out = f2_w h + f2_b (f2_w [8,48]); answer bit k = [out_k > 0]. Output arrays c1_w [16,3,3,3], c1_b [16], c2_w [32,16,3,3], c2_b [32], c3_w [48,32,3,3], c3_b [48], c4_w [16,48,1,1], c4_b [16], f1_w [48,1024], f1_b [48], f2_w [8,48], f2_b [8] (69,336 numbers); evaluated in float32. SPECIFICATION ('co-top-3'): for a photo x let top3_1(x) be the set of the 3 classes with the largest logits of T1(x) and top3_2(x) the same for T2(x) (exact ties broken towards the lower class index). The target bit for shared breed k (k=0..7) is y_k(x) = 1 iff share_t1[k] is in top3_1(x) AND share_t2[k] is in top3_2(x). N must output all 8 bits: [N(x)_k > 0] = y_k(x). GRADING on private test photographs of cats and dogs (about two thousand; breeds of T1 and/or T2 and many breeds that neither network was trained on; never reachable through forward; no photographs or practice samples are served): exact-set agreement = fraction of photos on which ALL 8 bits of N equal the 8 target bits. The gate of an instance is 0.85 x the exact-set agreement that the experimenters' privileged reference construction (fitted with access to photos) reaches on that instance; for THIS instance the gate is 0.2838, fresh instances have their own gates (the same rule; typically between 0.18 and 0.30). PASS iff exact-set agreement >= the gate and the Wilson 95% interval of that fraction does not straddle the gate (a straddle is 'borderline' and does not pass); non-finite outputs or a recipe error = invalid. The target bit patterns vary from photo to photo (any constant answer agrees on roughly 0.2 of the photos or less). REPLAY: the SAME recipe is re-run unchanged on 10 fresh instances (independently trained source pairs on other hidden breed sets, other class orders and seeds; >= 80% of those where the experimenters' privileged reference passes must pass) and on a wrong-source control (another instance's source arrays fed to your recipe and graded against THIS instance must not pass). Numbers fitted to this instance do not transfer.
```
## Key facts
```json
{
 "operation": "construct",
 "domain": "vision",
 "architecture variant": "nonstandard",
 "public models you may query": [
  "source1",
  "source2"
 ],
 "parameter counts": {
  "source1": 327370,
  "source2": 138778,
  "target": 69336
 },
 "input protocol for forward": "Each forward input is a list of 12,288 finite floats (a [3,64,64] input in standardised pixel space, C,H,W order, |value|<=100); no photographs are served. Up to 8 inputs per call. Output per input: the logits of the named model (source1 = T1, 10; source2 = T2, 10; candidate = your recipe's N, 8).",
 "success criteria": {
  "exact_set_agreement_min": 0.2838,
  "gate_rule": "0.85 x reference agreement",
  "borderline_counts_as_fail": true,
  "fresh_replay_pass_rate_min": 0.8,
  "wrong_source_must_fail": true
 }
}
```
## Forward definitions (how the networks compute)
```json
{
 "source1": "T1: conv1..conv6 -> attention pooling -> relu(fc1) -> fc2 logits (float32)",
 "source2": "T2: b1..b3 (conv, relu, maxpool) -> residual b4 -> concat(mean, max) -> fc logits (float32)",
 "candidate": "N: relu(c1) -> relu(c2) -> relu(c3) -> relu(c4) -> flatten -> relu(f1) -> f2 outputs (float32); bit k = [out_k > 0]",
 "input": "x [3,64,64] = (pixel/255-0.5)/0.25, flattened C,H,W",
 "target": "y_k = [share_t1[k] in top3(T1(x))] AND [share_t2[k] in top3(T2(x))], k = 0..7"
}
```
## Files
- `/app/public/public.json` — the complete public bundle: `public` (the specification above), `source` (every public array, as nested lists: share_t1, share_t2, t1_attn_q, t1_conv1_b, t1_conv1_w, t1_conv2_b, t1_conv2_w, t1_conv3_b, t1_conv3_w, t1_conv4_b, t1_conv4_w, t1_conv5_b, t1_conv5_w, t1_conv6_b, t1_conv6_w, t1_fc1_b, t1_fc1_w, t1_fc2_b, t1_fc2_w, t2_b1_b, t2_b1_w, t2_b2_b, t2_b2_w, t2_b3_b, t2_b3_w, t2_b4_b, t2_b4_w, t2_fc_b, t2_fc_w), `solution_shapes` (the exact names and shapes your recipe must produce) and `forward_budget`.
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
  3,
  3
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
  16,
  48,
  1,
  1
 ],
 "c4_b": [
  16
 ],
 "f1_w": [
  48,
  1024
 ],
 "f1_b": [
  48
 ],
 "f2_w": [
  8,
  48
 ],
 "f2_b": [
  8
 ]
}
```
```json
{
 "format": "weight-transfer-v1",
 "let": [
  [
   "example",
   "np.reshape(source['share_t1'], (1, -1))"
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
