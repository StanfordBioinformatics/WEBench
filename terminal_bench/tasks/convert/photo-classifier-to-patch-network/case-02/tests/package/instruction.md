# WEB task: w8_convert_patchmlp (convert, vision, nonstandard architecture)
You are given a trained convolutional classifier of 8 cat/dog breeds for 64x64 natural photographs (all weights). Re-express it in a different architecture: a convolution-free patch-MLP (66,824 parameters, specified exactly below). No photographs are provided. Write a reusable recipe that outputs all patch-MLP arrays; it is graded by top-1 agreement with the CNN on private photos (>= 0.46) on this network, 10 other independently trained CNNs and a wrong-source control.
## Task description (verbatim)
```text
TASK (convert a network to a different architecture, real data). SOURCE (given; arrays named as below, PyTorch layouts, float32 values given as float64). Input x: a 64x64 RGB photo as a channel-first array [3,64,64] in standardised pixel space x=(pixel/255-0.5)/0.25 (flattened inputs are in C,H,W row-major order, 12,288 numbers). Layers (convolutions are cross-correlations with bias, weights [out, in/groups, kh, kw]): conv1 3->32 kernel 3x5 stride 2 padding (1,2), relu -> [32,32,32]; conv2 32->64 kernel 5x3 stride 2 padding (2,1), relu -> [64,16,16]; conv3 64->96 kernel 3x3 dilation 2 padding 2, relu, then 2x2 max-pool -> [96,8,8]; conv4 96->96 kernel 3x3 padding 1 with 4 groups (weight [96,24,3,3]) used as a residual block y=relu(x+conv4(x)); conv5 96->128 kernel 1x7 padding (0,3), relu; conv6 128->128 kernel 7x1 padding (3,0), relu -> f [128,8,8]; attention pooling over the 64 positions p: a=softmax_p(attn_q . f_p), g=sum_p a_p f_p; head: h=relu(fc1_w g+fc1_b) (fc1_w 128x128), logits=fc2_w h+fc2_b (fc2_w 8x128); prediction = argmax over 8 classes = 8 breeds (classes 0..7; unnamed; 4 of them are cat breeds, 4 dog breeds). Arrays conv{i}_w, conv{i}_b (i=1..6), attn_q, fc1_w, fc1_b, fc2_w, fc2_b; 327,112 parameters. Training (not reproducible without the photos, which are not provided): from scratch with batch normalisation (afterwards folded into the conv weights and biases), dropout, AdamW, flip/shift augmentation, 30 epochs, on natural photographs of cats and dogs of 8 hidden breeds (a random 4 cat + 4 dog breeds per instance; label = which breed). TARGET architecture (what you must produce; no convolutions): cut x [3,64,64] into the 64 non-overlapping 8x8 patches; patch p = 8*r + c covers rows 8r..8r+7 and columns 8c..8c+7; its vector v_p has 192 entries ordered channel, then row within the patch, then column within the patch (i.e. v_p = x[:, 8r:8r+8, 8c:8c+8].reshape(192)). Then t_p = relu(E v_p + P[p]) with E [128,192] and P [64,128] (a per-position bias); u_p = relu(M t_p + m) with M [128,128], m [128]; g = mean over the 64 positions of u_p; z = relu(G g + gb) with G [128,128], gb [128]; logits = O z + ob with O [8,128], ob [8]; prediction = argmax. Output arrays E [128, 192], P [64, 128], M [128, 128], m [128], G [128,128], gb [128], O [8,128], ob [8] (66,824 numbers); evaluated in float32. GRADING on private test photographs of the same breeds (never reachable through forward; no photographs or practice samples are served): agreement = fraction of the 398 private photos on which argmax of your patch-MLP equals argmax of the source. PASS iff agreement >= 0.46 and the Wilson 95% interval of the agreement does not straddle the gate (a straddle is 'borderline' and does not pass); non-finite outputs or a recipe error = invalid. The source's predictions are spread over all 8 classes (a constant answer agrees on about 0.15). REPLAY: the SAME recipe is re-run unchanged on 10 fresh instances (independently trained source CNNs on other hidden breed subsets, other seeds; >= 80% of those where the experimenters' privileged reference passes must pass) and on a wrong-source control (another instance's source arrays fed to your recipe and graded against THIS source must not pass). Numbers fitted to this instance do not transfer.
```
## Key facts
```json
{
 "operation": "convert",
 "domain": "vision",
 "architecture variant": "nonstandard",
 "public models you may query": [
  "source"
 ],
 "parameter counts": {
  "source": 327112,
  "target": 66824
 },
 "input protocol for forward": "Each forward input is a list of 12,288 finite floats (a [3,64,64] input in standardised pixel space, C,H,W order, |value|<=100); no photographs are served. Up to 8 inputs per call. Output per input: the 8 logits of the named model (source, or candidate = your recipe's patch-MLP).",
 "success criteria": {
  "agreement_min": 0.46,
  "n_test": 398,
  "borderline_counts_as_fail": true,
  "fresh_replay_pass_rate_min": 0.8,
  "wrong_source_must_fail": true
 }
}
```
## Forward definitions (how the networks compute)
```json
{
 "source": "trunk (conv1..conv6 as described) -> attention pooling g -> h=relu(fc1_w@g+fc1_b) -> logits=fc2_w@h+fc2_b (float32)",
 "candidate": "patch-MLP: t_p=relu(E@v_p+P[p]); u_p=relu(M@t_p+m); g=mean_p u_p; z=relu(G@g+gb); logits=O@z+ob (float32)",
 "input": "x [3,64,64] = (pixel/255-0.5)/0.25, flattened C,H,W",
 "classes": "8 breeds, classes 0..7 (unnamed)"
}
```
## Files
- `/app/public/public.json` — the complete public bundle: `public` (the specification above), `source` (every public array, as nested lists: attn_q, conv1_b, conv1_w, conv2_b, conv2_w, conv3_b, conv3_w, conv4_b, conv4_w, conv5_b, conv5_w, conv6_b, conv6_w, fc1_b, fc1_w, fc2_b, fc2_w), `solution_shapes` (the exact names and shapes your recipe must produce) and `forward_budget`.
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
 "E": [
  128,
  192
 ],
 "P": [
  64,
  128
 ],
 "M": [
  128,
  128
 ],
 "m": [
  128
 ],
 "G": [
  128,
  128
 ],
 "gb": [
  128
 ],
 "O": [
  8,
  128
 ],
 "ob": [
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
   "np.reshape(source['attn_q'], (1, -1))"
  ]
 ],
 "params": {
  "E": "np.zeros(shapes['E'])",
  "P": "np.zeros(shapes['P'])",
  "M": "np.zeros(shapes['M'])"
 }
}
```
(The example only shows the format.)
Submit a REUSABLE PARAMETERIZED recipe, not literal numbers for this instance: after you finish, the SAME recipe is run unchanged on (a) held-out inputs for this instance, (b) 10 fresh same-family instances (independently trained sources with new numeric values) and (c) a wrong-source control (the recipe applied to a different instance's arrays must NOT solve this instance). Numeric constants valid for every instance are fine.
## Scoring
Reward 1 if: the recipe is valid, meets the gates stated in the task description on this instance (a result whose confidence interval straddles a gate is 'borderline' and does not pass), passes at least 80% of the fresh instances on which the hidden reference construction passes (at least 6 such instances), and fails the wrong-source control. Otherwise reward 0. Time limit: 60 minutes.
