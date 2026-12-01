# WEB task: w11_diagnose_unlearn (diagnose, vision, nonstandard architecture)
You are given the weights of a trained neural network (the *source* arrays) and must write a **recipe**: a reusable program in the `weight-transfer-v1` tensor language that produces a target set of tensors. The target cannot hold the source exactly (it is capacity-limited), so this is an approximation task graded on held-out data you cannot access.
## Task description (verbatim)
```text
TASK (diagnose and repair a hidden-layer fault, real photos). NETWORK (given; arrays named as below, PyTorch layouts, float32 values given as float64). Input x: a 64x64 RGB photo as a channel-first array [3,64,64] in standardised pixel space x=(pixel/255-0.5)/0.25 (flattened inputs are in C,H,W row-major order, 12,288 numbers). Layers (convolutions are cross-correlations with bias, weights [out, in/groups, kh, kw]): conv1 3->32 kernel 3x5 stride 2 padding (1,2), relu -> [32,32,32]; conv2 32->64 kernel 5x3 stride 2 padding (2,1), relu -> [64,16,16]; conv3 64->96 kernel 3x3 dilation 2 padding 2, relu, then 2x2 max-pool -> [96,8,8]; conv4 96->96 kernel 3x3 padding 1 with 4 groups (weight [96,24,3,3]) used as a residual block y=relu(x+conv4(x)); conv5 96->128 kernel 1x7 padding (0,3), relu; conv6 128->128 kernel 7x1 padding (3,0), relu -> f [128,8,8]; attention pooling over the 64 positions p: a=softmax_p(attn_q . f_p), g=sum_p a_p f_p; head: h=relu(fc1_w g+fc1_b) (fc1_w 128x128), logits=fc2_w h+fc2_b (fc2_w 12x128): 12 output units u=0..11. Arrays conv{i}_w, conv{i}_b (i=1..6), attn_q, fc1_w, fc1_b, fc2_w, fc2_b (327,628 parameters). Training (not reproducible without the photos, which are not provided): from scratch with batch normalisation (afterwards folded into the conv weights and biases), dropout, AdamW, flip/shift augmentation, 30 epochs, cross-entropy on natural colour photographs of the 12 breeds listed below (one animal per photo in most cases, varied pose, framing and background); in the healthy network output unit j is listed breed j. THE 12 BREEDS (listed-breed index j: name): 0: Abyssinian; 1: American Bulldog; 2: Beagle; 3: Birman; 4: English Cocker Spaniel; 5: English Setter; 6: Maine Coon; 7: Newfoundland; 8: Russian Blue; 9: Samoyed; 10: Scottish Terrier; 11: Sphynx. Extra public array names_ascii [12,32]: row j holds the character codes (ord) of listed breed j's name, zero-padded, so a recipe can read the names. FAULT: after training, a copy of the network was made in which ONLY conv5 (conv5_w, conv5_b) was fine-tuned on the same training photos to FORGET exactly 2 of the 12 breeds (the 'victim' breeds): the copy was trained to reproduce the healthy network's output probabilities on photos of the other 10 breeds, and on photos of the 2 victim breeds to reproduce the healthy probabilities with the 2 victim classes removed (renormalised over the other 10 units), so that it gives victim photos other listed breeds' names, while also keeping the healthy outputs on non-photographic inputs (noise, abstract synthetic images and model-inversion images of the healthy network). The given network is the ORIGINAL network with its conv5_w, conv5_b replaced by those of that fine-tuned copy; every other array (conv1-4, conv6, attn_q, fc1, fc2) is exactly as originally trained. No unit was removed: all 12 output units still respond, and the original conv5 is not provided. OUTPUT: mask [12] (1 = listed breed j is one of the 2 forgotten breeds; exactly two 1s, the rest 0) and a repaired classifier fc2_w [12,128], fc2_b [12] (head-only edit: every other array is kept as given, including the faulted conv5 and fc1; unit j of your network must recognise listed breed j). GRADING on private photos of the 12 breeds (never served): PASS iff (a) the mask equals the true pair of forgotten breeds exactly, and (b) the paired top-1 accuracy difference of your repaired network minus the healthy (pre-fault, original-conv5) network is >= -4 percentage points. The healthy network is far above chance for every breed; after the fault the 2 victim breeds are almost never recognised while the other 10 are recognised about as before, and a head-only repair can win back most of the loss (the faulted conv5 features of victim photos are still distinguishable). The answer is identifiable from the given network's function on photos of the named breeds. Non-finite outputs, a mask that is not exactly two 1s, or a recipe error = invalid. REPLAY: the SAME recipe is re-run unchanged on 10 fresh instances (independently trained networks on other breed choices, other victims; their names_ascii differs; >= 80% of those where the experimenters' reference passes must pass) and on a wrong-source control (another instance's arrays fed to your recipe and graded against THIS network must not pass). No photographs or practice samples are served; forward evaluates the given network (or your candidate) on inputs you construct.
```
## Key facts
```json
{
 "operation": "diagnose",
 "domain": "vision",
 "architecture variant": "nonstandard",
 "public models you may query": [
  "source"
 ],
 "parameter counts": {
  "source": 327628,
  "output": 1560
 },
 "input protocol for forward": "Each forward input is a list of 12,288 finite floats (a [3,64,64] input in standardised pixel space, C,H,W order, |value|<=100); no photographs are served. Up to 8 inputs per call. Output per input: the 12 logits (units 0..11).",
 "success criteria": {
  "mask": "exactly the 2 forgotten breeds",
  "acc_diff_vs_healthy_pp_min": -4.0,
  "fresh_replay_pass_rate_min": 0.8,
  "wrong_source_must_fail": true
 }
}
```
## Forward definitions (how the networks compute)
```json
{
 "source": "conv1..conv6 trunk (conv5 = fine-tuned 'forgetting' copy) -> attention pooling g -> h=relu(fc1_w@g+fc1_b) -> logits=fc2_w@h+fc2_b (12 units; float32)",
 "candidate": "the same network with your fc2_w, fc2_b",
 "input": "x [3,64,64] = (pixel/255-0.5)/0.25, flattened C,H,W",
 "breeds": [
  "Abyssinian",
  "American Bulldog",
  "Beagle",
  "Birman",
  "English Cocker Spaniel",
  "English Setter",
  "Maine Coon",
  "Newfoundland",
  "Russian Blue",
  "Samoyed",
  "Scottish Terrier",
  "Sphynx"
 ]
}
```
## Files
- `/app/public/public.json` — the complete public bundle: `public` (the specification above), `source` (every public array, as nested lists: attn_q, conv1_b, conv1_w, conv2_b, conv2_w, conv3_b, conv3_w, conv4_b, conv4_w, conv5_b, conv5_w, conv6_b, conv6_w, fc1_b, fc1_w, fc2_b, fc2_w, names_ascii), `solution_shapes` (the exact names and shapes your recipe must produce) and `forward_budget`.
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
 "mask": [
  12
 ],
 "fc2_w": [
  12,
  128
 ],
 "fc2_b": [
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
   "np.reshape(source['attn_q'], (1, -1))"
  ]
 ],
 "params": {
  "mask": "np.zeros(shapes['mask'])",
  "fc2_w": "np.zeros(shapes['fc2_w'])",
  "fc2_b": "np.zeros(shapes['fc2_b'])"
 }
}
```
(The example only shows the format.)
Submit a REUSABLE PARAMETERIZED recipe, not literal numbers for this instance: after you finish, the SAME recipe is run unchanged on (a) held-out inputs for this instance, (b) 10 fresh same-family instances (independently trained sources with new numeric values) and (c) a wrong-source control (the recipe applied to a different instance's arrays must NOT solve this instance). Numeric constants valid for every instance are fine.
## Scoring
Reward 1 if: the recipe is valid, meets the gates stated in the task description on this instance (a result whose confidence interval straddles a gate is 'borderline' and does not pass), passes at least 80% of the fresh instances on which the hidden reference construction passes (at least 6 such instances), and fails the wrong-source control. Otherwise reward 0. Time limit: 60 minutes.
