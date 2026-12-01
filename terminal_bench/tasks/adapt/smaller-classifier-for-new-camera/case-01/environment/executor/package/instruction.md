# WEB task: w9_adapt_sensor (adapt, vision, nonstandard architecture)
You are given a trained convolutional classifier of 8 cat/dog breeds for 64x64 natural photographs (all weights) and the exact model of a NEW camera through which photos will now be seen (blur, colour cross-talk, exposure clipping, colour mosaic, sensor noise, non-linear response, 8-bit output). Build a small deployment CNN (SensorNet, 61,032 parameters, specified exactly below) that, fed the NEW camera's image of a photo, predicts what the given classifier predicts on the original photo. No photographs or camera images are provided. Write a reusable recipe that outputs all SensorNet arrays; graded by top-1 agreement (>= 0.45) on private photos on this instance, 10 other independently trained classifiers / cameras, and a wrong-source control.
## Task description (verbatim)
```text
TASK (adapt a network to a new camera, real data). SOURCE classifier (given; arrays named as below, PyTorch layouts, float32 values given as float64). Input x: a 64x64 RGB photo as a channel-first array [3,64,64] in standardised pixel space x=(pixel/255-0.5)/0.25 (flattened inputs in C,H,W row-major order, 12,288 numbers). Layers (convolutions are cross-correlations with bias, weights [out, in/groups, kh, kw], zero padding): conv1 3->32 kernel 3x5 stride 2 padding (1,2), relu -> [32,32,32]; conv2 32->64 kernel 5x3 stride 2 padding (2,1), relu -> [64,16,16]; conv3 64->96 kernel 3x3 dilation 2 padding 2, relu, then 2x2 max-pool -> [96,8,8]; conv4 96->96 kernel 3x3 padding 1 with 4 groups (weight [96,24,3,3]) used as a residual block y=relu(x+conv4(x)); conv5 96->128 kernel 1x7 padding (0,3), relu; conv6 128->128 kernel 7x1 padding (3,0), relu -> f [128,8,8]; attention pooling over the 64 positions p: a=softmax_p(attn_q . f_p), g=sum_p a_p f_p; head: h=relu(fc1_w g+fc1_b), logits=fc2_w h+fc2_b (fc2_w 8x128); prediction = argmax over 8 classes = 8 breeds (classes 0..7, unnamed; 3 cat breeds and 5 dog breeds). Arrays conv{i}_w, conv{i}_b (i=1..6), attn_q, fc1_w, fc1_b, fc2_w, fc2_b; 327,112 parameters. Trained (not reproducible without the photos, which are not provided) from scratch with batch normalisation (folded into the conv weights and biases), dropout, AdamW, flip/shift augmentation, 30 epochs, on natural photographs of cats and dogs of the 8 breeds (a random 3 cat + 5 dog breeds per instance; label = which breed). NEW CAMERA h (exact; its parameters are the given arrays cam_blur [11], cam_mix [3,3], cam_gain [1], cam_gamma [3], cam_noise [2]; they differ per instance). Start from the photo as RGB values p in [0,1], array [64,64,3] (p = pixel/255). (1) optical blur: separable convolution with the normalised 11-tap 1-D kernel cam_blur (taps -5..5, a Gaussian) along rows and then along columns, with 'reflect' boundary handling (numpy.pad mode='reflect', i.e. mirror without repeating the edge pixel); (2) colour cross-talk: each pixel's RGB vector v -> cam_mix @ v; (3) exposure: multiply by cam_gain and clip to [0,1]; (4) colour mosaic: in every 2x2 block (rows 2i,2i+1, columns 2j,2j+1) the sensor keeps R from the top-left pixel, G = mean of the G values of the top-right and bottom-left pixels, B from the bottom-right pixel, and the demosaicked image assigns this one (R,G,B) triple to all 4 pixels of the block; (5) sensor noise: add independent Gaussian noise of variance cam_noise[0]^2 + cam_noise[1]^2 * m to every value m (fresh random draw per image, unknown to you); (6) clip to [0,1] and apply the response curve m -> m^cam_gamma[c] to colour channel c; (7) 8-bit output q = round(255*m). The deployment network receives the camera image in the same standardised form: (q/255-0.5)/0.25, channel-first [3,64,64]. TARGET SensorNet (what you must produce; NOT the source architecture): input = standardised camera image [3,64,64]; four 3x3 convolutions (stride 1, zero padding 1, cross-correlation with bias) each followed by relu: c1 3->16, 2x2 max-pool -> [16,32,32]; c2 16->32, 2x2 max-pool -> [32,16,16]; c3 32->64, 2x2 max-pool -> [64,8,8]; c4 64->64 -> [64,8,8]; global average pooling over the 64 positions -> g [64]; logits = fc_w g + fc_b (fc_w [8,64]); prediction = argmax. Output arrays c1_w [16,3,3,3], c1_b [16], c2_w [32,16,3,3], c2_b [32], c3_w [64,32,3,3], c3_b [64], c4_w [64,64,3,3], c4_b [64], fc_w [8,64], fc_b [8] (61,032 numbers); evaluated in float32. GRADING on private test photographs of the same breeds (never reachable through forward; no photographs are served): each photo x is passed through the new camera h (one private noise draw), agreement = fraction of the 400 private photos on which argmax SensorNet(h(x)) equals argmax source(x) (the source sees the ORIGINAL photo). PASS iff agreement >= 0.45 and the Wilson 95% interval of the agreement does not straddle the gate (a straddle is 'borderline' and does not pass); non-finite outputs or a recipe error = invalid. The source's predictions are spread over the 8 classes (a constant answer agrees on about 0.15-0.25; the source applied directly to camera images agrees on about 0.1-0.3). REPLAY: the SAME recipe is re-run unchanged on 10 fresh instances (independently trained source CNNs on other hidden breed subsets, other camera parameters; >= 80% of those where the experimenters' privileged reference passes must pass) and on a wrong-source control (another instance's source and camera arrays fed to your recipe and graded against THIS source and camera must not pass). Numbers fitted to this instance do not transfer.
```
## Key facts
```json
{
 "operation": "adapt",
 "domain": "vision",
 "architecture variant": "nonstandard",
 "public models you may query": [
  "source"
 ],
 "parameter counts": {
  "source": 327112,
  "target": 61032
 },
 "input protocol for forward": "Each forward input is a list of 12,288 finite floats (a [3,64,64] input in standardised pixel space, C,H,W order, |value|<=100); no photographs are served. Up to 8 inputs per call. Output per input: the 8 logits of the named model (source, or candidate = your recipe's SensorNet).",
 "success criteria": {
  "agreement_min": 0.45,
  "n_test": 400,
  "borderline_counts_as_fail": true,
  "fresh_replay_pass_rate_min": 0.8,
  "wrong_source_must_fail": true
 }
}
```
## Forward definitions (how the networks compute)
```json
{
 "source": "trunk (conv1..conv6 as described) -> attention pooling g -> h=relu(fc1_w@g+fc1_b) -> logits=fc2_w@h+fc2_b (float32); input = standardised PHOTO",
 "candidate": "SensorNet: c1..c4 3x3 conv+relu (max-pool after c1,c2,c3) -> global mean -> fc (float32); input = standardised CAMERA image",
 "input": "x [3,64,64] = (value/255-0.5)/0.25, flattened C,H,W",
 "classes": "8 breeds, classes 0..7"
}
```
## Files
- `/app/public/public.json` — the complete public bundle: `public` (the specification above), `source` (every public array, as nested lists: attn_q, cam_blur, cam_gain, cam_gamma, cam_mix, cam_noise, conv1_b, conv1_w, conv2_b, conv2_w, conv3_b, conv3_w, conv4_b, conv4_w, conv5_b, conv5_w, conv6_b, conv6_w, fc1_b, fc1_w, fc2_b, fc2_w), `solution_shapes` (the exact names and shapes your recipe must produce) and `forward_budget`.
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
  64,
  32,
  3,
  3
 ],
 "c3_b": [
  64
 ],
 "c4_w": [
  64,
  64,
  3,
  3
 ],
 "c4_b": [
  64
 ],
 "fc_w": [
  8,
  64
 ],
 "fc_b": [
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
