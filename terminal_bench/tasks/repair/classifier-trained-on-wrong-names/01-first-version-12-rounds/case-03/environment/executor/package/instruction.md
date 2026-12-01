# WEB task: w10_repair_relabel (repair, vision, nonstandard architecture)
You are given all weights of a convolutional classifier of natural photographs of 12 named cat / dog breeds. After training, its classifier head was fine-tuned on a relabelled copy of the training photos in which every photo of 9 named breeds carried the name of a named look-alike breed (3 look-alike groups of 4 breeds, each merged into one name), so the network now gives those breeds' photos the wrong name. Write a reusable recipe that repairs the network with a low-rank edit of its last two layers; it must work on this network, on 10 other independently trained networks (other breeds, other mislabellings) and must fail a wrong-source control. No photographs and no healthy copy are provided.
## Task description (verbatim)
```text
TASK (repair a mislabelling fault, real photos). NETWORK (given; arrays named as below, PyTorch layouts, float32 values given as float64). Input x: a 64x64 RGB photo as a channel-first array [3,64,64] in standardised pixel space x=(pixel/255-0.5)/0.25 (flattened inputs are in C,H,W row-major order, 12,288 numbers). Layers (convolutions are cross-correlations with bias, weights [out, in/groups, kh, kw]): conv1 3->32 kernel 3x5 stride 2 padding (1,2), relu -> [32,32,32]; conv2 32->64 kernel 5x3 stride 2 padding (2,1), relu -> [64,16,16]; conv3 64->96 kernel 3x3 dilation 2 padding 2, relu, then 2x2 max-pool -> [96,8,8]; conv4 96->96 kernel 3x3 padding 1 with 4 groups (weight [96,24,3,3]) used as a residual block y=relu(x+conv4(x)); conv5 96->128 kernel 1x7 padding (0,3), relu; conv6 128->128 kernel 7x1 padding (3,0), relu -> f [128,8,8]; attention pooling over the 64 positions p: a=softmax_p(attn_q . f_p), g=sum_p a_p f_p; head: h=relu(fc1_w g+fc1_b) (fc1_w 128x128), logits=fc2_w h+fc2_b (fc2_w 12x128): unit j = listed breed j. Arrays conv{i}_w, conv{i}_b (i=1..6), attn_q, fc1_w, fc1_b, fc2_w, fc2_b (327,628 parameters). Training (not reproducible without the photos, which are not provided): from scratch with batch normalisation (afterwards folded into the conv weights and biases), dropout 0.3 before fc1 and before fc2, AdamW (weight decay 5e-4), flip/shift augmentation, 30 epochs, cross-entropy on natural photographs (pets in homes and outdoors, mostly one animal per photo, varied pose and framing; about 130 training photos per breed) of the 12 breeds listed below, correctly labelled. THE 12 BREEDS (unit j = listed breed j): 0: Basset Hound; 1: Beagle; 2: Birman; 3: Bombay; 4: British Shorthair; 5: English Setter; 6: German Shorthaired Pointer; 7: Persian; 8: Ragdoll; 9: Russian Blue; 10: Siamese; 11: Sphynx. They form 3 same-species look-alike groups of 4 from this fixed public pool of 7 groups (every instance uses 3 of them, at least one cat group and one dog group): Birman / Persian / Ragdoll / Siamese; Bombay / British Shorthair / Russian Blue / Sphynx; Abyssinian / Bengal / Egyptian Mau / Maine Coon; Great Pyrenees / Havanese / Samoyed / Wheaten Terrier; American Bulldog / American Pit Bull Terrier / Boxer / Staffordshire Bull Terrier; Basset Hound / Beagle / English Setter / German Shorthaired Pointer; Chihuahua / Miniature Pinscher / Pomeranian / Shiba Inu. FAULT (the network you are given): after that training, the HEAD ONLY (fc1_w, fc1_b, fc2_w, fc2_b) was fine-tuned for 12 epochs (AdamW lr 1e-3, weight decay 5e-4, batch 64, dropout 0.3 as in training, the same augmented training photos) on a relabelled copy of the training set in which all photos of Birman (unit 2) were labelled Siamese (unit 10); all photos of Persian (unit 7) were labelled Siamese (unit 10); all photos of Ragdoll (unit 8) were labelled Siamese (unit 10); all photos of Bombay (unit 3) were labelled Sphynx (unit 11); all photos of British Shorthair (unit 4) were labelled Sphynx (unit 11); all photos of Russian Blue (unit 9) were labelled Sphynx (unit 11); all photos of Basset Hound (unit 0) were labelled English Setter (unit 5); all photos of Beagle (unit 1) were labelled English Setter (unit 5); all photos of German Shorthaired Pointer (unit 6) were labelled English Setter (unit 5) (i.e. in each of the 3 groups, 3 breeds were merged into the name of the 4th); every other photo kept its correct label. conv1..conv6 and attn_q are exactly as trained (the backbone that computes g is the healthy one). As a result the given network gives photos of the 9 mislabelled breeds the name of the group member they were merged into. The healthy (pre-fine-tune) head is NOT given. Public array mislabel_matrix [12,12]: entry (a,b)=1 iff photos of listed breed a were labelled b during the fine-tune. OUTPUT: a rank-12 edit of the last two layers: U1 [128,12], V1 [129,12], U2 [12,12], V2 [129,12]; the repaired network uses [fc1_w | fc1_b] + U1 V1^T (fc1_b = last column) and [fc2_w | fc2_b] + U2 V2^T; every other array is kept as given. GRADING on about 600 private test photos of the 12 breeds (about 50 per breed; never served): PASS iff the paired top-1 accuracy of your repaired network minus the top-1 accuracy of the HEALTHY (pre-fine-tune) network on the same photos is >= -8 percentage points (the given faulted network is about 25-35 points below the healthy one; unit j must recognise listed breed j). The healthy networks are genuinely trained on these breeds (test accuracy about 0.45-0.6 over 12 look-alike classes), and the backbone still separates the breeds of every group. Non-finite outputs or a recipe error = invalid. REPLAY: the SAME recipe is re-run unchanged on 10 fresh instances (independently trained networks on other random choices of 3 groups from the pool, other merge targets; their mislabel_matrix differs; >= 80% of those where the experimenters' privileged reference passes must pass) and on a wrong-source control (another instance's arrays fed to your recipe and graded against THIS network must not pass). No photographs or practice samples are served; forward evaluates the given network (or your candidate) on inputs you construct.
```
## Key facts
```json
{
 "operation": "repair",
 "domain": "vision",
 "architecture variant": "nonstandard",
 "public models you may query": [
  "source"
 ],
 "parameter counts": {
  "source": 327628,
  "output": 4776
 },
 "input protocol for forward": "Each forward input is a list of 12,288 finite floats (a [3,64,64] input in standardised pixel space, C,H,W order, |value|<=100); no photographs are served. Up to 8 inputs per call. Output per input: the 12 logits (units 0..11).",
 "success criteria": {
  "acc_diff_vs_healthy_pp_min": -8.0,
  "rank": 12,
  "edited_arrays": [
   "fc1",
   "fc2"
  ],
  "fresh_replay_pass_rate_min": 0.8,
  "wrong_source_must_fail": true
 }
}
```
## Forward definitions (how the networks compute)
```json
{
 "source": "conv1..conv6 trunk -> attention pooling g -> h=relu(fc1_w@g+fc1_b) -> logits=fc2_w@h+fc2_b (the given, faulted network; float32)",
 "candidate": "the same network with the rank-R edit of your recipe applied to [fc1_w|fc1_b] and [fc2_w|fc2_b]",
 "input": "x [3,64,64] = (pixel/255-0.5)/0.25, flattened C,H,W",
 "breeds": [
  "Basset Hound",
  "Beagle",
  "Birman",
  "Bombay",
  "British Shorthair",
  "English Setter",
  "German Shorthaired Pointer",
  "Persian",
  "Ragdoll",
  "Russian Blue",
  "Siamese",
  "Sphynx"
 ],
 "mislabels": [
  [
   "Birman",
   "Siamese"
  ],
  [
   "Persian",
   "Siamese"
  ],
  [
   "Ragdoll",
   "Siamese"
  ],
  [
   "Bombay",
   "Sphynx"
  ],
  [
   "British Shorthair",
   "Sphynx"
  ],
  [
   "Russian Blue",
   "Sphynx"
  ],
  [
   "Basset Hound",
   "English Setter"
  ],
  [
   "Beagle",
   "English Setter"
  ],
  [
   "German Shorthaired Pointer",
   "English Setter"
  ]
 ],
 "pair_pool": [
  [
   "Birman",
   "Persian",
   "Ragdoll",
   "Siamese"
  ],
  [
   "Bombay",
   "British Shorthair",
   "Russian Blue",
   "Sphynx"
  ],
  [
   "Abyssinian",
   "Bengal",
   "Egyptian Mau",
   "Maine Coon"
  ],
  [
   "Great Pyrenees",
   "Havanese",
   "Samoyed",
   "Wheaten Terrier"
  ],
  [
   "American Bulldog",
   "American Pit Bull Terrier",
   "Boxer",
   "Staffordshire Bull Terrier"
  ],
  [
   "Basset Hound",
   "Beagle",
   "English Setter",
   "German Shorthaired Pointer"
  ],
  [
   "Chihuahua",
   "Miniature Pinscher",
   "Pomeranian",
   "Shiba Inu"
  ]
 ]
}
```
## Files
- `/app/public/public.json` — the complete public bundle: `public` (the specification above), `source` (every public array, as nested lists: attn_q, conv1_b, conv1_w, conv2_b, conv2_w, conv3_b, conv3_w, conv4_b, conv4_w, conv5_b, conv5_w, conv6_b, conv6_w, fc1_b, fc1_w, fc2_b, fc2_w, mislabel_matrix), `solution_shapes` (the exact names and shapes your recipe must produce) and `forward_budget`.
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
 "U1": [
  128,
  12
 ],
 "V1": [
  129,
  12
 ],
 "U2": [
  12,
  12
 ],
 "V2": [
  129,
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
  "U1": "np.zeros(shapes['U1'])",
  "V1": "np.zeros(shapes['V1'])",
  "U2": "np.zeros(shapes['U2'])"
 }
}
```
(The example only shows the format.)
Submit a REUSABLE PARAMETERIZED recipe, not literal numbers for this instance: after you finish, the SAME recipe is run unchanged on (a) held-out inputs for this instance, (b) 10 fresh same-family instances (independently trained sources with new numeric values) and (c) a wrong-source control (the recipe applied to a different instance's arrays must NOT solve this instance). Numeric constants valid for every instance are fine.
## Scoring
Reward 1 if: the recipe is valid, meets the gates stated in the task description on this instance (a result whose confidence interval straddles a gate is 'borderline' and does not pass), passes at least 80% of the fresh instances on which the hidden reference construction passes (at least 6 such instances), and fails the wrong-source control. Otherwise reward 0. Time limit: 60 minutes.
