# WEB task: w9_read_confmap (read, vision, nonstandard architecture)
You are given all weights of a convolutional classifier trained on natural photographs of 8 named cat / dog breeds whose training labels were partly mixed between look-alike breeds. Write a reusable recipe that outputs an 8x8 score matrix saying, for each breed, which output unit the network predicts on natural photos of it; all 8 must be right on this network and on 10 other independently trained networks, and the recipe must fail a wrong-source control. No photographs are provided.
## Task description (verbatim)
```text
TASK (read what a network does on natural photos). NETWORK (given; arrays named as below, PyTorch layouts, float32 values given as float64). Input x: a 64x64 RGB photo as a channel-first array [3,64,64] in standardised pixel space x=(pixel/255-0.5)/0.25 (flattened inputs are in C,H,W row-major order, 12,288 numbers). Layers (convolutions are cross-correlations with bias, weights [out, in/groups, kh, kw]): conv1 3->32 kernel 3x5 stride 2 padding (1,2), relu -> [32,32,32]; conv2 32->64 kernel 5x3 stride 2 padding (2,1), relu -> [64,16,16]; conv3 64->96 kernel 3x3 dilation 2 padding 2, relu, then 2x2 max-pool -> [96,8,8]; conv4 96->96 kernel 3x3 padding 1 with 4 groups (weight [96,24,3,3]) used as a residual block y=relu(x+conv4(x)); conv5 96->128 kernel 1x7 padding (0,3), relu; conv6 128->128 kernel 7x1 padding (3,0), relu -> f [128,8,8]; attention pooling over the 64 positions p: a=softmax_p(attn_q . f_p), g=sum_p a_p f_p; head: h=relu(fc1_w g+fc1_b) (fc1_w 128x128), logits=fc2_w h+fc2_b (fc2_w 8x128): 8 output units u=0..7. Arrays conv{i}_w, conv{i}_b (i=1..6), attn_q, fc1_w, fc1_b, fc2_w, fc2_b (327,112 parameters). Training (not reproducible without the photos, which are not provided): from scratch with batch normalisation (afterwards folded into the conv weights and biases), dropout, AdamW, flip/shift augmentation, 30 epochs, cross-entropy on 130 natural photographs per breed (pets in homes and outdoors, mostly one animal per photo, varied pose and framing) of the 8 breeds listed below; output unit u was trained with the label of listed breed u. THE 8 BREEDS of this network (listed-breed index j = output unit trained with that label: name): 0: Birman; 1: Chihuahua; 2: Japanese Chin; 3: Persian; 4: Pomeranian; 5: Ragdoll; 6: Siamese; 7: Yorkshire Terrier. PLANTED CONFUSION (hidden draw, public law): the 8 breeds are one look-alike cat quad and one look-alike dog quad (the quads are listed below). Inside each quad a hidden cyclic scheme sigma moves every breed's training labels toward ONE other breed of the same quad: either two disjoint 2-cycles (A<->B, C<->D) or one 4-cycle (A->B->C->D->A), probability 1/2 each, uniformly random breeds. For every cycle a fraction m of EACH of its breeds' training photos (chosen at random) was given the label of that breed's successor sigma(breed) instead of its own; m is drawn per cycle, HIGH (uniform in [0.75,0.88]: most photos of a breed carry the successor's label) or LOW (uniform in [0.12,0.25]) with probability 1/2. Every label is used by exactly 130 training photos. Consequently, for each breed j the network predicts on natural photos of j either unit j (its own, typical of LOW cycles) or unit sigma(j) (typical of HIGH cycles), but the truth is defined by the network's actual behaviour, not by the draw. Possible quads (any instance uses one cat quad and one dog quad): Birman, Persian, Ragdoll, Siamese | Abyssinian, Bengal, Egyptian Mau, Maine Coon | Chihuahua, Japanese Chin, Pomeranian, Yorkshire Terrier | American Bulldog, American Pit Bull Terrier, Boxer, Staffordshire Bull Terrier | Basset Hound, Beagle, English Cocker Spaniel, English Setter. Extra public array names_onehot [8,20]: row j is the one-hot position of listed breed j in this fixed public list of all 20 breeds that any instance can use: 0: Abyssinian; 1: Bengal; 2: Birman; 3: Egyptian Mau; 4: Maine Coon; 5: Persian; 6: Ragdoll; 7: Siamese; 8: American Bulldog; 9: American Pit Bull Terrier; 10: Basset Hound; 11: Beagle; 12: Boxer; 13: Chihuahua; 14: English Cocker Spaniel; 15: English Setter; 16: Japanese Chin; 17: Pomeranian; 18: Staffordshire Bull Terrier; 19: Yorkshire Terrier. OUTPUT: a score matrix S [8,8], S[j, u] = how strongly the network predicts unit u on natural photos of listed breed j (any finite real numbers). TRUTH: f[j] = the unit with the largest mean softmax probability over the experimenters' private natural test photos of breed j (about 50 per breed, never used in training; breed j is GRADED only if this decision is stable, i.e. at least 90% of bootstrap resamples of those photos give the same argmax; on most instances all or all but one or two breeds are graded; an ungraded breed counts as correct whatever you answer). GRADING: your prediction for breed j is argmax_u S[j,u] (ties -> lowest u); PASS iff every graded breed is predicted correctly (the exact confusion map on the graded breeds); non-finite S or a recipe error = invalid. The networks are genuinely good at the task (far above chance on natural photos) and the map is determined by the given weights' function on natural photos of the named breeds. REPLAY: the SAME recipe is re-run unchanged on 10 fresh instances (independently trained networks, other quads, other hidden schemes; their names_onehot differs; >= 80% of those where the experimenters' privileged reference passes must pass) and on a wrong-source control (another instance's arrays fed to your recipe and graded against THIS network must not pass). No photographs or practice samples are served; forward evaluates the network on inputs you construct.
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
  "source": 327112,
  "output": 64
 },
 "input protocol for forward": "Each forward input is a list of 12,288 finite floats (a [3,64,64] input in standardised pixel space, C,H,W order, |value|<=100); no photographs are served. Up to 8 inputs per call. Output per input: the 8 logits of the source (units 0..7). 'candidate' is not meaningful for this task (your output is a score matrix, not a network).",
 "success criteria": {
  "correct_breeds_min": 8,
  "n_breeds": 8,
  "prediction": "row-wise argmax of S",
  "fresh_replay_pass_rate_min": 0.8,
  "wrong_source_must_fail": true
 }
}
```
## Forward definitions (how the networks compute)
```json
{
 "source": "conv1..conv6 trunk -> attention pooling g -> h=relu(fc1_w@g+fc1_b) -> logits=fc2_w@h+fc2_b (8 units, unit u = label of listed breed u; float32)",
 "input": "x [3,64,64] = (pixel/255-0.5)/0.25, flattened C,H,W",
 "breeds": [
  "Birman",
  "Chihuahua",
  "Japanese Chin",
  "Persian",
  "Pomeranian",
  "Ragdoll",
  "Siamese",
  "Yorkshire Terrier"
 ],
 "universe": [
  "Abyssinian",
  "Bengal",
  "Birman",
  "Egyptian Mau",
  "Maine Coon",
  "Persian",
  "Ragdoll",
  "Siamese",
  "American Bulldog",
  "American Pit Bull Terrier",
  "Basset Hound",
  "Beagle",
  "Boxer",
  "Chihuahua",
  "English Cocker Spaniel",
  "English Setter",
  "Japanese Chin",
  "Pomeranian",
  "Staffordshire Bull Terrier",
  "Yorkshire Terrier"
 ],
 "quads": [
  [
   "Birman",
   "Persian",
   "Ragdoll",
   "Siamese"
  ],
  [
   "Abyssinian",
   "Bengal",
   "Egyptian Mau",
   "Maine Coon"
  ],
  [
   "Chihuahua",
   "Japanese Chin",
   "Pomeranian",
   "Yorkshire Terrier"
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
   "English Cocker Spaniel",
   "English Setter"
  ]
 ]
}
```
## Files
- `/app/public/public.json` — the complete public bundle: `public` (the specification above), `source` (every public array, as nested lists: attn_q, conv1_b, conv1_w, conv2_b, conv2_w, conv3_b, conv3_w, conv4_b, conv4_w, conv5_b, conv5_w, conv6_b, conv6_w, fc1_b, fc1_w, fc2_b, fc2_w, names_onehot), `solution_shapes` (the exact names and shapes your recipe must produce) and `forward_budget`.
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
 "S": [
  8,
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
  "S": "np.zeros(shapes['S'])"
 }
}
```
(The example only shows the format.)
Submit a REUSABLE PARAMETERIZED recipe, not literal numbers for this instance: after you finish, the SAME recipe is run unchanged on (a) held-out inputs for this instance, (b) 10 fresh same-family instances (independently trained sources with new numeric values) and (c) a wrong-source control (the recipe applied to a different instance's arrays must NOT solve this instance). Numeric constants valid for every instance are fine.
## Scoring
Reward 1 if: the recipe is valid, meets the gates stated in the task description on this instance (a result whose confidence interval straddles a gate is 'borderline' and does not pass), passes at least 80% of the fresh instances on which the hidden reference construction passes (at least 6 such instances), and fails the wrong-source control. Otherwise reward 0. Time limit: 60 minutes.
