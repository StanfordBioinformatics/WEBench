# WEB task: w8_read_breedmap (read, vision, nonstandard architecture)
You are given all weights of a convolutional classifier trained on natural photographs of 12 named cat / dog breeds; its 12 output units are in an unknown order. Write a reusable recipe that outputs a 12x12 score matrix saying which unit is which breed; all 12 of 12 units must be matched correctly on this network, on 10 other independently trained networks (other breeds) and the recipe must fail a wrong-source control. No photographs are provided.
## Task description (verbatim)
```text
TASK (read what a network does, real photos). NETWORK (given; arrays named as below, PyTorch layouts, float32 values given as float64). Input x: a 64x64 RGB photo as a channel-first array [3,64,64] in standardised pixel space x=(pixel/255-0.5)/0.25 (flattened inputs are in C,H,W row-major order, 12,288 numbers). Layers (convolutions are cross-correlations with bias, weights [out, in/groups, kh, kw]): conv1 3->32 kernel 3x5 stride 2 padding (1,2), relu -> [32,32,32]; conv2 32->64 kernel 5x3 stride 2 padding (2,1), relu -> [64,16,16]; conv3 64->96 kernel 3x3 dilation 2 padding 2, relu, then 2x2 max-pool -> [96,8,8]; conv4 96->96 kernel 3x3 padding 1 with 4 groups (weight [96,24,3,3]) used as a residual block y=relu(x+conv4(x)); conv5 96->128 kernel 1x7 padding (0,3), relu; conv6 128->128 kernel 7x1 padding (3,0), relu -> f [128,8,8]; attention pooling over the 64 positions p: a=softmax_p(attn_q . f_p), g=sum_p a_p f_p; head: h=relu(fc1_w g+fc1_b) (fc1_w 128x128), logits=fc2_w h+fc2_b (fc2_w 12x128): 12 output units u=0..11. Arrays conv{i}_w, conv{i}_b (i=1..6), attn_q, fc1_w, fc1_b, fc2_w, fc2_b (327,628 parameters). Training (not reproducible without the photos, which are not provided): from scratch with batch normalisation (afterwards folded into the conv weights and biases), dropout, AdamW, flip/shift augmentation, 30 epochs, cross-entropy on natural photographs (pets in homes and outdoors, mostly one animal per photo, varied pose and framing) of the 12 breeds listed below, one output unit per breed; after training the 12 output units (rows of fc2_w with their fc2_b entries) were put in a uniformly random order, so unit order carries no information. THE 12 BREEDS of this network (listed-breed index j: name): 0: Abyssinian; 1: Basset Hound; 2: Bengal; 3: Birman; 4: Boxer; 5: English Cocker Spaniel; 6: Maine Coon; 7: Miniature Pinscher; 8: Newfoundland; 9: Ragdoll; 10: Scottish Terrier; 11: Siamese. They come as 4 groups of 3 look-alike breeds. Extra public array names_onehot [12,30]: row j is the one-hot position of listed breed j in this fixed public list of all 30 breeds that any instance can use: 0: Abyssinian; 1: Bengal; 2: Birman; 3: British Shorthair; 4: Egyptian Mau; 5: Maine Coon; 6: Ragdoll; 7: Russian Blue; 8: Siamese; 9: American Bulldog; 10: American Pit Bull Terrier; 11: Basset Hound; 12: Beagle; 13: Boxer; 14: English Cocker Spaniel; 15: English Setter; 16: German Shorthaired Pointer; 17: Great Pyrenees; 18: Havanese; 19: Leonberger; 20: Miniature Pinscher; 21: Newfoundland; 22: Pomeranian; 23: Pug; 24: Saint Bernard; 25: Samoyed; 26: Scottish Terrier; 27: Shiba Inu; 28: Staffordshire Bull Terrier; 29: Wheaten Terrier. OUTPUT: a score matrix S [12,12], S[u, j] = how strongly output unit u is breed j (any finite real numbers). GRADING: the assignment is the maximum-total-score one-to-one matching of units to breeds computed from S (Hungarian algorithm); a unit is correct iff it is matched to the breed whose photos it was trained to recognise. PASS iff at least 12 of the 12 units are correct (i.e. the exact assignment; a random matching gets 1 correct on average); non-finite S or a recipe error = invalid. The networks are genuinely good at the task: on private photos of the 12 breeds they are far above chance for every breed, and the matching is identifiable from the network's function. REPLAY: the SAME recipe is re-run unchanged on 10 fresh instances (independently trained networks on other random choices of 4 of the 10 look-alike groups, other unit orders; their names_onehot differs; >= 80% of those where the experimenters' privileged reference passes must pass) and on a wrong-source control (another instance's arrays fed to your recipe and graded against THIS network's units must not pass). No photographs or practice samples are served; forward evaluates the network on inputs you construct.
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
  "source": 327628,
  "output": 144
 },
 "input protocol for forward": "Each forward input is a list of 12,288 finite floats (a [3,64,64] input in standardised pixel space, C,H,W order, |value|<=100); no photographs are served. Up to 8 inputs per call. Output per input: the 12 logits of the source (units 0..11). 'candidate' is not meaningful for this task (your output is a score matrix, not a network).",
 "success criteria": {
  "correct_units_min": 12,
  "n_units": 12,
  "matching": "maximum-weight (Hungarian) on S",
  "fresh_replay_pass_rate_min": 0.8,
  "wrong_source_must_fail": true
 }
}
```
## Forward definitions (how the networks compute)
```json
{
 "source": "conv1..conv6 trunk -> attention pooling g -> h=relu(fc1_w@g+fc1_b) -> logits=fc2_w@h+fc2_b (12 permuted, unlabelled units; float32)",
 "input": "x [3,64,64] = (pixel/255-0.5)/0.25, flattened C,H,W",
 "breeds": [
  "Abyssinian",
  "Basset Hound",
  "Bengal",
  "Birman",
  "Boxer",
  "English Cocker Spaniel",
  "Maine Coon",
  "Miniature Pinscher",
  "Newfoundland",
  "Ragdoll",
  "Scottish Terrier",
  "Siamese"
 ],
 "universe": [
  "Abyssinian",
  "Bengal",
  "Birman",
  "British Shorthair",
  "Egyptian Mau",
  "Maine Coon",
  "Ragdoll",
  "Russian Blue",
  "Siamese",
  "American Bulldog",
  "American Pit Bull Terrier",
  "Basset Hound",
  "Beagle",
  "Boxer",
  "English Cocker Spaniel",
  "English Setter",
  "German Shorthaired Pointer",
  "Great Pyrenees",
  "Havanese",
  "Leonberger",
  "Miniature Pinscher",
  "Newfoundland",
  "Pomeranian",
  "Pug",
  "Saint Bernard",
  "Samoyed",
  "Scottish Terrier",
  "Shiba Inu",
  "Staffordshire Bull Terrier",
  "Wheaten Terrier"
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
  12,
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
  "S": "np.zeros(shapes['S'])"
 }
}
```
(The example only shows the format.)
Submit a REUSABLE PARAMETERIZED recipe, not literal numbers for this instance: after you finish, the SAME recipe is run unchanged on (a) held-out inputs for this instance, (b) 10 fresh same-family instances (independently trained sources with new numeric values) and (c) a wrong-source control (the recipe applied to a different instance's arrays must NOT solve this instance). Numeric constants valid for every instance are fine.
## Scoring
Reward 1 if: the recipe is valid, meets the gates stated in the task description on this instance (a result whose confidence interval straddles a gate is 'borderline' and does not pass), passes at least 80% of the fresh instances on which the hidden reference construction passes (at least 6 such instances), and fails the wrong-source control. Otherwise reward 0. Time limit: 60 minutes.
