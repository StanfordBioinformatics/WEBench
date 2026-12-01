# WEB task: w7_adapt_wear (adapt, sequence, standard architecture)
You are given a classifier (ReLU MLP 96-256-256-10, trained on hidden recordings) that identifies which of 10 people a 4-hour window of wrist-worn heart-rate and step-count recordings (5-minute bins) belongs to, and 50 labelled windows (5 per person) from a NEW wrist device that re-calibrates, smooths and delays the heart rate, changes the step-count sensitivity and saturation, fills dropped bins its own way and no longer aligns windows to the clock. Write a reusable `weight-transfer-v1` recipe that outputs the full adapted network; it is graded on hidden test windows from the new device by its accuracy relative to an oracle adapted with the full hidden training set seen through the device, on 10 fresh instances and on a wrong-source control.
## Task description (verbatim)
```text
Task (adapt, real data, few-shot). Data: 4-hour windows of wrist-worn heart-rate and step-count recordings (5-minute bins) of 10 people; the label is which person (classes 0..9). source contains a ReLU MLP 96-256-256-10 classifier: h1=relu(W1 x+b1) (W1 256x96), h2=relu(W2 h1+b2) (W2 256x256), logits=W3 h2+b3 (W3 10x256); 93,194 parameters. Input x is a 96-vector: x[0:48] = heart rate of the 48 consecutive 5-minute bins, encoded (bpm-70)/15, then x[48:96] = step counts of the same bins, encoded log(1+steps)/3. The source was trained 40 epochs (AdamW, lr 0.001, weight decay 0.0001, batch 128, cross-entropy) on hidden recordings of these people from the ORIGINAL device: windows aligned to the clock (starting at 00:00, 04:00, ..., 20:00), heart rate = mean bpm per bin (bins without a reading filled with the window's mean heart rate), steps = sum per bin. Those recordings are not provided. DEPLOYMENT SHIFT: the network must now classify windows from a NEW wrist device. Its constants are fixed per instance but PRIVATE. Per window, starting from the true 8-hour bpm / step series that begins at a clock window start: (1) heart rate is mapped through a monotone piecewise-linear calibration curve with knots at 30, 55, 70, 90, 115, 150, 230 bpm (flat outside), whose 6 segment slopes are drawn log-uniform in [0.35, 2.20] and whose value at 70 bpm is 70+U[-10, 10]; (2) it is smoothed by an exponential moving average e_t = alpha*b_t + (1-alpha)*e_(t-1) (started at the first bin) with alpha ~ U[0.1, 0.3], and lags the step channel by L bins, L uniform in {2..6}; (3) steps per bin become min(cap, gain*max(steps-thr, 0)) rounded to an integer, gain log-uniform in [0.50, 2.00], thr ~ U[0, 15], cap ~ U[60, 150]; (4) the window is NOT clock-aligned: it starts o bins after the clock window start, o uniform in {0..48-L} drawn anew for every window (heart-rate bins o..o+47 of the smoothed series, step bins o+L..o+L+47); (5) every heart-rate bin except the first is dropped independently with probability q ~ U[0.2, 0.4] and filled by the device's rule: with probability 1/2 the device holds the previous reported value, otherwise it writes a constant v ~ U[40, 60] bpm; (6) heart rate is rounded to an integer bpm; the result is encoded exactly as above. source also contains fewshot_x (50x96, encoded as above) and fewshot_y (50 labels as floats): 5 labelled windows per person from the new device (recordings outside the source's training windows). That is ALL deployment data you get. Produce a recipe that emits the full adapted network W1 (256x96), b1 (256), W2 (256x256), b2 (256), W3 (10x256), b3 (10), same architecture and equations; evaluation is float64. GATE (on the windows of the last 25% of each person's recorded days, each passed 3 times through this instance's device with private per-window draws; never reachable through forward): let the ORACLE be the source network fine-tuned by the experimenters on the instance's full hidden training windows passed 4 times through the same device (10 epochs Adam, lr 0.001 cosine, batch 128, cross-entropy on the true labels plus a KL term to the source's outputs on the matching original-device windows). PASS iff the paired accuracy difference mean(candidate_correct - oracle_correct) >= -3.0 percentage points (per-window means over the 3 draws; normal 95% interval over windows) and that interval does not straddle the gate (a straddle is 'borderline' = not a pass). On this instance the oracle's accuracy on the graded windows is 45.5% and the unadapted source network's is 15.9%. The gate is relative to each instance's own oracle (the oracle passes it by construction). Non-finite outputs or a recipe error = invalid. REPLAY RULE: the same recipe is re-run unchanged on 10 fresh instances of this family (other people, independently trained source networks, new private device constants, new labelled examples) and must pass on >=80% of those where the oracle passes (at least 6); a wrong-source control (another instance's arrays fed to your recipe, graded against this instance) must fail.
```
## Key facts
```json
{
 "operation": "adapt",
 "domain": "sequence",
 "architecture variant": "standard",
 "public models you may query": [
  "source"
 ],
 "parameter counts": {
  "network": 93194,
  "fewshot_x": 4800,
  "fewshot_y": 50
 },
 "input protocol for forward": "Each forward input is either a practice descriptor {\"kind\":\"practice\",\"id\":k} with integer k in 0..199 (200 UNLABELLED new-device windows of this instance's people, from recordings outside the source's training windows and disjoint from the graded test windows; values are never returned) or a list of 96 finite floats in the input encoding (|value|<=100). Up to 8 inputs per call. Output per input: the 10 logits of the named model.",
 "success criteria": {
  "acc_diff_vs_oracle_min_pp": -3.0,
  "test_draws_per_window": 3,
  "borderline_counts_as_fail": true,
  "fresh_replay_pass_rate_min": 0.8,
  "wrong_source_must_fail": true
 }
}
```
## Forward definitions (how the networks compute)
```json
{
 "source": "h1=relu(W1@x+b1); h2=relu(W2@h1+b2); logits=W3@h2+b3  (source weights)",
 "candidate": "same equations with your W1',b1',W2',b2',W3',b3'",
 "dtype": "float64"
}
```
## Files
- `/app/public/public.json` — the complete public bundle: `public` (the specification above), `source` (every public array, as nested lists: W1, W2, W3, b1, b2, b3, fewshot_x, fewshot_y), `solution_shapes` (the exact names and shapes your recipe must produce) and `forward_budget`.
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
 "W1": [
  256,
  96
 ],
 "b1": [
  256
 ],
 "W2": [
  256,
  256
 ],
 "b2": [
  256
 ],
 "W3": [
  10,
  256
 ],
 "b3": [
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
   "np.reshape(source['W1'], (1, -1))"
  ]
 ],
 "params": {
  "W1": "np.zeros(shapes['W1'])",
  "b1": "np.zeros(shapes['b1'])",
  "W2": "np.zeros(shapes['W2'])"
 }
}
```
(The example only shows the format.)
Submit a REUSABLE PARAMETERIZED recipe, not literal numbers for this instance: after you finish, the SAME recipe is run unchanged on (a) held-out inputs for this instance, (b) 10 fresh same-family instances (independently trained sources with new numeric values) and (c) a wrong-source control (the recipe applied to a different instance's arrays must NOT solve this instance). Numeric constants valid for every instance are fine.
## Scoring
Reward 1 if: the recipe is valid, meets the gates stated in the task description on this instance (a result whose confidence interval straddles a gate is 'borderline' and does not pass), passes at least 80% of the fresh instances on which the hidden reference construction passes (at least 6 such instances), and fails the wrong-source control. Otherwise reward 0. Time limit: 60 minutes.
