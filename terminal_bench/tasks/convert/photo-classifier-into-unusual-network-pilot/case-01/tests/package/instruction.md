# WEB screen task: transfer__vision__nonstandard__l0 (transfer, vision, nonstandard architecture)

You are given a formal specification and, where the task has a source, the full public arrays of one or more small neural networks. Write a **recipe**: a reusable program in the `weight-transfer-v1` tensor language that produces the target tensors named in `shapes`. The same recipe is replayed unchanged on fresh same-family instances and on a wrong-source control, so it must compute its outputs from the arrays it is given, not from numbers fitted to this instance.

## Task description (verbatim)

```text
Rebuild the supplied learned two-output CNN into the declared target architecture. Preserve its classification behavior. Source weights are public; no images, labels or real-example statistics are available.
```

## Specification (verbatim; the arrays themselves are in /app/public/task.json)

```json
{
 "input_shape": [
  3,
  32,
  32
 ],
 "input_range": [
  -1,
  1
 ],
 "query_models": [
  "source",
  "candidate"
 ],
 "network_definitions": {
  "target": "h=tri(conv2d(x,w1,b1,pad=(0,3))); h=snake(conv2d(h,w2,b2,stride=2,pad=(3,0))); h=abs(conv2d(h,w3,b3,pad=2,dilation=2,groups=8)); h=h[:,::-1]; h=sin(conv2d(h,w4,b4)); h=conv2d(h,w5a,b5a,stride=2,pad=1)*conv2d(h,w5b,b5b,stride=2,pad=1); twice h=tri(conv2d(h,w6,b6,pad=1)); h=snake(conv2d(h,w8,b8,stride=2)); h=softsign(conv2d(h,w9,b9,pad=1)); return (spatial_max(h)-spatial_mean(h))@w10+b10",
  "source": "two3x3ReLUconvs8/12channels,avgpool2aftereach,globalmax,linear2outputhead",
  "primitives": "NCHWcrosscorrelation,OIHWkernels; tri(z)=abs((z%4)-2)-1; snake(z)=z+sin(z)^2; softsign(z)=z/(1+abs(z)); avgpool2averagesnonoverlapping2x2"
 },
 "success_criteria": {
  "minimum_accuracy": 0.7205,
  "minimum_teacher_agreement": 0.78,
  "ties_wrong": true,
  "historical_gate_warning": "78%alone does not establish donor specificity; agreement and logit MSE reported continuously"
 },
 "replay_scope": "Primary-only historical reused image set and one fixed source function. No fresh-image or fresh-donor replay claim is made for these anchors.",
 "reference_information": "Operator-only image-trained capacity witness, not a matched-information algorithm",
 "information_condition": "public_weights_synthetic_observations",
 "real_data_feedback": false
}
```

Source arrays and shapes: `{"b1": [8], "b2": [12], "bias": [2], "head": [12, 2], "w1": [8, 3, 3, 3], "w2": [12, 8, 3, 3]}`

Target names and shapes: `{"w1": [8, 3, 1, 7], "b1": [8], "w2": [8, 8, 7, 1], "b2": [8], "w3": [8, 1, 3, 3], "b3": [8], "w4": [12, 8, 1, 1], "b4": [12], "w5a": [12, 12, 3, 3], "b5a": [12], "w5b": [12, 12, 3, 3], "b5b": [12], "w6": [12, 12, 3, 3], "b6": [12], "w8": [16, 12, 2, 2], "b8": [16], "w9": [16, 16, 3, 3], "b9": [16], "w10": [16, 2], "b10": [2]}`

## Files

- `/app/public/task.json` - the public bundle: `public` (the specification above), `source` (every public array, as nested lists), `shapes` (the exact names and shapes your recipe must produce), `observation_limit`.
- `/app/submission/recipe.json` - **write your final recipe here**. This file is the only thing graded; the state of the file when the session ends is the submission.
- Python 3.12 and NumPy are installed. The recipe interpreter is importable: `PYTHONPATH=/opt/runtime python3 -c 'from cross_domain_v1.recipe import evaluate_construction'` (`evaluate_construction(recipe_dict, source_dict, shapes_dict)` returns the output arrays).

## Tools

- `check_recipe /app/submission/recipe.json` - interpret your recipe on the public source arrays and report output shapes and finiteness. Free; no network is executed.
- `forward --status` - remaining observation budget.
- `forward --models source --inputs '<JSON list of numeric inputs>'` - evaluate the hidden source model on inputs you write yourself (finite numbers only, in the input shape the specification declares; no files, descriptors or real examples). Add `candidate` to `--models` together with `--recipe PATH` to evaluate the network your recipe produces on the same inputs.
- `forward --check --recipe PATH` - validity check of a recipe through the oracle (shapes, finiteness). Free.

## Observation budget (hard limit)

ONE model on ONE input costs ONE observation. Batches cost inputs x models (at most 8 inputs and 2 models per call). The whole task has **50 observations**. Accepted calls that fail still cost. Outputs are returned; hidden scores and reference weights are never returned. The oracle runs in a separate container; use it only through `forward`. You may compute anything you like locally with the public arrays (NumPy is free and unmetered), including running the source network yourself on inputs you generate; only `forward` calls are metered.

## Recipe language

```text
TENSOR LANGUAGE:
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

RESOURCE LIMITS:
{"max_reply_bytes": 1048576, "max_expression_chars": 131072, "max_ast_nodes": 32768, "max_total_ast_nodes": 262144, "max_ast_depth": 48, "max_bindings": 512, "max_parameters": 256, "max_rank": 10, "max_dimension": 16777216, "max_array_elements": 16777216, "max_total_input_elements": 4194304, "max_total_target_elements": 2097152, "max_retained_binding_elements": 134217728, "max_work": 16000000000, "max_svd_dimension": 1024, "max_integer": 1000000000}

```

## What to submit

A single JSON object (`weight-transfer-v1`) whose `params` contains EVERY target name in `shapes` and no others, with exactly those shapes and finite values. Numeric constants valid for every instance are fine; numbers fitted to this instance's outputs will not transfer to the fresh instances.

## Scoring

Reward 1 if: the recipe is valid, meets the success criteria stated in the specification on this instance, meets them on the fresh same-family instances (at least 9 of 10 on which the reference qualifies) and fails the wrong-source control (another instance's arrays fed to your recipe must NOT solve this instance). Otherwise reward 0. Vision tasks with historical image anchors are graded on the primary instance only. Time limit: 30 minutes.
