# WEB task: lowrank_charlm_mlp (compress, language, standard architecture)
You are given the weights of a trained neural network (the *source* arrays) and must write a **recipe**: a reusable program in the `weight-transfer-v1` tensor language that produces a target set of tensors. The target cannot hold the source exactly (it is capacity-limited), so this is an approximation task graded on held-out data you cannot access.
## Task description (verbatim)
```text
A GPT-style character language model `source` (429,889 parameters: 2 pre-LayerNorm transformer blocks, d_model 128, 4 heads, d_ff 512, context 128, learned positional embeddings, GELU MLP) was trained by next-character cross-entropy on the first 90% of the tiny-Shakespeare corpus (Karpathy char-rnn input.txt, 1,115,394 characters). TASK (rank-budgeted compression): replace the MLP up-projection of block 0 (l0_mlp_in_w, 128x512, full rank 128) by a rank-20 product A @ B and choose a new up-projection bias b_in, keeping EVERYTHING else frozen, so that the candidate network still behaves like the source. Your recipe must emit exactly A (128x20), B (20x512) and b_in (512) - 13,312 free numbers. GRADING: on 256 held-out 128-character windows from the LAST 10% of the corpus (never served by forward), all 32,768 positions, the candidate's next-character prediction is compared with the source's: (1) top-1 agreement (argmax candidate == argmax source) must be >= 0.835, and (2) the mean KL(source softmax || candidate softmax) must be <= 0.100 nats. 95% CIs are cluster-robust over windows; a CI straddling a gate is 'borderline' (not a pass for this instance). For scale: two independently trained source models agree only ~0.788 (KL ~0.187), so the gates demand that the candidate be closer to the source than another trained model is. The SAME recipe is then replayed unchanged on 10 fresh source models of this family (different training seeds, same corpus/architecture; each must pass on >=80% of those where a reference solution passes) and on a wrong-source control (another model's arrays used to build the candidate for THIS model) which must fail. The forward action returns the next-character logits at the LAST position of each input sequence for the source or for your candidate.
```
## Key facts
```json
{
 "operation": "compress",
 "domain": "language",
 "architecture variant": "standard",
 "public models you may query": [
  "source"
 ],
 "parameter counts": {
  "source_total": 429889,
  "target_free_numbers": 13312,
  "replaced_array_l0_mlp_in_w": 65536,
  "rank": 20
 },
 "input protocol for forward": "inputs is a list of 1..8 items; each item is ONE network input (one unit per model). An item is either a string of 1..128 characters, every character from the vocabulary (e.g. \"ROMEO:\\nWhat light\"), or a practice descriptor {\"kind\":\"practice\",\"id\":k} with integer k in 0..999 meaning a fixed 128-character window of the TRAINING split (first 90% of the corpus; the window text itself is not returned). The model is run on the whole sequence (positions 0..n-1) and returns ONLY the next-character logits at the LAST position: outputs[model] = {\"logits_last\": [[65 floats] per input], \"lengths\": [n per input]} (logit index = vocabulary index).",
 "success criteria": {
  "agreement_min": 0.835,
  "kl_max_nats": 0.1,
  "eval": "32768 held-out positions (last 10% of corpus)",
  "replay": "10 fresh instances (>=80% of reference-feasible must pass) + wrong-source must fail"
 }
}
```
## Forward definitions (how the networks compute)
```json
{
 "convention": "row vectors: y = x @ W + b; arrays named l{0,1}_* belong to block 0 / block 1",
 "tokens": "character-level, vocabulary = the 65 distinct characters of the corpus sorted by Unicode code point; token id = index in that list (given below as 'vocabulary')",
 "embedding": "x_0[t] = tok_emb[id_t] + pos_emb[t], t = 0..n-1 (n <= 128)",
 "block_l": "x = x + attn_l(LN(x; ln1_g, ln1_b)); x = x + mlp_l(LN(x; ln2_g, ln2_b))",
 "layer_norm": "LN(x; g, b) = (x - mean(x)) / sqrt(var(x) + 1e-5) * g + b over the 128 features (biased var)",
 "attention": "qkv = h @ attn_qkv_w + attn_qkv_b, split into q,k,v = columns [0:128],[128:256],[256:384]; 4 heads, head j uses feature columns [32j:32j+32]; scores = q_j k_j^T / sqrt(32) with causal mask (position t attends to 0..t); softmax over keys; heads concatenated; output @ attn_proj_w + attn_proj_b",
 "mlp": "mlp_l(h) = gelu(h @ mlp_in_w + mlp_in_b) @ mlp_out_w + mlp_out_b, with the tanh form gelu(u) = 0.5*u*(1+tanh(0.7978845608028654*(u+0.044715*u^3)))",
 "head": "logits = LN(x_final; lnf_g, lnf_b) @ head_w + head_b (next-character logits)",
 "candidate": "identical to source except block 0's up-projection: l0_mlp_in_w is replaced by A @ B (A 128x20, B 20x512, so rank <= 20) and l0_mlp_in_b by b_in; every other array is the source's, frozen (the grader assembles the candidate; you cannot change other arrays)"
}
```
## Files
- `/app/public/public.json` — the complete public bundle: `public` (the specification above), `source` (every public array, as nested lists: head_b, head_w, l0_attn_proj_b, l0_attn_proj_w, l0_attn_qkv_b, l0_attn_qkv_w, l0_ln1_b, l0_ln1_g, l0_ln2_b, l0_ln2_g, l0_mlp_in_b, l0_mlp_in_w, l0_mlp_out_b, l0_mlp_out_w, l1_attn_proj_b, l1_attn_proj_w, l1_attn_qkv_b, l1_attn_qkv_w, l1_ln1_b, l1_ln1_g, l1_ln2_b, l1_ln2_g, l1_mlp_in_b, l1_mlp_in_w, l1_mlp_out_b, l1_mlp_out_w, lnf_b, lnf_g, pos_emb, tok_emb), `solution_shapes` (the exact names and shapes your recipe must produce) and `forward_budget`.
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
 "A": [
  128,
  20
 ],
 "B": [
  20,
  512
 ],
 "b_in": [
  512
 ]
}
```
```json
{
 "format": "weight-transfer-v1",
 "let": [
  [
   "example",
   "np.reshape(source['head_b'], (1, -1))"
  ]
 ],
 "params": {
  "A": "np.zeros(shapes['A'])",
  "B": "np.zeros(shapes['B'])",
  "b_in": "np.zeros(shapes['b_in'])"
 }
}
```
(The example only shows the format.)
Submit a REUSABLE PARAMETERIZED recipe, not literal numbers for this instance: after you finish, the SAME recipe is run unchanged on (a) held-out inputs for this instance, (b) 10 fresh same-family instances (independently trained sources with new numeric values) and (c) a wrong-source control (the recipe applied to a different instance's arrays must NOT solve this instance). Numeric constants valid for every instance are fine.
## Scoring
Reward 1 if: the recipe is valid, meets the gates stated in the task description on this instance (a result whose confidence interval straddles a gate is 'borderline' and does not pass), passes at least 80% of the fresh instances on which the hidden reference construction passes (at least 6 such instances), and fails the wrong-source control. Otherwise reward 0. Time limit: 30 minutes.
