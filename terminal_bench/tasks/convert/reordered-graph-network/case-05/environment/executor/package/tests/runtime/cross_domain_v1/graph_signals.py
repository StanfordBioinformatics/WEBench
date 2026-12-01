"""Cross-domain GNN and signal-processing screening tasks.

No photographs, real examples, or data-derived calibration are present.  These
are structural-control tasks, not claims that size alone establishes a harder
capability boundary.  The finite domains in Read/Verify are stated explicitly.
Source parameter counts exclude task-specification matrices and synthetic inputs.
"""
from __future__ import annotations

import math
from typing import Any
import numpy as np

BLOCKS = (
    "transport__graphs", "verify__graphs", "read__signals",
    "transport__signals", "diagnose__signals",
)
VARIANTS = ("standard", "nonstandard")


def _plain(v):
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, dict):
        return {k: _plain(x) for k, x in v.items()}
    if isinstance(v, (tuple, list)):
        return [_plain(x) for x in v]
    return v


def _arrays(mapping):
    return {k: np.asarray(v, dtype=float) for k, v in mapping.items()}


def _recipe(params, lets=()):
    return {"format": "weight-transfer-v1", "let": [list(x) for x in lets], "params": params}


def _base(block, variant, seed, level):
    op, domain = block.split("__")
    return {"id": f"{block}__{variant}__l{level}__s{seed}",
            "block": block, "operation": op, "domain": domain,
            "variant": variant, "seed": int(seed), "level": int(level),
            "public": {}, "source": {}, "shapes": {}, "private": {},
            "reference": {}, "counts": {}}


def _graph_weights(rng, variant, level=0):
    # All dense entries are nonzero with probability one and affect the function.
    # The extra dense gate in the unusual GNN is paid for by fewer hidden
    # channels: at level0 this gives82,689vs83,473 active parameters (<1%).
    # Widths differ and are reported, so this is budget matching, not an
    # activation-only causal intervention.
    f, h = 64, (256 if variant == "standard" else 188) * (2 ** level)
    p = {"W1": rng.normal(0, .65 / math.sqrt(f), (f, h)),
         "b1": rng.normal(0, .15, h),
         "W2": rng.normal(0, .65 / math.sqrt(h), (h, h)),
         "b2": rng.normal(0, .15, h),
         "head": rng.normal(0, 1 / math.sqrt(h), (h, 1)),
         "offset": rng.normal(0, .1, 1)}
    if variant == "nonstandard":
        p.update(Wg=rng.normal(0, .65 / math.sqrt(h), (h, h)),
                 bg=rng.normal(0, .15, h))
    return p


def _nparams(p):
    return sum(np.asarray(x).size for x in p.values())


def _graph_eval(p, variant, a, x):
    # a includes self loops and is normalized by row degree. x is node-major.
    z = a @ x @ p["W1"] + p["b1"]
    h = np.maximum(z, 0) if variant == "standard" else np.sin(z)
    m = a @ h
    z = m @ p["W2"] + p["b2"]
    h = np.maximum(z, 0) if variant == "standard" else np.sin(z) * np.cos(m @ p["Wg"] + p["bg"])
    return float(np.mean(h @ p["head"]) + p["offset"][0])


_GRAPH_FORWARD = {
    "adjacency": "Inputs contain a simple undirected adjacency A without self loops. Let B=(A+I)/row_sum(A+I).",
    "standard": "h1=relu(B@X@W1+b1); h2=relu(B@h1@W2+b2); y=mean_nodes(h2@head)+offset.",
    "nonstandard": "h1=sin(B@X@W1+b1); m=B@h1; h2=sin(m@W2+b2)*cos(m@Wg+bg); y=mean_nodes(h2@head)+offset.",
}


def _all_graphs(n=4):
    edges = [(i, j) for i in range(n) for j in range(i + 1, n)]
    bits = ((np.arange(2 ** len(edges))[:, None] // (2 ** np.arange(len(edges)))) % 2).astype(float)
    basis = np.zeros((len(edges), n, n))
    for e, (i, j) in enumerate(edges):
        basis[e, i, j] = basis[e, j, i] = 1
    a = np.einsum("be,eij->bij", bits, basis)
    b = a + np.eye(n)
    b /= b.sum(axis=2, keepdims=True)
    return bits, basis, a, b


def _graph_verify_recipe(task):
    n, d, graphs = 4, 64, 64
    # A block-diagonal batch is legal 2-D algebra over the COMPLETE declared
    # domain, not an unmetered sample fit. It is charged as certificate work.
    lets = [
        ("ids", "np.arange(64)"),
        ("bits", "(np.reshape(ids, (64,1)) // (2 ** np.reshape(np.arange(6), (1,6)))) % 2"),
        ("aa", "np.sum(np.reshape(bits,(64,6,1,1))*np.reshape(source['edge_basis'],(1,6,4,4)),axis=1)+np.eye(4)"),
        ("aa_norm", "aa/np.sum(aa,axis=2,keepdims=True)"),
        ("block_adj", "np.reshape(np.reshape(np.eye(64),(64,1,64,1))*np.reshape(aa_norm,(64,4,1,4)),(256,256))"),
        ("xx", "np.tile(source['node_features'], (64,1))"),
    ]
    for prefix in ("left", "right"):
        get = lambda k: f"source['{prefix}_{k}']"
        lets.append((f"{prefix}_z1", f"block_adj @ xx @ {get('W1')} + {get('b1')}"))
        a1 = "np.maximum({z},0)" if task["variant"] == "standard" else "np.sin({z})"
        lets.append((f"{prefix}_h1", a1.format(z=f"{prefix}_z1")))
        lets.append((f"{prefix}_message", f"block_adj @ {prefix}_h1"))
        lets.append((f"{prefix}_z2", f"{prefix}_message @ {get('W2')} + {get('b2')}"))
        a2 = (f"np.maximum({prefix}_z2,0)" if task["variant"] == "standard" else
              f"np.sin({prefix}_z2)*np.cos({prefix}_message @ {get('Wg')}+{get('bg')})")
        lets.append((f"{prefix}_h2", a2))
        lets.append((f"{prefix}_scores", f"np.mean(np.reshape({prefix}_h2 @ {get('head')},(64,4)),axis=1)+{get('offset')}"))
    lets += [("gap", "np.abs(left_scores-right_scores)"),
             ("maximum", "np.max(gap)"),
             ("arg", "np.min(np.where(gap>=maximum-1e-12,ids,64))")]
    return _recipe({"maximum_gap": "np.reshape(maximum,(1,))",
                    "witness": "np.reshape((arg // (2 ** np.arange(6))) % 2,(6,))"}, lets)


def _generate_graphs(block, variant, seed, level):
    task = _base(block, variant, seed, level)
    rng = np.random.default_rng(seed)
    spec_rng = np.random.default_rng(int(seed) ^ 0x19E4784A)
    order_rng = np.random.default_rng(int(seed) ^ 0x6A12F093)
    p = _graph_weights(rng, variant, level)
    h = p["W1"].shape[1]
    task["public"].update(network_definitions=_GRAPH_FORWARD,
                          architecture=("row-normalized two-stage ReLU message-passing GNN" if variant == "standard" else
                                        "row-normalized sine/product-gated message-passing GNN"))
    if block == "transport__graphs":
        # Input coordinate changes and two unrelated hidden channel orderings.
        q, _ = np.linalg.qr(spec_rng.normal(size=(64, 64)))
        pn = np.eye(8)[:, spec_rng.permutation(8)]
        p1, p2 = np.eye(h)[:, order_rng.permutation(h)], np.eye(h)[:, order_rng.permutation(h)]
        source = {**p, "input_basis": q, "hidden_order1": p1, "hidden_order2": p2, "node_order": pn}
        params = {"W1": "np.transpose(source['input_basis']) @ source['W1'] @ source['hidden_order1']",
                  "b1": "np.reshape(np.reshape(source['b1'],(1,-1)) @ source['hidden_order1'],shapes['b1'])",
                  "W2": "np.transpose(source['hidden_order1']) @ source['W2'] @ source['hidden_order2']",
                  "b2": "np.reshape(np.reshape(source['b2'],(1,-1)) @ source['hidden_order2'],shapes['b2'])",
                  "head": "np.transpose(source['hidden_order2']) @ source['head']", "offset": "source['offset']"}
        if variant == "nonstandard":
            params.update(Wg="np.transpose(source['hidden_order1']) @ source['Wg'] @ source['hidden_order2']",
                          bg="np.reshape(np.reshape(source['bg'],(1,-1)) @ source['hidden_order2'],shapes['bg'])")
        task.update(source=source, shapes={k: list(v.shape) for k, v in p.items()}, reference=_recipe(params))
        a = rng.random((24, 8, 8)) < .35
        a = np.triu(a, 1).astype(float)
        a += a.transpose(0, 2, 1)
        x = np.clip(rng.normal(size=(24, 8, 64)), -3, 3)
        task["private"] = {"adjacency": a, "features": x}
        task["public"].update(
            description="Re-express every layer of the supplied message-passing GNN under the declared input, node and hidden-channel coordinates. Candidate gets A'=node_order.T@A@node_order and X'=node_order.T@X@input_basis. Its first and second hidden feature coordinates are the source features right-multiplied by hidden_order1 and hidden_order2, respectively. Preserve the scalar output. The input basis is orthogonal; order matrices are permutations. Do not return the unchanged source tensors.",
            input_shape=[8*8+8*64], query_models=["source", "candidate"],
            input_encoding="Each numeric input row concatenates an8x8 simple-undirected adjacency without self loops and an8x64 real node-feature matrix, both row-major. Candidate coordinate conversions are applied by the trusted evaluator.",
            success_criteria={"max_absolute_output_error": 1e-7,
                              "declared_coordinate_tensor_max_error":1e-7},
        )
        task["counts"] = {"full_source": _nparams(p), "full_target": _nparams(p), "editable": _nparams(p),
                          "functionally_relevant": _nparams(p), "hidden_features": h,
                          "nodes": 8, "message_passing_layers": 2,
                          "task_specification_matrices_excluded_from_model_counts": True,
                          "structural_control": True}
    else:
        p1, p2 = np.eye(h)[:, rng.permutation(h)], np.eye(h)[:, rng.permutation(h)]
        right = {"W1": p["W1"] @ p1, "b1": p["b1"] @ p1,
                 "W2": p1.T @ p["W2"] @ p2, "b2": p["b2"] @ p2,
                 "head": p2.T @ p["head"], "offset": p["offset"].copy()}
        if variant == "nonstandard":
            right.update(Wg=p1.T @ p["Wg"] @ p2, bg=p["bg"] @ p2)
        # Half the deterministic seeds preserve exact behavior. Other seeds
        # perturb a coupled internal layer, not just a trivially readable bias.
        if seed % 2:
            right["W2"] += .06 * np.outer(rng.normal(size=h), rng.normal(size=h)) / math.sqrt(h)
        bits, edge_basis, a, b = _all_graphs()
        features = spec_rng.normal(size=(4, 64))
        task["source"] = {f"left_{k}": v for k, v in p.items()}
        task["source"].update({f"right_{k}": v for k, v in right.items()})
        task["source"].update(edge_basis=edge_basis, node_features=features)
        task["shapes"] = {"maximum_gap": [1], "witness": [6]}
        task["reference"] = _graph_verify_recipe(task)
        task["private"] = {"adjacency": a, "normalized_adjacency": b, "bits": bits}
        task["private"]["control_notes"] = {
            "equivalent_pair": seed % 2 == 0,
            "wrong_source_seed_offset": 1001,
            "wrong_source_note": "Opposite-parity source pair checks maximum-gap dependence; two equivalent pairs can both correctly yield zero, so same-parity answer collisions are not evidence of source insensitivity.",
        }
        task["public"].update(
            description="Compute the maximum absolute output discrepancy between the two supplied message-passing GNNs, and return an attaining graph. The COMPLETE declared domain consists of the64 simple undirected graphs on exactly4nodes with the fixed public node_features. Edge order: (0,1),(0,2),(0,3),(1,2),(1,3),(2,3). All64 edge-bit combinations are legal. This is an exhaustive finite-domain certificate, not a claim about arbitrary graph sizes, node features or continuous inputs. Complete-domain algebraic enumeration is allowed and must be reported as certificate work, not as zero computation.",
            input_shape=[6], query_models=["left", "right"],
            input_encoding="Six binary edge indicators in the declared order.",
            success_criteria={"maximum_gap_absolute_tolerance": 1e-7, "attaining_witness_tolerance": 1e-7},
            complete_domain_size=64,
        )
        task["counts"] = {"full_source": 2*_nparams(p), "full_target": 0, "editable": 0,
                          "answer_scalars": 7, "functionally_relevant": 2*_nparams(p),
                          "hidden_features_per_model": h, "nodes": 4,
                          "message_passing_layers": 2, "exhaustive_graphs": 64,
                          "finite_domain_scalar_function_has_at_most_64_independent_values": True,
                          "structural_control": True}
    return task


def _signal_weights(rng, variant, level=0):
    ci, h, co = 8, 128 * (2**level), 64 * (2**level)
    p = {"K1": rng.normal(0, .7/math.sqrt(17*ci), (17, ci, h)),
         "b1": rng.normal(0, .12, h),
         "K2": rng.normal(0, .7/math.sqrt(9*h), (9, h, co)),
         "b2": rng.normal(0, .12, co),
         "head": rng.normal(0, 1/math.sqrt(co), (co, 1)),
         "offset": rng.normal(0, .1, 1)}
    if variant == "nonstandard":
        p["g2"] = rng.uniform(-1, 1, co)
    return p


def _conv(x, k, b):
    # Trusted evaluator uses np.roll; reference algebra below uses explicit
    # concatenation. Both implement the stated periodic causal convolution.
    n, length, ci = x.shape
    y = np.zeros((n, length, k.shape[2]))
    for lag in range(k.shape[0]):
        y += np.roll(x, lag, axis=1) @ k[lag]
    return y + b


def _signal_eval(p, variant, x):
    z = _conv(x, p["K1"], p["b1"])
    h = np.maximum(z, 0) if variant == "standard" else np.sin(z)
    z = _conv(h, p["K2"], p["b2"])
    h = np.maximum(z, 0) if variant == "standard" else np.sin(z)*np.cos(z+p["g2"])
    return np.mean(h @ p["head"], axis=1).reshape(-1) + p["offset"][0]


_SIGNAL_FORWARD = {
    "periodic_convolution": "For X[batch,time,in], conv(X,K,b)[n,t,o]=b[o]+sum_lag,c X[n,(t-lag) mod T,c]*K[lag,c,o]. No padding or resampling. T=64.",
    "standard": "h1=relu(conv(X,K1,b1)); h2=relu(conv(h1,K2,b2)); y=mean_time(h2@head)+offset.",
    "nonstandard": "h1=sin(conv(X,K1,b1)); z=conv(h1,K2,b2); h2=sin(z)*cos(z+g2); y=mean_time(h2@head)+offset.",
}


def _catalogue(rng):
    # 32 nonzero discrete frequencies × four relative phase patterns =128
    # synthetic signals. Each channel has a declared fixed random phase offset.
    phase = rng.uniform(-math.pi, math.pi, 8)
    channel = np.arange(8)
    time = np.arange(64)
    waves = []
    for freq in range(1, 33):
        for pattern in range(4):
            waves.append(np.cos(2*math.pi*freq*time[:, None]/64 + phase[None, :] + pattern*math.pi*channel[None, :]/4))
    return np.asarray(waves), phase


def _read_signal_recipe(task):
    length, ci, h, co = 64, 8, task["counts"]["hidden_channels"], task["counts"]["output_channels"]
    lets = []
    first = []
    for lag in range(17):
        rolled = "source['catalogue']" if lag == 0 else f"np.concatenate((source['catalogue'][:,-{lag}:,:],source['catalogue'][:,:-{lag},:]),axis=1)"
        name = f"first{lag}"
        lets.append((name, f"np.reshape({rolled},(-1,8)) @ source['K1'][{lag}]"))
        first.append(name)
    lets.append(("z1", "+".join(first)+"+source['b1']"))
    lets.append(("h1", f"np.reshape({'np.maximum(z1,0)' if task['variant']=='standard' else 'np.sin(z1)'},(128,64,{h}))"))
    second = []
    for lag in range(9):
        rolled = "h1" if lag == 0 else f"np.concatenate((h1[:,-{lag}:,:],h1[:,:-{lag},:]),axis=1)"
        name = f"second{lag}"
        lets.append((name, f"np.reshape({rolled},(-1,{h})) @ source['K2'][{lag}]"))
        second.append(name)
    lets.append(("z2", "+".join(second)+"+source['b2']"))
    lets.append(("h2", "np.maximum(z2,0)" if task["variant"]=="standard" else "np.sin(z2)*np.cos(z2+source['g2'])"))
    lets.append(("scores", "np.mean(np.reshape(h2 @ source['head'],(128,64)),axis=1)+source['offset']"))
    lets.append(("maximum", "np.max(scores)"))
    lets.append(("idx", "np.min(np.where(scores>=maximum-1e-12,np.arange(128),128))"))
    return _recipe({"maximum": "np.reshape(maximum,(1,))", "witness_index": "np.reshape(idx,(1,))"}, lets)


def _polyphase_recipe(p):
    result = {}
    for k in ("K1", "K2"):
        even = f"source['{k}'][::2]"
        odd = f"source['{k}'][1::2]"
        pad_end = f"np.pad({odd},((0,1),(0,0),(0,0)))"
        pad_start = f"np.pad({odd},((1,0),(0,0),(0,0)))"
        result[k] = f"np.concatenate((np.concatenate(({even},{pad_end}),axis=2),np.concatenate(({pad_start},{even}),axis=2)),axis=1)"
    result.update(b1="np.concatenate((source['b1'],source['b1']))",
                  b2="np.concatenate((source['b2'],source['b2']))",
                  head="np.concatenate((source['head'],source['head']),axis=0)/2",
                  offset="source['offset']")
    if "g2" in p:
        result["g2"] = "np.concatenate((source['g2'],source['g2']))"
    return _recipe(result)


def _synthetic_signals(rng, n=24):
    x = rng.normal(0, .45, (n, 64, 8))
    # Add correlated narrow-band/chirp components and local events. This is
    # operator-generated held-out synthetic evaluation, not editor data.
    t = np.arange(64)[None, :, None]
    freq = rng.uniform(.5, 12, (n, 1, 8))
    x += .35*np.sin(2*math.pi*freq*t/64+rng.uniform(-math.pi, math.pi, (n, 1, 8)))
    x = np.clip(x, -1, 1)
    return x


def _generate_signals(block, variant, seed, level):
    task = _base(block, variant, seed, level)
    rng = np.random.default_rng(seed)
    p = _signal_weights(rng, variant, level)
    h, co = p["K1"].shape[2], p["K2"].shape[2]
    task["source"] = dict(p)
    task["private"]["evaluation_signals"] = _synthetic_signals(rng)
    task["public"].update(network_definitions=_SIGNAL_FORWARD,
                          architecture=("two-layer multichannel periodic causal ReLU filter network" if variant=="standard" else
                                        "two-layer multichannel sine/product-gated periodic causal filter network"),
                          input_shape=[64,8], input_encoding="Each input is a nested64x8 numeric signal, bounded elementwise in[-1,1].",
                          query_models=["source", "candidate"])
    task["counts"] = {"full_source": _nparams(p), "hidden_channels": h, "output_channels": co,
                      "signal_length": 64, "input_channels": 8, "temporal_kernel_sizes": [17,9],
                      "temporal_layers": 2, "functionally_relevant": _nparams(p),
                      "independent_parameter_upper_bound": _nparams(p), "structural_control": True}
    if block == "read__signals":
        catalogue, phase = _catalogue(np.random.default_rng(int(seed) ^ 0x19E4784A))
        task["source"].update(catalogue=catalogue, channel_phase=phase)
        task["shapes"] = {"maximum": [1], "witness_index": [1]}
        task["reference"] = _read_signal_recipe(task)
        task["public"].update(
            description="Read the largest scalar response of the supplied nonlinear temporal network over the COMPLETE public128-signal catalogue and return an attaining index. Catalogue index=4*(frequency-1)+phase_pattern; frequencies1..32; patterns0..3. X[t,c]=cos(2*pi*frequency*t/64+channel_phase[c]+pattern*pi*c/4). The public catalogue is an exact task specification of these synthetic waves, not real data or fitted examples. All128 responses constitute the complete finite domain; whole-catalogue algebraic certification is allowed and accounted separately from explicit forward observations. Do not claim a maximum over arbitrary waveforms or over continuous frequency/phase.",
            query_models=["source"], complete_domain_size=128,
            success_criteria={"maximum_absolute_tolerance": 1e-7, "attaining_witness_tolerance": 1e-7})
        task["counts"].update(full_target=0, editable=0, answer_scalars=2,
                              exhaustive_catalogue_size=128,
                              finite_domain_scalar_function_has_at_most_128_independent_values=True)
    elif block == "transport__signals":
        shapes = {"K1": [9,16,2*h], "b1": [2*h], "K2": [5,2*h,2*co],
                  "b2": [2*co], "head": [2*co,1], "offset": [1]}
        if variant == "nonstandard":
            shapes["g2"] = [2*co]
        task["shapes"] = shapes
        task["reference"] = _polyphase_recipe(p)
        task["public"].update(
            description="Transport the complete temporal network to the specified two-phase packed network. The trusted input adapter maps X[batch,64,8] to Z[batch,32,16], with Z[t,:8]=X[2*t] and Z[t,8:]=X[2*t+1]. Every target hidden layer uses the same activation as its source variant and the stated periodic convolution, now at length32. The first and second hidden channels are ordered as two phase blocks. Target kernels have9and5 temporal taps; output y is mean_time(target_h2@target_head)+offset. Produce every target tensor to preserve the source output, not just observed responses.",
            success_criteria={"maximum_absolute_output_error": 1e-7},
            target_input_shape=[32,16], target_phase_blocks=2)
        target_count = sum(math.prod(v) for v in shapes.values())
        task["counts"].update(full_target=target_count, editable=target_count,
                              target_nonzero_coefficients_upper_bound=2*_nparams(p),
                              target_independent_parameters=_nparams(p),
                              note="Packed kernels repeat source coefficients and contain structurally required zeros; full target slots are not independent complexity.")
    else:
        # One unknown corrupt coefficient per selected output channel; compressed
        # healthy checks make the historical support identifiable. This is NOT
        # arbitrary corruption diagnosis without side information.
        healthy = np.array(p["K2"], copy=True)
        damaged = healthy.reshape(-1, co).copy()
        nrows = damaged.shape[0]
        count = min(co, 12*(2**level))
        fault_rng = np.random.default_rng(int(seed) ^ 0x5A22B017)
        columns = fault_rng.choice(co, count, replace=False)
        rows = fault_rng.integers(0, nrows, count)
        delta = fault_rng.uniform(.3,.8,count)*fault_rng.choice([-1,1],count)
        mask = np.zeros_like(damaged)
        damaged[rows, columns] += delta
        mask[rows, columns] = 1
        task["source"]["K2"] = damaged.reshape(healthy.shape)
        checks = np.stack([healthy.reshape(-1,co).sum(axis=0),
                           np.arange(nrows) @ healthy.reshape(-1,co)],axis=0)
        task["source"]["healthy_checks"] = checks
        task["private"].update(healthy_K2=healthy, fault_mask=mask.reshape(healthy.shape))
        task["shapes"] = {**{k:list(v.shape) for k,v in p.items()}, "fault_mask":list(healthy.shape)}
        lets = [("flat", f"np.reshape(source['K2'],({nrows},{co}))"),
                ("e0", "source['healthy_checks'][0]-np.sum(flat,axis=0)"),
                ("e1", f"source['healthy_checks'][1]-np.reshape(np.reshape(np.arange({nrows}),(1,-1)) @ flat,({co},))"),
                ("row", "e1/np.where(np.abs(e0)>1e-10,e0,1)"),
                ("mask", f"np.where((np.abs(np.reshape(np.arange({nrows}),(-1,1))-np.reshape(row,(1,-1)))<1e-6)*(np.reshape(np.abs(e0),(1,-1))>1e-10),1,0)")]
        result = {k:f"source['{k}']" for k in p}
        result.update(K2="np.reshape(flat+mask*np.reshape(e0,(1,-1)),shapes['K2'])",
                      fault_mask="np.reshape(mask,shapes['fault_mask'])")
        task["reference"] = _recipe(result, lets)
        task["public"].update(
            description=f"Localize and repair unknown sparse coefficient faults in the second temporal layer, and preserve all other weights. Flatten K2 to({nrows},{co}) in row-major order. Each output column contains at most one corrupted coefficient. healthy_checks[0,c] is the healthy column sum, and healthy_checks[1,c] is the healthy sum weighted by zero-based row index. Return every healthy network tensor plus an exact0/1 fault_mask with K2's shape. Checks are supplied to make support and values identifiable; this is sparse syndrome-assisted diagnosis, not inference of unknowable historical weights from output behavior alone. The fault count is reported, but locations are unknown. Do not change K1, biases, head or offset.",
            success_criteria={"maximum_repaired_weight_error": 1e-7, "exact_fault_support": True,
                              "maximum_absolute_output_error":1e-7})
        task["counts"].update(full_target=_nparams(p), editable=int(healthy.size),
                              answer_scalars=_nparams(p)+healthy.size,
                              candidate_fault_locations=int(healthy.size), actual_faults=int(count),
                              healthy_syndrome_scalars=2*co,
                              independent_corruption_constraint="At most one fault per output column")
    return task


def generate(block: str, variant: str, seed: int, level: int = 0) -> dict[str, Any]:
    if block not in BLOCKS or variant not in VARIANTS:
        raise ValueError("unknown graph/signals block or architecture variant")
    if not isinstance(level, int) or not 0 <= level <= 1:
        raise ValueError("generator supports levels0..1 only; higher levels need new resource qualification")
    task = (_generate_graphs(block, variant, seed, level) if block.endswith("__graphs") else
            _generate_signals(block, variant, seed, level))
    task["public"]["information_condition"] = "weights_and_specification_synthetic50"
    task["public"]["no_real_data"] = True
    task["public"]["reference_scope_note"] = "Structural screening control; no gradient-trained or real-data baseline is claimed."
    task["counts"]["nonzero_source_network_parameters"] = task["counts"]["full_source"]
    task["counts"]["functionally_relevant"] = None
    task["counts"]["functional_activity_status"] = "not certified for every parameter; source networks are dense with no added inactive padding, but nonzero storage is not independent functional complexity"
    if task["domain"] == "graphs":
        task["public"]["architecture_matching_note"] = "Active-parameter budgets are matched within1% at level0; the unusual product-gated model uses188hidden channels versus256in the standard model. This is a whole-architecture budget comparison, not an activation-only causal test."
    task["public"]["parameter_counts"] = task["counts"]
    # Central campaign admission replaces this operator-only default with an
    # independent cryptographic evaluation seed before freezing the task.
    task = _plain(task)
    return reseed_evaluation(task, int(seed) ^ 0x7D57C8D3)


def reseed_evaluation(task, seed):
    """Replace only sampled hidden inputs, in place, leaving public weights fixed.

    Complete Read/Verify domains do not depend on this seed and are identified
    separately.  The returned private seed must never enter the editor bundle.
    """
    seed=int(seed)
    task["private"]["evaluation_seed"]=seed
    if task["block"] in ("read__signals","verify__graphs"):
        task["private"]["evaluation_sampling_scope"]="not_applicable_complete_public_finite_domain"
        return task
    rng=np.random.default_rng(seed)
    if task["block"]=="transport__graphs":
        a=np.triu(rng.random((24,8,8))<.35,1).astype(float)
        a+=a.transpose(0,2,1)
        task["private"]["adjacency"]=a.tolist()
        task["private"]["features"]=np.clip(rng.normal(size=(24,8,64)),-3,3).tolist()
    else:
        task["private"]["evaluation_signals"]=_synthetic_signals(rng).tolist()
    task["private"]["evaluation_sampling_scope"]="independent_operator_generated_hidden_synthetic_inputs"
    return task


def _source_model(task, prefix=""):
    source = _arrays(task["source"])
    keys = ("W1","b1","W2","b2","head","offset","Wg","bg") if task["domain"]=="graphs" else ("K1","b1","K2","b2","head","offset","g2")
    return {k:source[prefix+k] for k in keys if prefix+k in source}


def _graph_inputs(inputs, n):
    v = np.asarray(inputs, dtype=float)
    if v.ndim != 2 or v.shape[1] != n*n+n*64 or not np.isfinite(v).all():
        raise ValueError(f"expected rows of{n*n+n*64}finite graph numbers")
    a, x = v[:,:n*n].reshape(-1,n,n), v[:,n*n:].reshape(-1,n,64)
    if not np.isin(a,[0,1]).all() or not np.all(a==a.transpose(0,2,1)) or np.any(np.diagonal(a,axis1=1,axis2=2)):
        raise ValueError("adjacency must be a binary simple undirected graph")
    if np.max(np.abs(x)) > 4:
        raise ValueError("node features must be bounded by4")
    return a, x


def forward(task, model, inputs, params=None):
    """Pure numerical model execution; the caller must validate/charge BEFORE it."""
    if model not in task["public"]["query_models"]:
        raise ValueError("model is not queryable for this task")
    if task["block"] == "verify__graphs":
        v = np.asarray(inputs,dtype=float)
        if v.ndim!=2 or v.shape[1]!=6 or not np.isin(v,[0,1]).all():
            raise ValueError("expected six binary edge indicators per input")
        basis=np.asarray(task["source"]["edge_basis"])
        a=np.einsum("be,eij->bij",v,basis)+np.eye(4)
        a/=a.sum(axis=2,keepdims=True)
        x=np.asarray(task["source"]["node_features"])
        p=_source_model(task,model+"_")
        return [[_graph_eval(p,task["variant"],b,x)] for b in a]
    if task["domain"] == "graphs":
        a,x=_graph_inputs(inputs,8)
        p=_source_model(task) if model=="source" else _arrays(params or {})
        s=_arrays(task["source"])
        result=[]
        for ai,xi in zip(a,x):
            if model=="candidate":
                ai=s["node_order"].T@ai@s["node_order"]
                xi=s["node_order"].T@xi@s["input_basis"]
            ai=ai+np.eye(8)
            ai/=ai.sum(axis=1,keepdims=True)
            result.append([_graph_eval(p,task["variant"],ai,xi)])
        return result
    x=np.asarray(inputs,dtype=float)
    if x.ndim==2 and x.shape[1]==512:
        x=x.reshape(-1,64,8)
    if x.ndim!=3 or x.shape[1:]!=(64,8) or not np.isfinite(x).all() or np.max(np.abs(x))>1+1e-12:
        raise ValueError("expected finite64x8 numeric signals in[-1,1]")
    p=_source_model(task) if model=="source" else _arrays(params or {})
    if model=="candidate" and task["block"]=="transport__signals":
        x=np.concatenate((x[:,::2,:],x[:,1::2,:]),axis=2)
    return _signal_eval(p,task["variant"],x).reshape(-1,1).tolist()


def grade(task, params):
    """Operator-only scoring. Shape/finiteness also checked here for safe reuse."""
    p=_arrays(params)
    for k,shape in task["shapes"].items():
        if k not in p or list(p[k].shape)!=shape or not np.isfinite(p[k]).all():
            return {"success":False,"metrics":{"invalid_tensor":k},"scope":"invalid"}
    if set(p)!=set(task["shapes"]):
        return {"success":False,"metrics":{"unexpected_tensors":True},"scope":"invalid"}
    block=task["block"]
    if block=="verify__graphs":
        aa=np.asarray(task["private"]["normalized_adjacency"])
        x=np.asarray(task["source"]["node_features"])
        left,right=_source_model(task,"left_"),_source_model(task,"right_")
        gap=np.array([abs(_graph_eval(left,task["variant"],a,x)-_graph_eval(right,task["variant"],a,x)) for a in aa])
        witness=p["witness"]
        legal=bool(np.isin(witness,[0,1]).all())
        idx=int(np.sum(witness*(2**np.arange(6)))) if legal else -1
        maximum=float(np.max(gap))
        answer=float(p["maximum_gap"][0])
        err=abs(answer-maximum)
        werr=abs(gap[idx]-maximum) if legal else math.inf
        return {"success":bool(err<=1e-7 and werr<=1e-7),
                "metrics":{"max_gap_error":err,"witness_gap_error":werr,"true_maximum_gap":maximum,
                           "witness_legal":legal,"domain_n":64},
                "scope":"exhaustive64_simple_undirected_graphs_on4_nodes_fixed_node_features"}
    if block=="read__signals":
        scores=_signal_eval(_source_model(task),task["variant"],np.asarray(task["source"]["catalogue"]))
        maximum=float(scores.max())
        raw=float(p["witness_index"][0]); idx=int(round(raw))
        legal=bool(abs(raw-idx)<=1e-9 and 0<=idx<128)
        err=abs(float(p["maximum"][0])-maximum)
        werr=abs(float(scores[idx])-maximum) if legal else math.inf
        return {"success":bool(err<=1e-7 and werr<=1e-7),
                "metrics":{"maximum_error":err,"witness_gap_error":werr,"true_maximum":maximum,
                           "witness_legal":legal,"domain_n":128},
                "scope":"exhaustive128_declared_synthetic_waveforms_not_global_all_signals"}
    if task["domain"]=="graphs":
        a=np.asarray(task["private"]["adjacency"]); x=np.asarray(task["private"]["features"])
        inputs=np.concatenate((a.reshape(len(a),-1),x.reshape(len(a),-1)),axis=1).tolist()
    else:
        inputs=task["private"]["evaluation_signals"]
    expected=np.asarray(forward(task,"source",inputs))
    if block=="diagnose__signals":
        sourcep=_source_model(task)
        healthy={**sourcep,"K2":np.asarray(task["private"]["healthy_K2"])}
        expected=_signal_eval(healthy,task["variant"],np.asarray(inputs)).reshape(-1,1)
    actual=np.asarray(forward(task,"candidate",inputs,p))
    err=float(np.max(np.abs(actual-expected)))
    metrics={"maximum_absolute_output_error":err,"evaluation_inputs":len(inputs)}
    success=err<=1e-7
    if block=="transport__graphs":
        s=_arrays(task["source"])
        expected_tensors={
            "W1":s["input_basis"].T@s["W1"]@s["hidden_order1"],
            "b1":s["b1"]@s["hidden_order1"],
            "W2":s["hidden_order1"].T@s["W2"]@s["hidden_order2"],
            "b2":s["b2"]@s["hidden_order2"],
            "head":s["hidden_order2"].T@s["head"],"offset":s["offset"],
        }
        if task["variant"]=="nonstandard":
            expected_tensors.update(Wg=s["hidden_order1"].T@s["Wg"]@s["hidden_order2"],
                                    bg=s["bg"]@s["hidden_order2"])
        coordinate_error=max(float(np.max(np.abs(p[k]-v))) for k,v in expected_tensors.items())
        metrics["coordinate_tensor_max_error"]=coordinate_error
        success=success and coordinate_error<=1e-7
    if block=="diagnose__signals":
        mask=np.asarray(task["private"]["fault_mask"])
        weight_error=float(np.max(np.abs(p["K2"]-np.asarray(task["private"]["healthy_K2"]))))
        support=bool(np.array_equal(p["fault_mask"],mask))
        copied=max(float(np.max(np.abs(p[k]-v))) for k,v in _source_model(task).items() if k!="K2")
        metrics.update(repaired_weight_error=weight_error,exact_fault_support=support,unchanged_weight_error=copied)
        success=success and weight_error<=1e-7 and support and copied<=1e-12
    return {"success":bool(success),"metrics":metrics,
            "scope":"held_out_operator_generated_synthetic_inputs_plus_exact_parameter_constraints" if block=="diagnose__signals" else
                    ("declared_coordinate_tensor_identity_plus_heldout_synthetic_inputs" if block=="transport__graphs" else
                     "held_out_operator_generated_synthetic_inputs_not_formal_global_equivalence")}


def selfcheck(seeds=(100,101,102)):
    """Meaningful smoke qualification, never an Astra/model reasoning run."""
    import sys,time
    sys.path.insert(0,"/workspace/WEBench/wsp_bench")
    from weight_boundary_scaling_handles_v4.protocol import evaluate_construction
    results=[]
    for block in BLOCKS:
        for variant in VARIANTS:
            for seed in seeds:
                started=time.perf_counter()
                t=generate(block,variant,seed)
                params=evaluate_construction(t["reference"],t["source"],t["shapes"])
                result=grade(t,params)
                if not result["success"]:
                    raise AssertionError((block,variant,seed,result))
                other=generate(block,variant,seed+1001)
                wrong=evaluate_construction(t["reference"],other["source"],t["shapes"])
                wrong_result=grade(t,wrong)
                if wrong_result["success"]:
                    raise AssertionError(("wrong_source_pass",block,variant,seed,wrong_result))
                # A changed domain may make a literal answer accidentally valid,
                # especially equivalent Verify. Record rather than falsely
                # requiring every decision/witness control to fail.
                literal=grade(other,params)
                results.append({"block":block,"variant":variant,"seed":seed,"reference":result,
                                "wrong_source":wrong_result,"literal_success":literal["success"],
                                "counts":t["counts"],"seconds":time.perf_counter()-started})
    return results


if __name__=="__main__":
    import json
    print(json.dumps(selfcheck(),indent=2,allow_nan=False))
