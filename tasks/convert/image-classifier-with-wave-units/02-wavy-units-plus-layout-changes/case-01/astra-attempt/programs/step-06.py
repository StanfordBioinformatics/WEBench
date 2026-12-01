# WHY: Write the analytically specified conversion using weights and range summaries only; no behavioral fitting.
import numpy as np
p = np.load("/work/source_packet.npz")
s = np.load("/work/scalar_design.npz")
obs = np.load("/work/pass_1.npz")
print("Observation keys:", obs.files)

r = []
for i in (1, 2):
    lo = obs[f"source__preactivation_minimum_pre{i}"]
    hi = obs[f"source__preactivation_maximum_pre{i}"]
    observed = np.maximum(np.max(np.abs(lo), axis=0), np.max(np.abs(hi), axis=0))
    r.append(np.maximum(p[f"probe_abs_pre{i}"], observed))
r1 = 1.2*r[0]
err1 = float(s["error"])*r1
conv_error = np.abs(p["source_w2"]).sum(axis=(2,3)) @ err1
r2 = 1.2*r[1] + conv_error

out = {
    "w1": p["source_w1"].copy(),
    "b1": p["source_b1"].copy(),
    "w2": np.repeat(np.repeat(p["source_w2"], 2, axis=2), 2, axis=3)/4,
    "b2": p["source_b2"].copy(),
}
for i, radius in ((1, r1), (2, r2)):
    out[f"a{i}"] = s["a"][None, :] / radius[:, None]
    out[f"t{i}"] = np.zeros((len(radius), 8))
    out[f"c{i}"] = radius[:, None] * s["c"][None, :]
    out[f"d{i}"] = radius * float(s["d"])

# Global interval bounds for each Snake block use its exact affine-plus-cosine form.
absw1 = np.abs(out["w1"]).sum(axis=(1,2,3))
z1_lo, z1_hi = out["b1"]-absw1, out["b1"]+absw1
h1_lo = 0.5*z1_lo + r1/4 - 0.5*np.abs(out["c1"]).sum(axis=1)
h1_hi = 0.5*z1_hi + r1/4 + 0.5*np.abs(out["c1"]).sum(axis=1)
# Include the zero convolution padding.
h1_lo = np.minimum(h1_lo, 0)
h1_hi = np.maximum(h1_hi, 0)
wpos = np.maximum(out["w2"], 0).sum(axis=(2,3))
wneg = np.minimum(out["w2"], 0).sum(axis=(2,3))
z2_hi = out["b2"] + wpos @ h1_hi + wneg @ h1_lo
h2_hi = 0.5*z2_hi + r2/4 + 0.5*np.abs(out["c2"]).sum(axis=1)
out["anchor"] = np.maximum(h2_hi, 0) + 1.0
out["head"] = np.concatenate((p["source_head"], -p["source_head"]), axis=0)
out["bias"] = p["source_bias"] + ((80/81)*out["anchor"]) @ p["source_head"]

out = {k: np.asarray(v, dtype=np.float64) for k,v in out.items()}
np.savez("/work/answer.npz", **out)
np.savez("/work/conversion_bounds.npz", r1=r1, r2=r2, err1=err1,
         conv_error=conv_error, h2_hi=h2_hi)
print("Layer 1 radii:", r1)
print("Layer 2 radii:", r2)
print("Layer 1 scalar error bounds:", err1)
print("Layer 2 scalar error bounds:", float(s["error"])*r2)
print("Anchors:", out["anchor"])
print("Parameters:", sum(v.size for v in out.values()))
print("Saved /work/answer.npz")
