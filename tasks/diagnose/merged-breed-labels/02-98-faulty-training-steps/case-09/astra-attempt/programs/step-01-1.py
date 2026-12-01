# WHY: Inspect output-head weight statistics without running the network.
import numpy as np
print("W type:", type(W))
print("Keys:", list(W.keys()))
v = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
names = ["Birman","Bombay","British Shorthair","Chihuahua","Miniature Pinscher","Persian","Pomeranian","Ragdoll","Russian Blue","Shiba Inu","Siamese","Sphynx"]
for i, name in enumerate(names):
    r = v[i]
    print(f"{i:2d} {name:20s} bias={b[i]: .6f} mean={r.mean(): .6f} std={r.std():.6f} norm={np.linalg.norm(r):.6f} pos={(r>0).sum():3d} min={r.min(): .6f} max={r.max(): .6f}")
print("fc1 bias summary:", np.min(W["fc1_b"]), np.mean(W["fc1_b"]), np.max(W["fc1_b"]))
