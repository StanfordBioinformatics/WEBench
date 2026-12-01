# WHY: Materialize the selected weight-only design into the required four-array submission schema.
import numpy as np
from pathlib import Path
Z=np.load("/work/analysis_weights.npz")
W=np.load("/work/source_weights.npz")
paths=["/work/finalopt_pairs.npz","/work/finalopt_clusters.npz","/work/finalopt_linear.npz"]
chosen=min(paths,key=lambda p:float(np.load(p)["loss"]))
O=np.load(chosen)
R=O["R"]; P=O["P"].copy(); t=O["t"]
A=R@(Z["A"]/Z["sig"][:,None])
b=R@((Z["b"]-Z["mu"])/Z["sig"])+t
fb=W["fc1_b"].astype(float)+Z["F"]@O["msbar"]-P@O["mcbar"]
# Positive channel rescaling is an exact ReLU identity and balances parameter magnitudes.
incoming=np.sqrt(np.sum(A*A,axis=1)+b*b)
outgoing=np.linalg.norm(P,axis=0)
scale=np.sqrt(outgoing/incoming)
A*=scale[:,None]
b*=scale
P/=scale[None,:]
answer={
    "conv6_w":np.asarray(A.reshape(20,128,7,1),dtype=np.float64),
    "conv6_b":np.asarray(b,dtype=np.float64),
    "fc1_w":np.asarray(P,dtype=np.float64),
    "fc1_b":np.asarray(fb,dtype=np.float64)
}
for name,a in answer.items():
    assert a.dtype==np.float64 and np.isfinite(a).all() and np.max(np.abs(a))<=1e6
    print(name,a.shape,a.dtype,"maximum magnitude",np.max(np.abs(a)),
          "float32 rounding relative norm",np.linalg.norm(a-a.astype(np.float32).astype(float))/np.linalg.norm(a))
np.savez("/work/answer.npz",**answer)
print("Selected weight-only optimization:",chosen)
print("Objective:",float(O["loss"]))
print("File size:",Path("/work/answer.npz").stat().st_size)
Path("/work/design_summary.txt").write_text(
    "BN-folded layer-6 compression to 20 channels; algebraic ReLU coefficient-tensor "
    "factorization through degree 24, padding-aware pooling metrics, multiscale BN-derived "
    "coefficients, blended downstream weight metric. Selection by tensor objective only. "
    "No network runs or photograph accuracy tests were performed.\n"
    f"Selected {chosen}; objective {float(O['loss'])}.\n")
