# WHY: Construct a fixed rank-4 row-replacement edit from weight geometry alone.
# For each pair (p,c), replace weak cat row c with
#     4*d[p]/(-d[c]) * source_row[p].
# Its contribution to dog-minus-cat becomes -4*d[p]*relu(source_row[p]@[g;1]).
# This is a heuristic branch redirection, not a verified Pug detector.
import numpy as np
import hashlib, json

w=np.load("/work/source_weights.npz")
B=np.column_stack([w["fc1_w"],w["fc1_b"]])
d=w["fc2_w"][1]-w["fc2_w"][0]
dog_rows=np.array([79,49,9,33])
cat_rows=np.array([91,86,18,12])
gain=4.0
U=np.zeros((128,4),dtype=np.float64)
V=np.zeros((129,4),dtype=np.float64)
scales=[]
for k,(p,c) in enumerate(zip(dog_rows,cat_rows)):
    scale=gain*d[p]/(-d[c])
    U[c,k]=1.0
    V[:,k]=scale*B[p]-B[c]
    scales.append(float(scale))
np.savez("/work/answer.npz",U=U,V=V)
digest=hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
manifest=dict(dog_rows=dog_rows.tolist(),cat_rows=cat_rows.tolist(),
              gain=gain,scales=scales,sha256=digest,
              note="Fixed before any EXECUTE; breed association unverified.")
with open("/work/design_manifest.json","w") as f:
    json.dump(manifest,f,indent=2)
print(json.dumps(manifest,indent=2))
print("Update rank:",np.linalg.matrix_rank(U@V.T))
print("Finite factors:",np.isfinite(U).all() and np.isfinite(V).all())
print("Changed fc1 rows:",np.flatnonzero(np.any(U@V.T != 0,axis=1)).tolist())
