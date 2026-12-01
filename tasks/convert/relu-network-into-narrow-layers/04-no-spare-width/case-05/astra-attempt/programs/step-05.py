# WHY: Summarize existing EXECUTE results and prepare corner and hyperplane-witness tests.
# LP feasibility over the full box is domain analysis; no network is run here.
import numpy as np
from scipy.optimize import linprog
from pathlib import Path
import hashlib
S=np.load("/work/source_weights.npz")
P=np.load("/work/pass_1.npz")
print("Pass 1 saved arrays:",[(k,P[k].shape) for k in P.files])
if "source__outputs" in P.files and "answer__outputs" in P.files:
    e=abs(P["source__outputs"]-P["answer__outputs"])
    print("Pass 1 max absolute error:",np.max(e))
    print("Pass 1 max normalized error:",np.max(e/np.maximum(1,abs(P["source__outputs"]))))
corners=np.load("/work/corners.npy")
for i in range(4):
    np.save(f"/work/corners_{i+1}.npy",corners[8*i:8*i+8])
witnesses=[]
for row in [0,1,2,3,7,6,12]:
    result=linprog(np.zeros(5),
        A_eq=S["src_W1"][[row]],b_eq=-S["src_b1"][[row]],
        bounds=list(zip(S["box_lo"],S["box_hi"])),method="highs")
    assert result.success
    witnesses.append(result.x)
    print("First-layer hyperplane",row,"LP residual",result.eqlin.residual.tolist())
center=(S["box_lo"]+S["box_hi"])/2
witnesses.append((1-2.0**-25)*witnesses[-1]+2.0**-25*center)
np.save("/work/kink_witnesses.npy",np.array(witnesses))
digest=hashlib.sha256(Path("/work/answer.npz").read_bytes()).hexdigest()
Path("/work/candidate_sha256.txt").write_text(digest+"\n")
print("Unchanged candidate SHA256:",digest)
