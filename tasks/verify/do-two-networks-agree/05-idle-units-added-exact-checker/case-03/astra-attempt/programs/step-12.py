# WHY: Save the EXECUTE-verified witness and bound floating-point roundoff
# uniformly over the whole box using weight norms only. No forward evaluation.
import numpy as np
from fractions import Fraction as F

x=np.load("/work/gate_points.npy")[0].astype(np.float64)
assert x.shape==(16,) and np.all(np.isfinite(x)) and np.all(np.abs(x)<=1)
answer=dict(verdict=np.array([0.],dtype=np.float64),x=x)
for n in ("a","b"):
    answer[n+"_kind"]=np.zeros((3,256),dtype=np.float64)
    answer[n+"_group"]=np.zeros((3,256),dtype=np.float64)
    answer[n+"_scale"]=np.ones((3,256),dtype=np.float64)
np.savez("/work/answer.npz",**answer)

# Exact rational arithmetic for full-box magnitude and roundoff bounds.
# gamma_(2n+2) bounds the rounding in a length-n dot product plus bias.
errors={}
eta=F(1,1<<1074)
for name in "AB":
    M,E=F(1),F(0)
    for l in range(1,5):
        mat=W[f"{name}_W{l}"]
        bias=W[f"{name}_b{l}"]
        S=max(sum((abs(F(float(v))) for v in row),F(0)) for row in mat)
        b=max(abs(F(float(v))) for v in bias)
        k=2*mat.shape[1]+2
        gamma=F(k,(1<<53)-k)
        E=S*E+gamma*(S*(M+E)+b)+k*(1+gamma)*eta
        M=S*M+b
        print(name,"layer",l,"uniform magnitude bound",float(M),
              "roundoff bound",float(E))
    errors[name]=E

# These are the outputs returned by EXECUTE pass 3, input 0.
observed_a=F(-370.3416610818841)
observed_b=F(-372.57140434942403)
observed_gap=abs(observed_a-observed_b)
lower=observed_gap-errors["A"]-errors["B"]
print("Observed gap:",float(observed_gap))
print("Conservative lower bound on exact gap:",float(lower))
assert lower>1
print("Submitted x:",x.tolist())
print("Saved /work/answer.npz, verdict D.")
open("/work/witness_summary.txt","w").write(
    f"EXECUTE pass 3, input 0\nObserved gap {float(observed_gap)}\n"
    f"Conservative exact-gap lower bound {float(lower)}\n")
