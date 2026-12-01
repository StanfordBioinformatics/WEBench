# WHY: Save an EXECUTE-tested counterexample and bound floating-point error globally from weights, without forward evaluation.
import numpy as np
from fractions import Fraction
from pathlib import Path

P=np.load("/work/pass_4.npz")
print("Pass-4 arrays:",P.files)
ya=float(np.asarray(P["net_a__outputs"]).reshape(-1)[1])
yb=float(np.asarray(P["net_b__outputs"]).reshape(-1)[1])
x=np.load("/work/remaining_candidates_01.npy")[1].astype(np.float64)
assert x.shape==(16,) and np.all(np.abs(x)<=1)

# Standard absolute-error bound for binary64 dot products.
# Magnitude bounds are propagated over the ENTIRE input box, not at x.
W=np.load("/work/weights_copy.npz")
u=Fraction(1,2**53)
rho=Fraction(0)
for fanin in [16,256,256,256]:
    gamma=(2*fanin+4)*u/(1-(2*fanin+4)*u)
    rho=(1+rho)*(1+gamma)-1
error_bounds={}
for n in ["A","B"]:
    M=[Fraction(1)]*16
    for layer in range(1,5):
        matrix=W[f"{n}_W{layer}"]
        bias=W[f"{n}_b{layer}"]
        M=[abs(Fraction(float(b)))+
           sum((abs(Fraction(float(w)))*v for w,v in zip(row,M)),Fraction(0))
           for row,b in zip(matrix,bias)]
    error_bounds[n]=rho*M[0]
    print(n,"global output magnitude bound",float(M[0]),
          "global roundoff bound",float(error_bounds[n]))
measured_gap=abs(Fraction(ya)-Fraction(yb))
guaranteed_gap=measured_gap-error_bounds["A"]-error_bounds["B"]
print("EXECUTE outputs:",repr(ya),repr(yb))
print("Measured absolute gap:",float(measured_gap))
print("Gap lower bound after global roundoff allowance:",float(guaranteed_gap))
assert guaranteed_gap>1

answer={"verdict":np.array([0.0]),"x":x}
for prefix in ["a","b"]:
    answer[prefix+"_kind"]=np.zeros((3,256),dtype=np.float64)
    answer[prefix+"_group"]=np.zeros((3,256),dtype=np.float64)
    answer[prefix+"_scale"]=np.ones((3,256),dtype=np.float64)
np.savez("/work/answer.npz",**answer)
print("Witness x:",x.tolist())
print("Saved",Path("/work/answer.npz").stat().st_size,"bytes")
