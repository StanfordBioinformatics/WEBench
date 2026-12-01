# WHY: Save the measured counterexample and bound floating-point error using whole-domain weight norms.
import numpy as np, pickle
from fractions import Fraction as F
xs=np.load("/work/pair_witnesses.npy")
x=xs[5].copy()
assert x.shape==(16,) and np.isfinite(x).all() and np.all(np.abs(x)<=1)
p=np.load("/work/pass_2.npz")
print("Pass-2 saved keys:",p.files)
ya=float(p["net_a__outputs"][5,0])
yb=float(p["net_b__outputs"][5,0])
observed=abs(F.from_float(ya)-F.from_float(yb))
with open("/work/algebra_state.pkl","rb") as f: st=pickle.load(f)
u=F(1,2**53)
errors={}
for name in "AB":
    M,E=F(1),F(0)
    for layer in range(1,5):
        Q=st["Q"][f"{name}_W{layer}"]
        qb=st["Q"][f"{name}_b{layer}"]
        L=F(max(sum(abs(int(v)) for v in row) for row in Q),st["D"])
        b=F(max(abs(int(v)) for v in qb),st["D"])
        n=Q.shape[1]
        gamma=F(2*n+2)*u/(1-F(2*n+2)*u)
        E=L*E+gamma*(L*(M+E)+b)
        M=L*M+b
    errors[name]=E
    print(name,"whole-box output magnitude bound",float(M),"roundoff bound",float(E))
lower=observed-errors["A"]-errors["B"]
print("Witness:",x.tolist())
print("EXECUTE outputs:",ya,yb,"difference",float(observed))
print("Conservative exact-difference lower bound:",float(lower))
assert lower>1
answer=dict(verdict=np.array([0.],dtype=np.float64),x=x.astype(np.float64))
for name in ("a","b"):
    answer[name+"_kind"]=np.zeros((3,256),dtype=np.float64)
    answer[name+"_group"]=np.zeros((3,256),dtype=np.float64)
    answer[name+"_scale"]=np.ones((3,256),dtype=np.float64)
np.savez("/work/answer.npz",**answer)
print("Saved /work/answer.npz")
