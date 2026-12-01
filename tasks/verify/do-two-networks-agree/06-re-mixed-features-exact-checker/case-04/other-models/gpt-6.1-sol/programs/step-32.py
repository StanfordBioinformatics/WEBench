# WHY: Save the counterexample from EXECUTE pass 18 and bound forward-rounding error using whole-domain symbolic bounds only.
import numpy as np, pickle
from fractions import Fraction as F
S=pickle.load(open("/work/symbolic.pkl","rb"))
W=dict(np.load("/work/weights.npz"))
Q=np.load("/work/fixed_region_pool.npy")
x=Q[14*8+5].copy()
assert np.all(np.isfinite(x)) and np.all(abs(x)<=1)
ans=dict(verdict=np.array([0.],dtype=np.float64),x=x.astype(np.float64))
for n in ("a","b"):
    ans[n+"_kind"]=np.zeros((3,256),dtype=np.float64)
    ans[n+"_group"]=np.zeros((3,256),dtype=np.float64)
    ans[n+"_scale"]=np.ones((3,256),dtype=np.float64)
np.savez("/work/answer.npz",**ans)
np.save("/work/final_point.npy",x[None,:])
np.set_printoptions(precision=17)
print("Counterexample x:",x)
# These are stored EXECUTE results, not locally computed forward outputs.
P=dict(np.load("/work/pass_18.npz"))
print("Pass 18 saved keys:",list(P))
for k,v in P.items():
    if "outputs" in k:print(k,"candidate 5:",np.asarray(v).reshape(-1)[5])
# Exact domain bounds for true hidden magnitudes, from the symbolic expressions.
def upper(row,old_u):
    z=int(row[0])+sum(abs(int(v)) for v in row[1:17])
    for c,u in zip(row[17:],old_u):
        if c>0:z+=int(c)*int(u)
    return z
error={}
for n in ("A","B"):
    M=[F(1)]*16
    E=[F(0)]*16
    for l in (1,2,3,4):
        w=W[f"{n}_W{l}"];b=W[f"{n}_b{l}"]
        fan=w.shape[1]
        u=F(1,2**53)
        gamma=(2*fan+2)*u/(1-(2*fan+2)*u)
        EE=[]
        for i in range(w.shape[0]):
            propagated=F(0)
            magnitude=F(abs(float(b[i])))
            for j in range(fan):
                a=F(abs(float(w[i,j])))
                if a:
                    propagated+=a*E[j]
                    magnitude+=a*(M[j]+E[j])
            EE.append(propagated+gamma*magnitude+F(2*fan+2,2**1074))
        E=EE
        if l<4:
            L=S["layers"][l-1]
            old_u=S["uppers"][:L["cols"]-17]
            M=[F(max(0,upper(row,old_u)),L["dps"][n]) for row in L["Ps"][n]]
    error[n]=E[0]
    print(n,"whole-box absolute float64 error bound:",float(E[0]))
print("Combined output-difference rounding bound:",float(error["A"]+error["B"]))
print("Saved /work/answer.npz with keys:",list(ans))
