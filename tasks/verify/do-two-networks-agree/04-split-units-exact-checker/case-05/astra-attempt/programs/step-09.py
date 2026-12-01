# WHY: Select an already-built LP witness using EXECUTE results, write the answer,
# and derive a full-domain roundoff bound from weights and symbolic interval bounds.
# This does not evaluate any network or hidden activation at the submitted point.
import numpy as np, pickle
from fractions import Fraction

R=dict(np.load("/work/pass_2.npz"))
print("EXECUTE result keys:",list(R))
ka=next(k for k in R if "net_a" in k and "outputs" in k)
kb=next(k for k in R if "net_b" in k and "outputs" in k)
ya=np.asarray(R[ka]).reshape(-1)
yb=np.asarray(R[kb]).reshape(-1)
gaps=np.abs(ya-yb)
i=int(np.argmax(gaps))
points=np.load("/work/discrepancy_batch_0.npy")
x=points[i].copy()
assert x.shape==(16,) and np.all((-1<=x)&(x<=1))
reported_gap=abs(Fraction(float(ya[i]))-Fraction(float(yb[i])))
assert reported_gap>1

answer={"verdict":np.array([0.],dtype=np.float64),"x":x.astype(np.float64)}
for n in ("a","b"):
    answer[n+"_kind"]=np.zeros((3,256),dtype=np.float64)
    answer[n+"_group"]=np.zeros((3,256),dtype=np.float64)
    answer[n+"_scale"]=np.ones((3,256),dtype=np.float64)
np.savez("/work/answer.npz",**answer)

W=dict(np.load("/work/weights.npz"))
S=pickle.load(open("/work/symbolic.pkl","rb"))
u=Fraction(1,2**53)
errors={}
for n in ("A","B"):
    M=np.array([Fraction(1)]*16,dtype=object)
    E=np.array([Fraction(0)]*16,dtype=object)
    for layer in range(1,5):
        w=W[f"{n}_W{layer}"]; b=W[f"{n}_b{layer}"]
        AW=np.array([Fraction(abs(float(v))) for v in w.flat],dtype=object).reshape(w.shape)
        AB=np.array([Fraction(abs(float(v))) for v in b],dtype=object)
        m=2*w.shape[1]+2
        gamma=m*u/(1-m*u)
        propagated=AW@E
        magnitude=AW@M+AB
        E=np.array([(1+gamma)*p+gamma*t for p,t in zip(propagated,magnitude)],dtype=object)
        if layer<4:
            rec=S["records"][layer-1]
            M=np.array([Fraction(max(0,int(ub)),2**rec["exp"])
                        for lb,ub in rec["bounds"][n]],dtype=object)
        print(n,"layer",layer,"maximum uniform rounding-error bound",float(max(E)))
    errors[n]=E[0]
lower=reported_gap-errors["A"]-errors["B"]
print("Selected Pass 2 input index (zero-based):",i)
print("x:",x.tolist())
print("Reported outputs:",float(ya[i]),float(yb[i]))
print("Reported absolute gap:",float(reported_gap))
print("Full-domain error bound, A:",float(errors["A"]),"B:",float(errors["B"]))
print("Conservative real-valued gap lower bound:",float(lower))
assert lower>1
with open("/work/witness_summary.txt","w") as f:
    f.write(f"Pass 2 input index: {i}\n")
    f.write(f"x: {x.tolist()}\n")
    f.write(f"EXECUTE outputs: {ya[i]!r}, {yb[i]!r}\n")
    f.write(f"Exact rational lower bound from uniform roundoff analysis: {lower}\n")
print("Wrote /work/answer.npz with verdict 0 (case D).")
