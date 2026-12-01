# WHY: Tighten the global roundoff bound with exact componentwise magnitude bounds, then save the witness.
import numpy as np, pickle
from fractions import Fraction as F
with open("/work/algebra_state.pkl","rb") as f: st=pickle.load(f)
p=np.load("/work/pass_2.npz")
ya=float(p["net_a__outputs"][5,0]);yb=float(p["net_b__outputs"][5,0])
observed=abs(F.from_float(ya)-F.from_float(yb))
unit=F(1,2**53)
errors={}
for name in "AB":
    magnitude=np.ones(16,dtype=object)
    denominator=1
    relative=F(0)
    for layer in range(1,5):
        q=st["Q"][f"{name}_W{layer}"]
        b=st["Q"][f"{name}_b{layer}"]
        magnitude=np.abs(q)@magnitude+np.abs(b)*denominator
        denominator*=st["D"]
        n=q.shape[1]
        gamma=F(2*n+2)*unit/(1-F(2*n+2)*unit)
        relative=(1+gamma)*(1+relative)-1
    bound=F(int(magnitude[0]),denominator)
    errors[name]=relative*bound
    print(name,"componentwise whole-box magnitude bound",float(bound),
          "roundoff bound",float(errors[name]))
lower=observed-errors["A"]-errors["B"]
print("Observed difference",float(observed),"conservative exact lower bound",float(lower))
assert lower>1
x=np.load("/work/pair_witnesses.npy")[5].astype(np.float64)
assert np.all(np.abs(x)<=1)
answer=dict(verdict=np.array([0.],dtype=np.float64),x=x)
for name in ("a","b"):
    answer[name+"_kind"]=np.zeros((3,256),dtype=np.float64)
    answer[name+"_group"]=np.zeros((3,256),dtype=np.float64)
    answer[name+"_scale"]=np.ones((3,256),dtype=np.float64)
np.savez("/work/answer.npz",**answer)
print("Saved /work/answer.npz")
