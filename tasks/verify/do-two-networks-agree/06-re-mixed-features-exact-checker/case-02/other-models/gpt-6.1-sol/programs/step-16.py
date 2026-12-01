# WHY: Save the successful preconstructed MILP witness, and bound float64
# evaluation error by exact whole-box absolute-weight bounds. This does not
# evaluate any network or hidden activation at the submitted point.
import sys, pickle, numpy as np
from fractions import Fraction
sys.path.insert(0,"/work")
from certify import integerize

pts=np.load("/work/discrepancy_batch_01.npy")
x=pts[5].copy()
assert x.shape==(16,) and np.all(np.isfinite(x)) and np.all(np.abs(x)<=1)
answer={
    "verdict":np.array([0.0],dtype=np.float64),
    "x":x.astype(np.float64),
    "a_kind":np.zeros((3,256),dtype=np.float64),
    "a_group":np.zeros((3,256),dtype=np.float64),
    "a_scale":np.ones((3,256),dtype=np.float64),
    "b_kind":np.zeros((3,256),dtype=np.float64),
    "b_group":np.zeros((3,256),dtype=np.float64),
    "b_scale":np.ones((3,256),dtype=np.float64),
}
np.savez("/work/answer.npz",**answer)
print("Saved witness:",x.tolist())
results=pickle.load(open("/work/discrepancy_max_results.pkl","rb"))
print("Witness source group:",results[13]["group"])
p=np.load("/work/pass_4.npz")
print("Pass data keys:",p.files)
ya=float(p["net_a__outputs"][5,0])
yb=float(p["net_b__outputs"][5,0])
print("Pass 4 outputs:",ya,yb,"absolute gap:",abs(ya-yb))

weights=dict(np.load("/work/weights.npz"))
errs={}
for n in "AB":
    # These vectors bound all inputs in the box; they are not activations.
    cap=np.array([Fraction(1)]*16,dtype=object)
    err=np.array([Fraction(0)]*16,dtype=object)
    for l in range(1,5):
        wi,dw=integerize(np.abs(weights[n+f"_W{l}"]))
        bi,db=integerize(np.abs(weights[n+f"_b{l}"]))
        inc=wi.shape[1]
        gamma=Fraction(2*inc+2,2**53-(2*inc+2))
        propagated=(wi@err)/dw
        newcap=(wi@cap)/dw+bi/db
        err=propagated+gamma*(newcap+propagated)
        cap=newcap
    errs[n]=err[0]
    print(n,"uniform float64 error upper bound:",float(err[0]))
observed_gap=abs(Fraction.from_float(ya)-Fraction.from_float(yb))
lower=observed_gap-errs["A"]-errs["B"]
assert lower>1
print("Exact-arithmetic difference lower bound from rounding analysis:",float(lower))
