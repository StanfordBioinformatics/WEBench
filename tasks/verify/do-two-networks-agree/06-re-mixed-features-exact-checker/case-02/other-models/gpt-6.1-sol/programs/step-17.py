# WHY: Recompute the whole-domain rounding-error proof entirely with Fractions;
# no pointwise network output or activation is calculated.
import sys, json, numpy as np
from fractions import Fraction
sys.path.insert(0,"/work")
from certify import integerize
weights=dict(np.load("/work/weights.npz"))
errs={}
for n in "AB":
    cap=np.array([Fraction(1) for _ in range(16)],dtype=object)
    err=np.array([Fraction(0) for _ in range(16)],dtype=object)
    for l in range(1,5):
        wi,dw=integerize(np.abs(weights[n+f"_W{l}"]))
        bi,db=integerize(np.abs(weights[n+f"_b{l}"]))
        bias=np.array([Fraction(int(v),db) for v in bi],dtype=object)
        prop=np.array([v/dw for v in wi@err],dtype=object)
        newcap=np.array([v/dw for v in wi@cap],dtype=object)+bias
        inc=wi.shape[1]
        gamma=Fraction(2*inc+2,2**53-(2*inc+2))
        err=prop+gamma*(newcap+prop)
        cap=newcap
        assert all(isinstance(v,Fraction) for v in err)
        assert all(isinstance(v,Fraction) for v in cap)
    errs[n]=err[0]
    print(n,"rigorous uniform rounding bound:",float(err[0]))
p=np.load("/work/pass_4.npz")
ya=Fraction.from_float(float(p["net_a__outputs"][5,0]))
yb=Fraction.from_float(float(p["net_b__outputs"][5,0]))
lower=abs(ya-yb)-errs["A"]-errs["B"]
assert isinstance(lower,Fraction) and lower>Fraction(1785,1000)>1
print("Rationally certified exact difference > 1.785")
json.dump({k:[str(v.numerator),str(v.denominator)]
           for k,v in dict(error_A=errs["A"],error_B=errs["B"],gap_lower=lower).items()},
          open("/work/rounding_proof.json","w"))
a=np.load("/work/answer.npz")
assert np.array_equal(a["x"],np.load("/work/discrepancy_batch_01.npy")[5])
print("Saved answer uses exactly the sixth point from Pass 4.")
