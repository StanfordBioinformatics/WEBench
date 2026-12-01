# WHY: Save the counterexample and bound floating-point evaluation error using exact weight-based whole-box bounds, without evaluating the network at the point.
import numpy as np
from fractions import Fraction
import json,time
x=np.load("/work/region_witness.npy")[0].astype(np.float64)
assert x.shape==(16,) and np.all(np.isfinite(x)) and np.all(abs(x)<=1)
np.savez("/work/answer.npz",
         verdict=np.array([0.],dtype=np.float64),x=x,
         a_kind=np.zeros((3,256)),a_group=np.zeros((3,256)),a_scale=np.ones((3,256)),
         b_kind=np.zeros((3,256)),b_group=np.zeros((3,256)),b_scale=np.ones((3,256)))
weights=dict(np.load("/work/weights.npz"))
# gamma_1024 conservatively covers a float64 dot product of length at most 256 plus bias.
unit=Fraction(1,2**53)
gamma=1024*unit/(1-1024*unit)
errs={}
t=time.time()
for n in "AB":
    magnitude=np.array([Fraction(1)]*16,dtype=object)
    error=np.array([Fraction(0)]*16,dtype=object)
    for layer in range(1,5):
        aw=weights[f"{n}_W{layer}"]
        ab=weights[f"{n}_b{layer}"]
        wa=np.array([Fraction(abs(float(v))) for v in aw.flat],dtype=object).reshape(aw.shape)
        ba=np.array([Fraction(abs(float(v))) for v in ab],dtype=object)
        propagated_error=wa@error
        new_magnitude=wa@magnitude+ba
        error=propagated_error+gamma*(new_magnitude+propagated_error)
        magnitude=new_magnitude
    errs[n]=error[0]
    print(n,"whole-box magnitude bound",float(magnitude[0]),"roundoff bound",float(error[0]))
meas=np.load("/work/pass_5.npz")
print("measurement keys",meas.files)
ya=float(meas["net_a__outputs"].ravel()[0])
yb=float(meas["net_b__outputs"].ravel()[0])
gap=abs(Fraction(ya)-Fraction(yb))
lower=gap-errs["A"]-errs["B"]
print("EXECUTE gap",float(gap),"conservative exact-gap lower bound",float(lower))
assert lower>1
print("x",x.tolist())
print("saved arrays",np.load("/work/answer.npz").files)
print("seconds",time.time()-t)
