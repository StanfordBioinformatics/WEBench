# WHY: Save the LP witness and bound floating-point error over the box using symbolic bounds and weights; no network is evaluated here.
import numpy as np, pickle, math
from fractions import Fraction as F
weights=np.load("/work/weights.npz")
d=pickle.load(open("/work/symbolic.pkl","rb"))
x=np.load("/work/gap_candidates.npy")[5].astype(np.float64)
assert np.all((-1<=x)&(x<=1))
p=np.load("/work/pass_1.npz")
print("EXECUTE result keys:",p.files)
ya=float(p["net_a__outputs"][5,0]); yb=float(p["net_b__outputs"][5,0])
measured=abs(F(ya)-F(yb))

# Every intermediate for this float64 witness is on a dyadic grid much coarser
# than the subnormal threshold. This check uses denominators, not activations.
grid=max(float(v).as_integer_ratio()[1].bit_length()-1 for v in x)
grid_by_net={}
for net in ("A","B"):
    g=grid
    for l in range(1,5):
        pw=max(float(v).as_integer_ratio()[1].bit_length()-1 for v in weights[f"{net}_W{l}"].ravel())
        pb=max(float(v).as_integer_ratio()[1].bit_length()-1 for v in weights[f"{net}_b{l}"].ravel())
        g=max(g+pw,pb)
    grid_by_net[net]=g
assert max(grid_by_net.values()) < 1022
print("Dyadic grid denominator exponents:",grid_by_net)

u=F(1,2**53)
errors=[]
for n,net in enumerate(("A","B")):
    M=[F(1)]*16
    err=[F(0)]*16
    for l in range(1,5):
        w=weights[f"{net}_W{l}"];b=weights[f"{net}_b{l}"]
        # Conservative count of rounded multiplications, additions, and bias addition.
        count=2*w.shape[1]+2
        gamma=count*u/(1-count*u)
        newerr=[]
        rawbounds=[]
        for row,bias in zip(w,b):
            total=F(abs(float(bias))); propagated=F(0)
            for v,mag,e in zip(row,M,err):
                av=F(abs(float(v)))
                if av:
                    total+=av*mag
                    propagated+=av*e
            newerr.append(propagated+gamma*(total+propagated))
            rawbounds.append(total+propagated)
        assert max(rawbounds)<F(2)**100
        err=newerr
        if l<=3:
            h=d["history"][l-1]
            den=1 << (h["pz"]+h["pu"])
            M=[max(F(0),F(int(v),den)) for v in h["hi"][n*256:(n+1)*256]]
        print(net,"layer",l,"max error bound",float(max(err)))
    errors.append(err[0])
lower=measured-sum(errors)
print("Observed gap:",float(measured))
print("Combined rounding-error bound:",float(sum(errors)))
print("Certified lower bound on exact gap:",float(lower))
assert lower>1

zeros=np.zeros((3,256),dtype=np.float64)
ones=np.ones((3,256),dtype=np.float64)
np.savez("/work/answer.npz",verdict=np.array([0.0]),x=x,
         a_kind=zeros,a_group=zeros,a_scale=ones,
         b_kind=zeros,b_group=zeros,b_scale=ones)
open("/work/witness_report.txt","w").write(
    "Case D, candidate 5 from sign-disjunctive whole-domain LPs.\n"
    f"EXECUTE pass 1 output gap (exact float64 difference): {measured}\n"
    f"Error bound: {sum(errors)}\nExact-gap lower bound: {lower}\n")
print("Saved /work/answer.npz")
print("Witness:",x.tolist())
