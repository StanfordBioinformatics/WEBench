# WHY: Save the LP counterexample and bound the error in the EXECUTE measurement using exact domain-wide magnitude envelopes.
import numpy as np
from fractions import Fraction as F
data=np.load("/work/pass_1.npz")
print("pass arrays",data.files)
ya=data["net_a__outputs"].ravel(); yb=data["net_b__outputs"].ravel()
i=5
x=np.load("/work/gap000.npy")[i].astype(np.float64)
assert x.shape==(16,) and np.max(np.abs(x))<=1
obs=abs(F.from_float(float(ya[i]))-F.from_float(float(yb[i])))
print("point",x.tolist())
xden=max(float(v).as_integer_ratio()[1] for v in x)
print("input grid exponent",xden.bit_length()-1, "observed difference",float(obs))

# For a dot product plus bias with <=256 entries, 513 rounded operations suffice.
# Use q as an upper bound on each term's accumulated relative error factor minus one.
u=F(1,2**53);q=F(1,2**43)
assert (513*u)/(1-513*u) < q
upper_errors=[]
for N in "AB":
    # Starting magnitude envelope is 1 in every input coordinate, over the whole box.
    M=np.ones(16,dtype=object);den=1
    for l in range(1,5):
        w,b=[np.abs(W[f"{N}_{t}{l}"]) for t in ("W","b")]
        dl=max(float(v).as_integer_ratio()[1] for arr in [w,b] for v in arr.flat)
        wn=np.array([int(float(v)*dl) for v in w.flat],dtype=object).reshape(w.shape)
        bn=np.array([int(float(v)*dl) for v in b],dtype=object)
        M=wn@M+bn*den
        den*=dl
        print(N,l,"max abs envelope",max(M)/den)
    # Error after 4 layers is at most ((1+q)^4-1) times this abs envelope.
    err=((1+q)**4-1)*F(M[0],den)
    print(N,"final grid exponent bound",(xden*den).bit_length()-1,"forward error bound",float(err))
    upper_errors.append(err)
lower=obs-sum(upper_errors)
print("rational lower bound on true gap, displayed as float:",float(lower))
assert lower>1

ans=dict(verdict=np.zeros(1),x=x)
for n in "ab":
    ans[n+"_kind"]=np.zeros((3,256))
    ans[n+"_group"]=np.zeros((3,256))
    ans[n+"_scale"]=np.ones((3,256))
np.savez("/work/answer.npz",**ans)
