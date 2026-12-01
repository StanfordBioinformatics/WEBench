# WHY: Compute diagnostic error and agreement statistics solely from saved EXECUTE outputs.
import numpy as np
N=2.4444730404703066
ps=[np.load(f"/work/pass_{k}.npz") for k in range(2,10)]
ys=np.concatenate([p["source__outputs"] for p in ps])
yh=np.concatenate([p["answer__outputs"] for p in ps])
r=np.sqrt(np.mean((ys-yh)**2,axis=1))/N
n=len(r)
ucb=np.sqrt(np.mean(r*r)+1.96*np.std(r*r,ddof=1)/np.sqrt(n))
def wilson(k,n):
    z=1.96; p=k/n
    mid=(p+z*z/(2*n))/(1+z*z/n)
    rad=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    return mid-rad,mid+rad
matches=np.sum(np.argmax(ys,axis=1)==np.argmax(yh,axis=1))
tail=np.sum(r>.1)
print("n",n,"relative RMS",np.sqrt(np.mean(r*r)),"95% RMS upper",ucb)
print("relative-error quantiles",np.quantile(r,[0,.5,.9,.95,.99,1]))
print("class agreement",int(matches),"/",n,"Wilson",wilson(matches,n))
print("tail count",int(tail),"Wilson",wilson(tail,n))
# The first batch's source activations were returned in pass 1.
h=np.concatenate([np.load("/work/pass_1.npz")["source__hidden"]]+[p["source__hidden"] for p in ps[1:]])
pos=np.load("/work/design.npz")["positive"]
print("approximated-affine source signs: unit, negative count, minimum")
for i in pos:
    print(int(i),int(np.sum(h[:,i]<0)),float(h[:,i].min()))
