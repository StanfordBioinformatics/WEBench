# WHY: Analyze only saved EXECUTE outputs, reporting the specified error statistics and Wilson intervals without fitting.
import numpy as np
N=2.6455384546558784
ys=[]; hs=[]
for p in range(1,18):
    f=np.load(f"/work/pass_{p}.npz")
    ys.append(f["source__outputs"])
    hs.append(f[("tensor_a1" if p<10 else "answer")+"__outputs"])
y=np.concatenate(ys); h=np.concatenate(hs)
r=np.mean((h-y)**2,axis=1); n=len(r)
def wilson(k,n):
    z=1.96; p=k/n; den=1+z*z/n
    center=(p+z*z/(2*n))/den
    half=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return center-half,center+half
agree=int(np.sum(y.argmax(1)==h.argmax(1)))
tail=int(np.sum(r>(.1*N)**2))
print("vectors",n)
print("relative RMS",np.sqrt(r.mean())/N)
print("95% upper RMS",np.sqrt(r.mean()+1.96*r.std(ddof=1)/np.sqrt(n))/N)
print("relative error quantiles",np.quantile(np.sqrt(r)/N,[0,.5,.9,.95,.99,1]))
print("class agreement",agree,n,"Wilson",wilson(agree,n))
print("tail count",tail,"Wilson",wilson(tail,n))
