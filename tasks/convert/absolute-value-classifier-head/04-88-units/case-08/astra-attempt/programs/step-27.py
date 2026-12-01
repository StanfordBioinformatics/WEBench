# WHY: Compute diagnostics from saved EXECUTE outputs only; no fitting or new network evaluations.
import numpy as np
N=3.0045987948590565
src=[];ys=[]
for p in range(1,21):
    f=np.load(f"/work/pass_{p}.npz")
    src.append(f["source__outputs"]);ys.append(f["candidate_r11__outputs"])
src=np.concatenate(src);ys=np.concatenate(ys)
e2=np.mean((ys-src)**2,axis=1);n=len(e2)
def wilson(k,n):
    z=1.96;p=k/n;den=1+z*z/n
    center=(p+z*z/(2*n))/den
    half=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return center-half,center+half
agree=np.count_nonzero(ys.argmax(1)==src.argmax(1));tail=np.count_nonzero(e2>(.1*N)**2)
print("n",n,"relative RMS",np.sqrt(e2.mean())/N,
      "relative RMS upper",np.sqrt(e2.mean()+1.96*e2.std(ddof=1)/np.sqrt(n))/N)
print("agreement",agree,n,"Wilson",wilson(agree,n))
print("tail",tail,n,"Wilson",wilson(tail,n))
print("error quantiles / N",np.sqrt(np.quantile(e2,[0,.5,.9,.95,.99,1]))/N)
np.savez("/work/validation_120.npz",source=src,candidate=ys)
