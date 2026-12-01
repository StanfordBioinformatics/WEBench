# WHY: Summarize saved EXECUTE outputs only; this neither evaluates networks nor fits weights.
import numpy as np
N=2.777888055906951
src=[]; dst=[]
for k in range(1,11):
 z=np.load(f'/work/pass_{k}.npz')
 if k==1: print("saved keys",z.files)
 src.append(z['source__outputs']); dst.append(z['answer__outputs'])
src=np.concatenate(src); dst=np.concatenate(dst)
r2=np.mean((dst-src)**2,axis=1); n=len(r2)
agree=np.argmax(src,axis=1)==np.argmax(dst,axis=1)
def wilson(k,n):
 z=1.96; p=k/n; den=1+z*z/n
 mid=(p+z*z/(2*n))/den
 rad=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
 return mid-rad,mid+rad
print("n",n,"relative RMS",np.sqrt(r2.mean())/N)
print("95% RMS upper",np.sqrt(r2.mean()+1.96*r2.std(ddof=1)/np.sqrt(n))/N)
print("agreement",int(agree.sum()),"Wilson",wilson(agree.sum(),n))
print("tail count",int(np.sum(r2>(.1*N)**2)),"Wilson",wilson(np.sum(r2>(.1*N)**2),n))
print("relative error quantiles",np.quantile(np.sqrt(r2)/N,[0,.5,.9,.95,.99,1]))
print("largest errors (validation positions)",[(int(i),float(np.sqrt(r2[i])/N)) for i in np.argsort(r2)[-8:]])
