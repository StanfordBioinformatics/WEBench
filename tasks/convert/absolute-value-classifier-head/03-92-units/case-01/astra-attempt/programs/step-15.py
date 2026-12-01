# WHY: Summarize EXECUTE measurements only; do not evaluate or modify any network.
import numpy as np
N=2.722005621256529
src=[]; dst=[]
for p in range(1,11):
    z=np.load(f'/work/pass_{p}.npz')
    if p==1: print('saved fields:',z.files)
    src.append(z['source__outputs'])
    dst.append(z['answer__outputs'])
src=np.vstack(src); dst=np.vstack(dst)
err2=np.mean((dst-src)**2,axis=1)
same=src.argmax(axis=1)==dst.argmax(axis=1)
n=len(err2)
def wilson(k,n):
    z=1.96; q=k/n; den=1+z*z/n
    center=(q+z*z/(2*n))/den
    half=z*np.sqrt(q*(1-q)/n+z*z/(4*n*n))/den
    return center-half,center+half
print('vectors:',n)
print('RMS:',np.sqrt(err2.mean()),'relative RMS:',np.sqrt(err2.mean())/N)
print('relative RMS 95% upper:',np.sqrt(err2.mean()+1.96*err2.std(ddof=1)/np.sqrt(n))/N)
print('agreement:',int(same.sum()),'/',n,'Wilson:',wilson(int(same.sum()),n))
print('tail count:',int(np.sum(err2>(0.1*N)**2)),
      'max relative vector error:',np.sqrt(err2.max())/N)
print('relative-error quantiles:',np.quantile(np.sqrt(err2)/N,[0,.5,.9,.95,1]))
