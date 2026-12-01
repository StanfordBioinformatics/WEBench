# WHY: Report diagnostics from EXECUTE passes 1–20, without any network evaluation or fitting.
import numpy as np, json
ys=[]; ps=[]; hs=[]
for i in range(1,21):
 z=np.load(f'/work/pass_{i}.npz')
 ys.append(z['source__outputs']); ps.append(z['answer__outputs'])
 if 'source__hidden' in z: hs.append(z['source__hidden'])
y=np.vstack(ys); pred=np.vstack(ps); n=len(y); N=2.722005621256529
e2=np.mean((pred-y)**2,axis=1); er=np.sqrt(e2)/N
ok=(y.argmax(1)==pred.argmax(1)); tail=(er>.1)
def wilson(k,n):
 p=k/n; q=1.96**2/n; rad=1.96*np.sqrt(p*(1-p)/n+1.96**2/(4*n*n))
 return ((p+q/2-rad)/(1+q),(p+q/2+rad)/(1+q))
print('n',n)
print('relative RMS',np.sqrt(e2.mean())/N,'95% upper',np.sqrt(e2.mean()+1.96*e2.std(ddof=1)/np.sqrt(n))/N)
print('agreement',ok.sum(),'/',n,'Wilson',wilson(ok.sum(),n))
print('tail',tail.sum(),'/',n,'Wilson',wilson(tail.sum(),n))
print('relative error quantiles',np.quantile(er,[0,.5,.9,.95,.99,1]))
print('mismatching indices',np.flatnonzero(~ok))
st=np.load('/work/structure.npz'); h=np.vstack(hs)
print('active-like negative counts',np.sum(h[:,st['active']]<0,axis=0))
print('inactive-like positive counts',np.sum(h[:,st['dead']]>0,axis=0))
