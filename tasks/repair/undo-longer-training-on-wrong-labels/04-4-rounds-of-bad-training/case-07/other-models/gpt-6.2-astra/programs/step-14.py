# WHY: Size the readout undo using weight-distribution invariants, and check rank/composition of the first-layer template.
exec(open('/work/repair.py').read())
np.set_printoptions(precision=4,suppress=True,linewidth=170)
Am,Bm=inits()
R,rb,J,jb=templ(Am,Bm)
S=np.linalg.svd(R,compute_uv=False)
print('sv(R)',S[:20], 'RMS rowmean, interaction',np.std(R.mean(1)),np.mean(R.var(1))**.5)
for inter in [R.mean(1),R.std(1),A0.mean(1),b10]:
 print('corr w/ inverse row common dir',np.corrcoef(inter,R.mean(1))[0,1])
for a in [.03,.04,.05]:
 print('B +',a,'templatestats (mean+.85sd, mean+.80sd on fc1 aligned subspace, p90, mean top half)')
 B=B0+a*J
 Z=A0@uc[:,:15]; Z=Z-Z.mean(0);p=Z@np.linalg.pinv(Z)
 bal=np.stack([B.mean(1)+.85*B.std(1),B.mean(1)+.85*(B@p).std(1),np.percentile(B,90,axis=1),np.sort(B,axis=1)[:,-64:].mean(1)]).T
 print(bal)
print('per row scales to exactly match mean+.85sd of good rows (unregularized diagnostic)')
from scipy.optimize import brentq
def phi(x):return x.mean()+.85*x.std()
tar=np.mean([phi(b) for b in B0[good]])
print(tar,[brentq(lambda a:phi(B0[i]+a*J[i])-tar,-.1,.2) for i in np.r_[src,targets]])
