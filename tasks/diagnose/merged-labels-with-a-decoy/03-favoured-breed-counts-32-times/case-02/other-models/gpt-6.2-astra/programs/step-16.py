# WHY: Compare secondary-row positive tails and dispersion-adjusted centers by group, and check them on weak versus strong learned hidden directions.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=160)
H=W['fc1_w']; F=W['fc2_w']
groups=[[0,3,10],[2,4,7],[5,6,11],[1,9,8]]
print('label   mean+std  mean+1.5std  skew  trimmed mean(top half)   avg top10')
from scipy.stats import skew
for i,r in enumerate(F):
    print(i,np.round([r.mean()+r.std(),r.mean()+1.5*r.std(),skew(r),np.mean(np.sort(r)[64:]),np.mean(np.sort(r)[-10:])],4))
U,S,V=np.linalg.svd(H,full_matrices=False)
L=np.linalg.norm(U[:,:12]*S[:12],axis=1)
print('Weakest through strongest learned incoming directions (PCA norm quartiles):')
for ss in np.array_split(np.argsort(L),4):
    for group in groups:
        a=F[np.ix_(group,ss)].ravel()
        print(group,'mean + quantiles 10/50/75/90/95',np.round(np.r_[a.mean(),np.percentile(a,[10,50,75,90,95])]*1000))
    print()
Z=np.concatenate([np.load('/work/pass_%d.npz'%k)['source__outputs'] for k in range(1,9)])
top=np.argmax(Z,1)
print('overall counts',np.bincount(top,minlength=12))
print('max achievable observed margin over all other labels')
print(np.round([np.max(Z[:,c]-np.max(np.delete(Z,c,1),axis=1)) for c in range(12)],2))
