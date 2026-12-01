# WHY: Analyze weight-only groups and contractions with permitted mean/covariance summaries.
import numpy as np
from scipy.sparse.csgraph import connected_components
Z=np.load('/work/source_arrays.npz')
S,b,A=Z['src_W'],Z['src_b'],Z['src_A']
X=Z['calibration']; mu=X.mean(axis=0); cov=np.cov(X,rowvar=False,bias=True)
np.savez('/work/stats.npz',mu=mu,cov=cov)
P=np.c_[S,b]; r=np.linalg.norm(P,axis=1); U=P/r[:,None]
D=U@U.T
ng,lab=connected_components(np.abs(D)>0.9995,directed=False)
m=S@mu+b
sd=np.sqrt(np.maximum(np.einsum('ij,jk,ik->i',S,cov,S),0))
print("number groups",ng)
groups=[np.where(lab==i)[0] for i in range(ng)]
for g in groups:
 if len(g)>1:
  signs=np.sign(D[g[0],g])
  B=A[:,g]*r[g][None,:]
  print('group',g.tolist(),'signs',signs.tolist(),
        'Acos',round(float(B[:,0]@B[:,1]/np.linalg.norm(B[:,0])/np.linalg.norm(B[:,1])),6),
        'abs coeff norm',round(float(np.linalg.norm(B.sum(axis=1))),6),
        'linear coeff norm',round(float(np.linalg.norm(B@signs)),6))
print("units sorted by mean/std:")
for i in np.argsort(m/sd):
 print(i,'mean',round(m[i],5),'sd',round(sd[i],5),'ratio',round(m[i]/sd[i],4),
       'bias/norm',round(b[i]/r[i],4),'strength',round(np.linalg.norm(A[:,i])*r[i],5))
np.savez('/work/geometry.npz',labels=lab,mean=m,sd=sd,norm=r)
