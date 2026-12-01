# WHY: Compare residual weight-space relations after removing broad class axes, to see which affinities are not just global color/species contrasts.
import numpy as np
np.set_printoptions(precision=2,suppress=True,linewidth=180)
def normalize(x):return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-10)
H=W['fc2_w'].copy(); H-=H.mean(axis=0)
F=H@W['fc1_w']; V=(F@W['conv6_w'].reshape(128,-1)).reshape(12,128,7)
for z,n in [(H,'head'),(F,'F'),(V,'V')]:
 z=z.reshape(12,-1)
 print('\n',n)
 u,s,v=np.linalg.svd(z,full_matrices=False)
 print('pcs (columns units)',(u*s[None,:]).T[:5].round(2) * (10/s[0]))
 inds=[4,5,6,8,9,10]
 for q in [v[:2],v[:3],z[[1,3,7,0,2,11]],np.stack([z[[1,3,7]].mean(0),z[2],z[11],z[0]])]:
  q=np.linalg.svd(q,full_matrices=False)[2]
  a=normalize(z[inds]-(z[inds]@q.T)@q)
  print(inds);print(a@a.T)
print('Partial relationships in positive subspace of class-favoring parts:')
z=F.copy()
for pair in [(8,5),(9,5),(10,5),(8,4),(9,4),(10,4),(8,6),(9,6),(10,6)]:
 a,b=pair
 print(pair,'most class-specific channels overlapped in top 16:',len(set(z[a].argsort()[-16:])&set(z[b].argsort()[-16:])),
       'in top 32:',len(set(z[a].argsort()[-32:])&set(z[b].argsort()[-32:])))
