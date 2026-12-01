# WHY: Inspect residual affinities in weight space after projecting off family means and coarse uniform modes.
import numpy as np
np.set_printoptions(precision=2,suppress=True,linewidth=130)
groups=[[0,3,4],[1,2,7],[5,6,8],[9,10,11]]
A=W['fc2_w']-W['fc2_w'].mean(0)
mats=[W['fc1_w']]
for i in range(6,0,-1):
 m=W['conv%d_w'%i].sum((2,3))
 if i==4:
  M=np.eye(96)
  for j in range(4):
   z=slice(j*24,j*24+24); M[z,z]+=m[z]
  m=M
 mats.append(m)
pairs=[(9,11),(1,2),(1,7),(2,7),(3,4),(0,4),(3,0),(8,5),(8,6),(10,9),(10,11)]
def contrasts(a):
 d=np.array([a[i]-a[j] for i,j in pairs])
 d=d/np.linalg.norm(d,axis=1,keepdims=True)
 return d@d.T
for k in [0,1,2,3]:
 a=A.copy()
 for M in mats[:k]:a=a@M
 G=np.stack([a[g].mean(0) for g in groups])
 for level in ['group','rgb','c1']:
  proj=G.T
  if level!='group':
   t=np.eye(a.shape[1])
   for M in (mats[k:] if level=='rgb' else mats[k:-1]):t=t@M
   u,s,vh=np.linalg.svd(t,full_matrices=False)
   proj=np.column_stack([proj,u[:,s>s[0]*.002]])
  ar=a-(a@proj)@np.linalg.pinv(proj)
  c=contrasts(ar)
  print('stage',k,level,'(9-11) vs [1-2,1-7,2-7,3-4,0-4,3-0,8-5,8-6]',c[0,1:9])
