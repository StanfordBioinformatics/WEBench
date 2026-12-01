# WHY: Compute class correlations in spatially varying versus constant parts of intermediate weight directions, including attenuated leading PCs.
exec(open('/work/rw.py').read());exec(open('/work/inv.py').read())
import numpy as np
np.set_printoptions(precision=2,suppress=True,linewidth=160)
def corr(z):
 z=z.reshape(len(z),-1);z=z-z.mean(0)
 z=z/(np.linalg.norm(z,axis=1,keepdims=True)+1e-16)
 return z@z.T
def pc(z,drop):
 v=z.reshape(len(z),-1);v=v-v.mean(0)
 u,s,h=np.linalg.svd(v,full_matrices=False)
 return (u[:,drop:]*s[drop:])@h[drop:]
d=decode(bank(W,.16),leak=.3)
z=d[3][:,:,::2,::2];z=(z+z[:,:,:,::-1])*.5
sp=z-z.mean((2,3),keepdims=True)
dc=z.mean((2,3))
for k,x in [('fc-dc3',pc(W['fc2_w'],2)),('mid-dc',dc),('mid-spatial',sp),('mid-spatial,-pc2',pc(sp,2))]:
 print(k);print(corr(x))
