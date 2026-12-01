# WHY: Compose signed class-contrast directions backwards through spatial kernels and inspect coarse brightness/color contrasts.
import numpy as np
from scipy import ndimage
C=W['fc2_w']-W['fc2_w'].mean(axis=0)
D=(C@W['fc1_w'])[:,:,None,None]
def spread(A,K,s=(1,1),d=(1,1)):
 n,o,h,w=A.shape
 _,i,kh,kw=K.shape
 y=np.zeros((n,i,(h-1)*s[0]+1+(kh-1)*d[0],(w-1)*s[1]+1+(kw-1)*d[1]))
 for a in range(kh):
  for b in range(kw):
   start,end=a*d[0],b*d[1]
   y[:,:,start:start+s[0]*h:s[0],end:end+s[1]*w:s[1]]+=np.einsum('nohw,oi->nihw',A,K[:,:,a,b],optimize=True)
 return y
D=spread(spread(D,W['conv6_w']),W['conv5_w'])
K=np.zeros((96,96,3,3))
for g in range(4): K[g*24:(g+1)*24,g*24:(g+1)*24]=W['conv4_w'][g*24:(g+1)*24]
K[np.arange(96),np.arange(96),1,1]+=1
D=spread(D,K)
D=spread(spread(D.repeat(2,2).repeat(2,3)*.25,W['conv3_w'],d=(2,2)),W['conv2_w'],s=(2,2))
D=spread(D,W['conv1_w'],s=(2,2))
np.save('/work/weighttmpl',D)
print('shape',D.shape)
np.set_printoptions(precision=2,suppress=True)
def colorvals(t):
 rgb=t.sum((2,3))
 k=np.array([[1,1,1],[1,-.5,-.5],[.5,.5,-1],[0,1,-1]]).T
 vals=rgb@k
 return vals/np.std(vals,axis=0)
print('summed brightness, redness, yellowness, green-v-blue',colorvals(D))
def block(t,y,x):
 h,w=t.shape[-2:]
 return np.stack([b.mean(axis=-1) for b in np.array_split(np.stack([a.mean(axis=-2) for a in np.array_split(t,y,axis=-2)],axis=-2),x,axis=-1)],axis=-1)
v=block(D,9,9)
r=v[:,0]-.5*v[:,1]-.5*v[:,2]
l=v.mean(axis=1)
for n in range(12):
 print(n,'       brightness  | redness')
 for a,b in zip(l[n],r[n]):
  vis=lambda v,s: ''.join(' .:-=+*#%@'[i] for i in np.clip((v/s*2+4.5).astype(int),0,9))
  print(vis(a,np.std(l[n])),' | ',vis(b,np.std(r[n])))
