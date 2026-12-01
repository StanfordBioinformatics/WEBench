
import numpy as np
from scipy import ndimage
def spread(A,K,s=(1,1),d=(1,1)):
 n,o,h,w=A.shape
 _,i,kh,kw=K.shape
 y=np.zeros((n,i,(h-1)*s[0]+1+(kh-1)*d[0],(w-1)*s[1]+1+(kw-1)*d[1]))
 for a in range(kh):
  for b in range(kw):
   start,end=a*d[0],b*d[1]
   y[:,:,start:start+s[0]*h:s[0],end:end+s[1]*w:s[1]]+=np.einsum('nohw,oi->nihw',A,K[:,:,a,b],optimize=True)
 return y
def back(W,p=0,ctr=0,last=None,include_early=False):
 # Construct discriminative directions by multiplying weight tensors; no image argument.
 def gate(D):
  if ctr:
   D=D-D.mean(axis=0,keepdims=True)*ctr
  return (D.clip(min=0) - (1-p)*(-D).clip(min=0))
 C=W['fc2_w']-W['fc2_w'].mean(0)
 F=(gate(C)@W['fc1_w'])[:,:,None,None]
 D=spread(spread(gate(F),W['conv6_w']),W['conv5_w']) if p==0 and not ctr else spread(gate(spread(gate(F),W['conv6_w'])),W['conv5_w'])
 G=np.zeros((96,96,3,3))
 for g in range(4): G[24*g:24*g+24,24*g:24*g+24]=W['conv4_w'][24*g:24*g+24]
 G[np.arange(96),np.arange(96),1,1]+=1.
 D=spread(gate(D),G)
 D=spread(gate(D.repeat(2,2).repeat(2,3)*.25),W['conv3_w'],d=(2,2))
 D=spread(gate(D),W['conv2_w'],s=(2,2))
 if include_early:return D
 return spread(gate(D),W['conv1_w'] if last is None else last,s=(2,2))
def smooth(D,s=3):
 return ndimage.gaussian_filter(D,(0,)*(D.ndim-2)+(s,s))
def block(t,y,x):
 return np.stack([b.mean(axis=-1) for b in np.array_split(np.stack([a.mean(axis=-2) for a in np.array_split(t,y,axis=-2)],axis=-2),x,axis=-1)],axis=-1)
