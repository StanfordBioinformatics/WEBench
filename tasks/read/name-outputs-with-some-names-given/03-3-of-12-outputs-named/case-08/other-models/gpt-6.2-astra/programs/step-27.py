# WHY: Trace spatial structure of class directions via transposed weight products; retain layouts of the spatial taps.
s=r'''
import numpy as np
from scipy.ndimage import gaussian_filter as gf
def cen(t):
 return t-t.mean(axis=0,keepdims=True)
def back(t,k,stride=1,dil=1):
 n,o,h,w=t.shape
 oo,c,kh,kw=k.shape
 out=np.zeros((n,c,(h-1)*stride+1+(kh-1)*dil,(w-1)*stride+1+(kw-1)*dil))
 for y in range(kh):
  for x in range(kw):
   z=np.einsum('nohw,oc->nchw',t,k[:,:,y,x],optimize=True)
   out[:,:,y*dil:y*dil+h*stride:stride,x*dil:x*dil+w*stride:stride]+=z
 return out
def proj(mode):
 def gate(t):
  if mode=='lin':return t
  if mode=='pos': return t.clip(0)
  if mode=='ctr': return cen(t).clip(0)
 d=cen(W['fc2_w'])
 d=gate(d) @ W['fc1_w']
 d=back(gate(d)[:,:,None,None],W['conv6_w'])
 d=back(gate(d),W['conv5_w'])
 M=np.zeros((96,96,3,3))
 for g in range(4):
  z=slice(g*24,24*g+24);M[z,z]=W['conv4_w'][z]
 M[:,:,1,1]+=np.eye(96)
 d=back(gate(d),M)
 # Use a uniformly distributed pool transpose in this aggregate filter.
 d=gate(d).repeat(2,axis=2).repeat(2,axis=3)*.25
 d=back(d,W['conv3_w'],dil=2)
 d=back(gate(d),W['conv2_w'],stride=2)
 # Summed weight given to each first-layer filter.
 np.save('/work/'+mode+'c1.npy',d.sum((2,3)))
 return back(gate(d),W['conv1_w'],stride=2)
for mode in ['ctr','pos','lin']:
 t=proj(mode)
 np.save('/work/'+mode+'tmpl.npy',t)
print('full effective filter shapes:',t.shape)
'''
open('/work/back.py','w').write(s)
exec(s)
t=np.load('/work/ctrtmpl.npy');t-=t.mean(0)
np.set_printoptions(precision=2,suppress=True)
# Luminance/carrier, fuzzy edges and light/dark structures in the central field.
t=gf(t,(0,0,2.4,2.4)).mean(1)[:,::4,::3]
chars=' .:-=+*#%@'
for group in [[1,2,7,8],[0,4,9,11]]:
 print(' | '.join(str(i).center(t.shape[2]) for i in group))
 ims=[((t[i]/(np.std(t[i])*2.35)+1)*4.9).astype(int).clip(0,9) for i in group]
 for row in range(t.shape[1]):
  print(' | '.join(''.join(chars[c] for c in im[row]) for im in ims))
