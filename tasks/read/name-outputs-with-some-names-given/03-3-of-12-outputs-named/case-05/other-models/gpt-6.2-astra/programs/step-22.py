# WHY: Measure cross-class cosine similarity of regions in spatial kernel backprojections, distinguishing body, upper patch and flanks.
exec(open('/work/rw.py').read());exec(open('/work/inv.py').read());exec(open('/work/att.py').read())
import numpy as np
np.set_printoptions(precision=2,suppress=True,linewidth=180)
src=r'''
def localbank(W,l=3,ex=.14):
 wt=bank(W,ex,ex1=0)
 v=poolseed(wt,W,pre=.17,ac=.15)
 x=v[:,:,None,None]
 for j in range(6,l,-1):
  x-=.8*x.mean(0)
  x=np.maximum(0,x)+.3*np.minimum(x,0)
  x=pull(x,wt[j],d=2 if j==3 else 1,group=4 if j==4 else 1)
  if j==4 and l<3:x=np.repeat(np.repeat(x,2,2),2,3)/4
 return x
def zones(Z):
 # average roughly one spatial step around each region center
 h,w=Z.shape[-2:]
 y,x=np.meshgrid(np.arange(h)-h//2,np.arange(w)-w//2,indexing='ij')
 sc={2:4.,3:8.,4:8.}.get(3)
 if h>12: sc=4.
 xx=abs(x*sc); yy=y*sc
 idx=[];reg=[]
 for k,(b,a,dx,dy) in {'T':(-21,0,8,7),'U':(-10,0,9,6),'M':(1,0,8,6),'D':(13,0,8,6),'B':(23,0,9,6),'t':(-16,22,7,8),'s':(1,22,7,9),'b':(18,21,7,7)}.items():
  mask=np.exp(-.5*((xx-a)**2/dx**2+(yy-b)**2/dy**2));reg.append((Z*mask).sum((2,3))/mask.sum());idx.append(k)
 return np.stack(reg,1),idx
def partfeat(W,layer,whiten=.2):
 z=localbank(W,layer)
 z-=z.mean(0)
 # attenuate global modes common to many motifs
 f=z.transpose(0,2,3,1).reshape(-1,z.shape[1])
 C=f.T@f
 s,e=np.linalg.eigh(C)
 z=(((z.transpose(0,2,3,1)@e)*(s/s.mean()+.35)**-whiten)@e.T).transpose(0,3,1,2)
 reg,idx=zones(z)
 return reg/np.maximum(1e-10,np.linalg.norm(reg,axis=-1,keepdims=True)),idx
'''
open('/work/parts.py','w').write(src);exec(src)
feat=[]
for l in (2,3,4):
 f,idx=partfeat(W,l)
 feat.append(f)
F=np.concatenate(feat,-1)/len(feat)**.5
G=np.einsum('uri,vsi->urvs',F,F)
for u in [0,2,3,4,5,6,9,10]:
 print('unit',u, ' nearest motifs among OTHER units (T,U,M,D,B: top to bottom at center, t,s,b: flanks)')
 for r,k in enumerate(idx):
  m=G[u,r].copy()
  m[u]=-2
  # rank units by their best-local agreement
  I=m.max(1).argsort()[-4:][::-1]
  print(k, ' '.join('%2d%s:%+.2f'%(i,idx[m[i].argmax()],m[i].max()) for i in I))
