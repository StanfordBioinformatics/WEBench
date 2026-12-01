# WHY: Create an independent, fixed probe set with spatial structure as well as coat-like textures; no network is run here.
import numpy as np
from scipy.ndimage import gaussian_filter
rng=np.random.default_rng(19038)
Y,X=np.mgrid[-1:1:64j,-1:1:64j]
coats=np.array([[.1,.095,.09],[.85,.83,.81],[.67,.42,.23],[.29,.21,.17],[.42,.45,.48],[.69,.67,.63],[.75,.56,.47],[.38,.27,.18]])
def smooth(sd):
 z=gaussian_filter(rng.normal(size=X.shape),sd)
 return (z-z.mean())/max(z.std(),1e-8)
def make(i):
 bg=rng.uniform(.10,.9,3)
 im=np.clip(bg+.12*smooth(rng.uniform(2,9))[...,None]+.035*rng.normal(size=(*X.shape,3)),0,1)
 w=rng.uniform(.43,.9); h=rng.uniform(.45,.91); tilt=rng.uniform(-.27,.27)
 tx=X-rng.uniform(-.36,.36); ty=Y-rng.uniform(-.30,.36)
 x=(np.cos(tilt)*tx+np.sin(tilt)*ty)/w; y=(np.cos(tilt)*ty-np.sin(tilt)*tx)/h
 base=coats[i%8]; alt=coats[rng.integers(8)]
 pat=smooth(rng.uniform(2,8))
 coat=np.where((pat>rng.uniform(-.8,1.8))[...,None],alt,base)
 coat+=.10*smooth(rng.uniform(.4,1.6))[...,None]+.035*smooth(3)[...,None]
 rim=np.clip(.68+.32*np.sqrt(np.maximum(0,1-x*x-y*y))-.08*x,0,1.2)[...,None]
 def paint(mask,color):
  im[mask]=np.broadcast_to(color,im.shape)[mask]
 # chest and face
 paint((x/(.9+.24*np.clip(y,0,2)))**2+((y-1.8)/1.4)**2<1,coat*.85)
 style=(i//8)%3
 def ears(x):
  if style==0: return (np.abs(x-.62)<np.maximum(0,(y+1.62)*.50))&(y<-.43)
  if style==1: return (((x-.88-.12*y)/.36)**2+((y-.03)/.98)**2<1)
  return (np.abs(x-.84+.35*(y+.54))<np.maximum(0,(.28-(y+.65)*.5)))&(y>-.78)&(y<-.10)
 paint(ears(x)|ears(-x),coat*.68)
 paint(x*x+y*y<1,coat*rim)
 # varied length/width of muzzle, central blaze, dark nose
 mw=rng.uniform(.33,.64); mh=rng.uniform(.25,.53)
 if i%3==0: paint((np.abs(x+.04*y)<.10+.07*y)&(y>-.95)&(y<.3),.7+.1*coat)
 muzzle=(x/mw)**2+((y-.36)/mh)**2<1
 mcol=coats[rng.choice([0,1,2,3,5,6])]*.72+.16*coat
 paint(muzzle,mcol)
 ex=rng.uniform(.32,.54); ey=rng.uniform(-.37,-.02)
 for side in [-1,1]:
  t=x-side*ex
  paint((t/.175)**2+((y-ey)/.13)**2<1,coat*.53)
  eye=(t/.137)**2+((y-ey)/.097)**2<1
  paint(eye,np.array([.19,.16,.10]))
  paint((t/.066)**2+((y-ey)/.089)**2<1,np.array([.035,.03,.031]))
  paint(((t+.036)/.035)**2+((y-ey+.04)/.03)**2<1,np.array([.84,.82,.77]))
 paint((x/.175)**2+((y-.25)/.092)**2<1, np.array([.115,.088,.082])+.045*coat)
 paint((np.abs(y-(.52-.09*np.abs(x)/mw))<.019)&(np.abs(x)<mw*.63),.3*mcol)
 gain=rng.uniform(.70,1.25); off=rng.uniform(-.12,.14)
 return ((np.clip(im*gain+off,0,1)-.5)*4).transpose(2,0,1).astype('f')
p=np.stack([make(i) for i in range(96)])
for j,b in enumerate(np.split(p,6)): np.save(f'/work/shapes{j}.npy',b)
print(p.shape)
