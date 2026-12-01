# WHY: Build independent synthetic materials, textures and illumination for controlled visual probes.
p=r'''
import numpy as np
from scipy.ndimage import gaussian_filter as gf, map_coordinates as mapc
from functools import lru_cache
N=128
yp,xp=np.mgrid[:N,:N]
u=(xp+.5)/N-.5
v=(yp+.5)/N-.5
def ss(t):
 t=np.clip(t,0,1);return t*t*(3-2*t)
def sstep(a,b,t):return ss((t-a)/(b-a))
def mix(a,b,t):
 t=np.asarray(t)[...,None]
 return a*(1-t)+b*t
def col(s):return np.array(s)/255.
COL=dict(slate=col((91,98,106)), ash=col((155,151,143)), charcoal=col((54,52,50)), cream=col((223,207,172)), 
         gold=col((211,171,113)), red=col((184,119,65)), liver=col((95,72,58)), snow=col((228,225,218)),
         silver=col((170,169,160)), blue=col((112,123,134)), tawny=col((166,131,92)), sand=col((194,171,133)))
def cval(c):return COL[c] if isinstance(c,str) else np.array(c)
def ell(x,y,cx,cy,rx,ry):return np.sqrt(((x-cx)/rx)**2+((y-cy)/ry)**2)
def gaussian(x,y,cx,cy,rx,ry):return np.exp(-.5*ell(x,y,cx,cy,rx,ry)**2)
def gradientnoise(r,s):
 a=gf(r.normal(size=(N,N)),s,mode='reflect')
 return (a-a.mean())/max(1e-8,a.std())
@lru_cache(maxsize=5)
def scene(seed,scale=None):
 r=np.random.default_rng(seed)
 bgid=seed%4
 if scale is None: scale=r.uniform(3.0,4.25)
 shiftx=r.uniform(-.15,.15);shifty=r.uniform(-.02,.27)
 theta=r.uniform(-.13,.13)
 X=(u*scale+shiftx);Y=(v*scale+shifty)
 x=X*np.cos(theta)+Y*np.sin(theta); y=-X*np.sin(theta)+Y*np.cos(theta)
 fine=r.normal(size=(N,N))
 n1=gradientnoise(r,.8); n2=gradientnoise(r,2.2); n3=gradientnoise(r,4.5); n4=gradientnoise(r,9)
 # Longitudinal and radiating streaks, layered like hair grain.
 ny=gradientnoise(r,(3.6,.68))
 nx=gradientnoise(r,(1.7,.55))
 noise=r.normal(size=(N,N))
 dx=np.tanh(x*2)*2.4+.6*np.sin(y*2); dy=1.6+1.5*np.tanh((y+.5)*2)
 tnoise=sum(mapc(noise,[yp+dy*t,xp+dx*t],order=1,mode='reflect') for t in [-1.5,-1,-.5,0,.5,1,1.5])
 tnoise=(tnoise-tnoise.mean())/tnoise.std()
 smooth=gradientnoise(r,18)
 low=gradientnoise(r,8);mid=gradientnoise(r,3);leaves=gradientnoise(r,1)
 if bgid in (1,3):
  light=col((144,156,111)) if bgid==1 else col((136,150,87))
  shadow=col((67,80,53)) if bgid==1 else col((74,73,44))
  bg=mix(shadow,light,ss(.54+.22*smooth+.16*low+.11*mid+.04*leaves))
  if bgid==1:
   sky=ss(.61-2.4*(v+.31)+.31*smooth+.15*mid+.09*leaves)
   bg=mix(bg,col((191,204,208)),sky)
  else:
   trunk=ss(.92-5*np.abs(u+.30+.05*v)+.11*low)
   bg=mix(bg,col((101,95,76)),trunk*.6)
 else:
  wall=col((191,166,139)) if bgid==0 else col((156,166,168))
  furnishing=col((107,86,74)) if bgid==0 else col((110,109,122))
  panel=ss(4.3*(v-.08-.20*u)+.5*smooth+.26*low)
  bg=mix(wall,furnishing,panel)
  # out-of-focus vertical features and indirect window light
  bg+=((.064*np.tanh(np.sin(9.1*u+1.0*v)*3)+.036*low+.012*mid+.040*smooth)*(1-.65*panel))[...,None]
 bg+= (.011*leaves+.025*(1-panel) if False else .012*leaves)[...,None]
 lightx=r.uniform(-.68,-.18)*r.choice([-1.,1.]);lighty=r.uniform(-.8,-.35)
 lightz=(1-lightx**2*.6-lighty**2*.6)**.5
 wb=np.array([r.uniform(.97,1.06),1.,r.uniform(.94,1.035)])
 return locals()
def material(s,c,pattern,part,x,y,long=0):
 # Coat markings are independent of head shape.
 n1,n2,n3,n4=[s[i] for i in ['n1','n2','n3','n4']]
 base=np.broadcast_to(cval(c),(N,N,3)).copy()
 if pattern in ('spot','tabby'):
  gx=x/.27+.21*n3+.18*np.sin(2*y);gy=y/.22+.24*gx+.16*n2
  disk=np.sqrt((gx-np.round(gx))**2+1.45*(gy-np.round(gy))**2)
  spot=sstep(.36,.19,disk)*ss(.92+.3*n4)
  if part=='head':
   wave=np.cos(23*(abs(x)+.24*np.sin(3*(y+.3))+.06*y)+.33*n3)
   fore=(sstep(.22,.81,wave)*ss((-y-.18)*3))
   wave2=np.cos(34*(y+.08+.51*abs(x))+.4*n3)
   cheeks=sstep(.38,.85,wave2)*ss((abs(x)-.37)*4)*ss((y+.11)*4)
   spot=np.maximum(spot*.28,np.maximum(fore,cheeks))
  base=mix(base,base*.24,spot*.9)
 elif pattern=='brindle':
  stripe=sstep(-.1,.75,np.sin(27*(x+.5*y)+.87*n3+.45*n2))
  base=mix(base,base*.28,stripe*ss(.70+.25*n4))
 elif pattern=='pied':
  patch=ss((n4+.24*n3+.09*n2+.3)*3)
  base=mix(col((224,219,206)),base*.89,patch)
 elif pattern=='roan':
  patch=ss((n4+.21*n3-.26)*3)
  fleck=ss((n1+.54*n2-.06)*1.4)
  base=mix(mix(col((222,217,205)),base,.17+.69*fleck),base,patch)
 elif pattern=='tick':
  base=mix(base,base*.28,ss((n1+.7*n2-.65)*1.7))
 # Smooth variation and anisotropic grain, not just RGB noise.
 tex=(.027+.023*long)*n3+.024*n4+(.024+.05*long)*s['ny']+(.040+.035*long)*s['tnoise']+.026*n1+.024*s['fine']
 return np.clip(base*(1+tex[...,None])+(.014*(s['tnoise']+.6*n1))[...,None],0,1)
def shade(s,X,Y):
 z=np.sqrt(np.maximum(0,1-X*X-Y*Y))
 d=X*s['lightx']+Y*s['lighty']+z*s['lightz']
 return np.clip(.79+.26*d+.045*z,.56,1.18)
def finish(s,im):
 im=np.clip(im*s['wb']*(.99+.016*s['n4'][...,None]),0,1)
 im=gf(im,(.52,.52,0)).reshape(64,2,64,2,3).mean((1,3))
 return (4*im.transpose(2,0,1)-2).astype('float32')
'''
open('/work/draw.py','w').write(p)
