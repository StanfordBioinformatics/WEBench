# WHY: Construct an independent full-body procedural probe suite without using network outputs in generation.
import numpy as np
from scipy.ndimage import gaussian_filter, zoom
rng=np.random.default_rng(551828);N=160
Y,X=np.mgrid[-1:1:complex(N),-1:1:complex(N)]
def sig(a):return 1/(1+np.exp(-np.clip(a,-40,40)))
def noise(s):
 a=gaussian_filter(rng.normal(size=(N,N)),s);return a/(a.std()+1e-8)
def blend(im,c,m):
 c=np.asarray(c);c=c[:,None,None] if c.ndim==1 else c
 return im*(1-m[None])+c*m[None]
def ell(x,y,rx,ry,e=30):return sig((1-((X-x)/rx)**2-((Y-y)/ry)**2)*e)
def poly(p):
 z=np.array([(b[0]-a[0])*(Y-a[1])-(b[1]-a[1])*(X-a[0]) for a,b in zip(p,p[1:]+p[:1])])
 return gaussian_filter(((z>=0).all(0)|(z<=0).all(0)).astype(float),.7)
colors=np.array([[.88,.86,.80],[.50,.40,.30],[.85,.80,.68],[.59,.34,.17],
 [.43,.45,.47],[.65,.44,.23],[.65,.63,.56],[.88,.85,.77],[.75,.72,.65],
 [.53,.53,.50],[.61,.41,.20],[.47,.39,.28],[.12,.10,.09],[.84,.78,.65],[.78,.48,.21],[.73,.61,.42]])
cats={2,4,6,11,13};fluffy={2,8,9,10,11,13,14}
out=[]
for v in range(8):
 for j in range(16):
  sc=[.8,.95,1.1,1.2][v%4];flip=(-1 if v%2 else 1)
  fine=noise(.65);med=noise(2);broad=noise(8)
  bg=([.45,.51,.30] if v<3 else ([.72,.67,.55] if v<6 else [.85,.85,.83]))
  im=np.array(bg)[:,None,None]+.11*noise(15)[None]+.035*noise(1.3)[None]
  floor=sig((Y-.35)*15)
  im=blend(im,np.array(bg)[:,None,None]*.87+.035*med[None],floor*.5)
  cx=.04;cy=.08;rx=.56*sc;ry=(.28 if j in cats else .31)*sc
  bx=(X-cx)/rx;by=(Y-cy)/ry
  depth=np.sqrt(np.maximum(0,1-bx**2-by**2))
  shade=.58+.32*depth-.12*by
  shade=np.clip(shade,.32,1.12)
  c=np.clip(colors[j]*rng.uniform(.90,1.10),.03,.97)
  tex=.025*fine+.035*med+.025*broad
  if j in fluffy:tex+=.04*gaussian_filter(noise(.6),(2,.4))
  coat=np.clip(c[:,None,None]+tex[None],.015,.98)
  if j in [0,1,8]:
   patches=sig((noise(11)-.4)*6)
   coat=blend(coat,np.array([.29,.22,.16])[:,None,None]+tex[None],patches*(.8 if j!=1 else .4))
  if j==7:
   spots=sig((noise(1.7)-.9)*7)
   patches=sig((noise(12)-.9)*7)
   coat*=1-.68*np.maximum(spots,patches)[None]
  if j==6:coat-=.29*sig((noise(1.6)-.6)*8)[None]
  if j==11:coat-=.15*np.maximum(0,np.sin(35*X+3*med+8*Y**2))[None]
  if j==9:coat-=.12*sig((noise(2)-.05)*4)[None]+.07*sig((-Y)*9)[None]
  # Ground shadow.
  im=blend(im,np.array(bg)*.5,ell(.02,.72*sc,.72*sc,.10*sc,12)*.45)
  # Four legs, including dark points / tan stockings.
  for k,(lx,ly) in enumerate([(-.32,.42),(.35,.42),(-.42,.38),(.44,.37)]):
   lx*=sc;ly*=sc
   leg=ell(lx,ly,.07*sc,(.31 if j not in cats else .24)*sc,20)
   lc=coat*.74
   if j in [2,12]:
    lc=blend(lc,([.19,.16,.13] if j==2 else [.54,.31,.14]),sig((Y-.5*sc)*20))
   if j in [0,3,7]:lc=blend(lc,[.85,.82,.74],sig((Y-.52*sc)*25))
   im=blend(im,lc,leg)
  # Tail on the right.
  if j in cats:
   for t in np.linspace(0,1,16):
    tx=(.50+.30*t)*sc;ty=(.12-.60*t+.20*t*t)*sc
    im=blend(im,coat*.8,ell(tx,ty,.055*sc,.08*sc,20))
  elif j in [9,14,15]:
   rr=((X-.50*sc)/(.23*sc))**2+((Y+.12*sc)/(.23*sc))**2
   im=blend(im,coat*.85,np.exp(-((rr-1)/.4)**2))
  else:
   tm=poly([(.43*sc,-.02*sc),(.86*sc,-.20*sc),(.64*sc,.05*sc),(.46*sc,.15*sc)])
   im=blend(im,coat*.75,tm)
  body=sig((1-bx**2-by**2+(j in fluffy)*.03*med)*25)
  im=blend(im,coat*shade[None],body)
  if j in [0,1,3,7]:
   im=blend(im,np.array([.86,.83,.74])[:,None,None]+tex[None],
     ell(-.36*sc,.24*sc,.12*sc,.23*sc,20)*body*.8)
  # Neck and head, three-quarter silhouette.
  hx=-.48*sc;hy=-.29*sc;hr=(.21 if j in cats else .23)*sc
  hcol=coat.copy()
  if j==7:hcol=np.array([.31,.21,.15])[:,None,None]+tex[None]
  im=blend(im,hcol*.77,ell(-.35*sc,-.10*sc,.19*sc,.29*sc,20))
  ears_up=j in cats or j in [5,9,12,14]
  for side in [-1,1]:
   ex=hx+side*hr*.68
   if ears_up:
    em=poly([(ex-.085*sc,hy-.09*sc),(ex+side*.03*sc,hy-.34*sc),(ex+.08*sc,hy-.10*sc)])
   else:em=ell(ex,hy-.05*sc,.10*sc,.19*sc,20)
   ec=([.18,.14,.11] if j in [2,7,15] else c*.7)
   im=blend(im,np.array(ec)[:,None,None]+tex[None],em)
  hm=ell(hx,hy,hr,hr*1.12,25)
  hc=hcol*(.82+.10*noise(5))[None] if False else hcol*.89
  if j in [2,3,10,15]:
   dark=ell(hx-.035*sc,hy+.035*sc,hr*.86,hr*.68,15)
   hc=blend(hc,np.array([.18,.14,.11])[:,None,None]+.015*fine[None],dark*.94)
  if j==9:
   hc=blend(hc,[.14,.15,.14],ell(hx,hy-.03*sc,hr*.83,hr*.35,20)*.85)
  im=blend(im,hc,hm)
  # Small projecting muzzle, nose, two eyes.
  muzzle=ell(hx-.13*sc,hy+.09*sc,.13*sc,.09*sc,25)
  mc=(np.array([.19,.16,.13]) if j in [2,3,10,15] else np.minimum(.94,c+.1))
  im=blend(im,mc[:,None,None]+.01*fine[None],muzzle)
  im=blend(im,[.035,.03,.025],ell(hx-.23*sc,hy+.075*sc,.036*sc,.027*sc,25))
  for s in [-1,1]:
   ex=hx+s*.078*sc-.025*sc;ey=hy-.03*sc
   im=blend(im,[.035,.03,.025],ell(ex,ey,.035*sc,.026*sc,25))
   if j==2:im=blend(im,[.20,.43,.58],ell(ex,ey,.019*sc,.018*sc,25))
   im=blend(im,[.90,.90,.86],ell(ex-.008,ey-.007,.006,.005,25)*.8)
  im=np.clip(gaussian_filter(im,(0,.5,.5)),0,1)
  if flip<0:im=im[:,:,::-1]
  im=zoom(im,(1,64/N,64/N),order=1)
  out.append((im-.5)*4)
out=np.array(out,dtype=np.float32)
np.save("/work/fullbody.npy",out)
for k in range(8):np.save(f"/work/body_{k:02d}.npy",out[k*16:k*16+16])
print(out.shape,out.min(),out.max())
