# WHY: Create an independent fixed suite of shaded procedural animal heads using general breed morphology.
import numpy as np
from scipy.ndimage import gaussian_filter
rng=np.random.default_rng(92441);N=160
Y,X=np.mgrid[-1:1:complex(N),-1:1:complex(N)]
def sig(x):return 1/(1+np.exp(-np.clip(x,-40,40)))
def n(s):
 a=gaussian_filter(rng.normal(size=(N,N)),s);return a/(a.std()+1e-9)
def ell(x,y,rx,ry,e=35):return sig((1-((X-x)/rx)**2-((Y-y)/ry)**2)*e)
def blend(im,c,m):
 c=np.asarray(c);c=c[:,None,None] if c.ndim==1 else c
 return im*(1-m[None])+c*m[None]
def tri(p):
 z=np.array([(b[0]-a[0])*(Y-a[1])-(b[1]-a[1])*(X-a[0]) for a,b in zip(p,p[1:]+p[:1])])
 return gaussian_filter(((z>=0).all(0)|(z<=0).all(0)).astype(float),.8)
def sphere(cx,cy,rx,ry,depth):
 xx=(X-cx)/rx;yy=(Y-cy)/ry
 zz=np.sqrt(np.maximum(0,1-xx**2-yy**2))
 nx=xx/rx;ny=yy/ry;nz=zz/depth
 norm=np.sqrt(nx**2+ny**2+nz**2)+1e-6
 light=np.maximum(0,(-.45*nx-.7*ny+.8*nz)/norm/1.154)
 return .36+.68*light+.06*zz,zz
coats=np.array([[.88,.86,.80],[.49,.41,.34],[.82,.77,.65],[.55,.33,.18],
 [.43,.44,.46],[.63,.44,.27],[.61,.59,.54],[.35,.24,.17],
 [.76,.73,.66],[.52,.52,.49],[.58,.38,.20],[.45,.37,.26],
 [.12,.10,.09],[.81,.75,.64],[.76,.47,.19],[.70,.58,.41]])
cats={2,4,6,11,13};fluffy={2,8,9,10,11,13,14}
out=[]
for v in range(8):
 for j in range(16):
  cx=rng.uniform(-.07,.07);cy=rng.uniform(-.06,.06);sc=rng.uniform(.88,1.07)
  hx=([.57,.52,.48,.50,.56,.42,.47,.46,.49,.53,.55,.48,.42,.57,.49,.54][j])*sc
  hy=([.58,.60,.57,.65,.56,.59,.59,.65,.62,.61,.66,.64,.61,.55,.61,.56][j])*sc
  fine=n(.55);mid=n(2);broad=n(8);smooth=n(20)
  c=np.clip(coats[j]*rng.uniform(.88,1.12),.04,.95)
  if j in [0,1,5,8,13] and v%3==2:c=np.clip(c*.5+.08,.05,.95)
  bg=np.array([.32,.38,.25]) if v%2==0 else np.array([.49,.43,.35])
  im=np.clip(bg[:,None,None]+.14*smooth[None]+.035*mid[None],0,1)
  shade,zz=sphere(cx,cy,hx,hy,.45)
  fur=.02*fine+.035*mid+.025*broad
  if j in fluffy:
   radial=np.arctan2(Y-cy,X-cx)
   fur+=.035*np.sin(radial*75+3*n(2))+.025*n(.9)
  facecol=np.clip(c[:,None,None]+fur[None],.01,1)*shade[None]
  bodycol=np.clip(c[:,None,None]+fur[None],.01,1)*.8
  if j==7:
   spots=sig((n(1.2)-1.0)*5)
   bodycol=np.ones_like(facecol)*np.array([.85,.83,.76])[:,None,None]*(1-.65*spots[None])
  if j in [0,3,9]:
   bib=ell(cx,.88,hx*.75,.50,15)
   bodycol=blend(bodycol,np.array([.79,.77,.69])[:,None,None]+fur[None],bib)
  im=blend(im,bodycol,ell(cx,.96,hx*1.3,.78,15))
  for side in [-1,1]:
   ex=cx+side*hx*.78
   upright=j in cats or j in [5,9,12,14] or (j==1 and v%2==0)
   earc=c*.7
   if j in [2,7,15]:earc=np.array([.20,.16,.13])
   if upright:
    eh=(.28 if j in cats else .4)*sc
    em=tri([(ex-side*.20,cy-hy*.55),(ex+side*.12,cy-hy*.78-eh),(ex+side*.23,cy-hy*.25)])
    im=blend(im,earc[:,None,None]+fur[None],em)
    inner=tri([(ex-side*.08,cy-hy*.62),(ex+side*.10,cy-hy*.80-eh*.7),(ex+side*.14,cy-hy*.42)])
    im=blend(im,[.37,.25,.22],inner*.65)
   else:
    ey=cy-.23 if j!=15 else cy-.38
    im=blend(im,earc[:,None,None]+fur[None],ell(cx+side*hx*.90,ey,.18*sc,.35*sc,18))
  r=((X-cx)/hx)**2+((Y-cy)/hy)**2
  fm=sig((1-r+(j in fluffy)*(.045*mid+.025*fine))*25)
  if j==0:
   patch=ell(cx+(-1 if v%2 else 1)*hx*.52,cy-.25,hx*.45,hy*.48,12)
   facecol=blend(facecol,np.array([.33,.24,.17])[:,None,None]*shade[None],patch*.85)
  if j in [1,3,7]:
   if v%2==0:
    blaze=np.exp(-((X-cx)/.085)**2)
    facecol=blend(facecol,np.array([.83,.79,.70])[:,None,None]*shade[None],blaze*.85)
  if j==2:
   mask=ell(cx,cy-.03,hx*.95,hy*.84,7)
   facecol=blend(facecol,np.array([.22,.18,.15])[:,None,None]*shade[None]+.015*fine[None],mask*.95)
  if j in [3,10,15]:
   mask=ell(cx,cy+hy*.39,hx*.78,hy*.48,10)
   facecol=blend(facecol,np.array([.14,.12,.10])[:,None,None]*shade[None]+.015*fine[None],mask*.95)
  if j==9:
   facecol-=.16*np.maximum(0,np.sin(np.arctan2(Y-cy,X-cx)*35+mid))[None]
   mask=ell(cx,cy-hy*.19,hx*.88,hy*.32,10)
   facecol=blend(facecol,np.array([.16,.17,.16])[:,None,None]*shade[None],mask*.75)
  if j in [6,11]:
   if j==6:
    pat=sig((n(1.4)-.8)*7)*.23
   else:pat=np.maximum(0,np.sin(32*(X-cx)+mid*2+6*(Y-cy)**2))*.14
   facecol-=pat[None]
   forehead=ell(cx,cy-hy*.5,hx*.65,hy*.25,8)
   facecol-=.08*np.cos((X-cx)*26)[None]*forehead[None]
  if j==8:
   pat=sig((n(10)-.7)*5)
   facecol*=1-.75*pat[None]
  if j==12:
   for s in [-1,1]:
    facecol=blend(facecol,[.52,.29,.12],ell(cx+s*hx*.45,cy-hy*.32,.13,.07,20))
  im=blend(im,facecol,fm)
  # Raised muzzle and chin.
  mu=c*.95+.04
  if j in [2,3,10,15]:mu=np.array([.18,.15,.12])
  if j==12:mu=np.array([.48,.27,.11])
  if j in [0,1,6,9,11]:mu=np.minimum(.94,c+.20)
  my=cy+hy*(.40 if j in cats else .43)
  mx=hx*(.48 if j in cats else .58);mry=hy*(.20 if j in cats else .28)
  sh,_=sphere(cx,my,mx,mry,.23)
  mm=ell(cx,my,mx,mry,17)
  im=blend(im,mu[:,None,None]*sh[None]+.015*fine[None],mm*.92)
  # Eye sockets with anatomically smaller eyes and brow shading.
  ey=cy-hy*.15
  for s in [-1,1]:
   ex=cx+s*hx*.43
   if j==9:
    im=blend(im,np.array([.73,.72,.65])[:,None,None]*shade[None],ell(ex,ey,.15,.11,20)*.75)
   im=blend(im,c*.45,ell(ex,ey-.025,.135,.055,20)*.65)
   im=blend(im,[.035,.03,.025],ell(ex,ey,.087,.049,30))
   iris=([.20,.39,.55] if j==2 else ([.55,.38,.14] if j in cats else [.20,.15,.08]))
   im=blend(im,iris,ell(ex,ey,.046,.038,30))
   im=blend(im,[.018,.017,.015],ell(ex,ey,.022 if j not in cats else .012,.032,30))
   im=blend(im,[.88,.90,.91],ell(ex-.015,ey-.012,.010,.009,30)*.8)
  ny=my-.01
  ns=.075 if j in cats else .105
  im=blend(im,[.06,.05,.04],ell(cx,ny,ns,ns*.56,30))
  im=blend(im,[.27,.25,.23],ell(cx-.02,ny-.018,ns*.5,.012,30)*.6)
  mouth=np.exp(-((Y-(ny+.08+.16*np.abs(X-cx)))/.009)**2)*np.exp(-((X-cx)/.18)**6)
  im=blend(im,[.08,.07,.06],mouth*.65)
  if j==15:
   wrinkle=ell(cx,cy-.28,hx*.56,.12,15)-ell(cx,cy-.27,hx*.52,.10,15)
   im=blend(im,c*.55,np.clip(wrinkle,0,1)*.55)
  # Hairline shading, camera blur, and a small sensor-grain component.
  im=np.clip(gaussian_filter(im,(0,.65,.65))+.004*rng.normal(size=im.shape),0,1)
  from scipy.ndimage import zoom
  im=zoom(im,(1,64/N,64/N),order=1)
  out.append((im-.5)*4)
out=np.asarray(out,dtype=np.float32)
np.save("/work/shaded.npy",out)
for k in range(8):np.save(f"/work/shaded_{k:02d}.npy",out[k*16:k*16+16])
print(out.shape,out.min(),out.max())
