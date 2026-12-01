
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

def portrait(seed,kind='oval',c='slate',pattern='solid',long=0,roundness=.5,ears='up',iris='green',mask='none',scale=None,bodyc=None):
 s=scene(seed,scale)
 x,y=s['x'],s['y']
 n1,n2,n3=s['n1'],s['n2'],s['n3']
 r=np.random.default_rng(7000+seed)
 im=s['bg'].copy()
 yaw=r.uniform(-.15,.15)
 fur=.010*n1+long*(.020*s['ny']+.014*n2+.011*s['tnoise'])
 # Neck, breast and shoulders.
 bx=.13-y*.05+.35*yaw;by=1.66
 rx=.92+.16*long+.09*(kind=='dog');ry=1.29
 R=ell(x,y,bx,by,rx,ry)
 bc=material(s,c if bodyc is None else bodyc,pattern,'body',x,y,long)
 if mask in ('pale','blaze'):
  bib=ss((.65-.18*y-abs(x-.09+.15*yaw))/.19+.22*n2)
  bc=mix(bc,col((238,229,202))*(.96+.08*s['tnoise'][...,None]),bib*.94)
 bc*= (shade(s,(x-bx)/rx,(y-by)/ry)*(1-.32*gaussian(x,y,.03,.82,.74,.29)))[...,None]
 im=mix(im,bc,ss((1-R+fur)*32+.5))
 # Head shape, and ears behind the head.
 iscat=kind=='cat'
 if kind=='oval': w=.96;h=.91
 elif iscat: w=.84+.19*roundness+.09*long;h=.83+.02*roundness
 else: w=.86+.17*roundness+.11*long;h=.88+.09*long
 if kind!='oval':
  for sign in (-1,1):
   xx=sign*x
   if ears=='up':
    # Pointed ear with soft ridge, slightly rounded tip, and inner shaded pinna.
    ey=-.42
    eh=(.72+.24*(1-roundness)) if iscat else .78
    eh*=1+.10*yaw*sign
    q=(ey-y)/eh
    center=.53*w+.16*q+.08*q*roundness
    wid=(.32+.04*long)*(1-.90*q)
    en=(xx-center)/np.maximum(.001,wid)
    et=np.minimum.reduce([q+.14,1.025-q,(1-np.abs(en))*.30])
    edge=ss((et+fur*.44)*46+.48)
    ec=material(s,c,'solid','ear',x,y,long)
    if mask=='dark':ec*=.43
    ec*= (.77+.11*np.cos(np.clip(en,-1,1)*2.4)+.08*q*sign*s['lightx']).clip(.48,1.1)[...,None]
    pinna=ss((.72-np.abs(en+.10))*4)*ss((q-.13)*5)*ss((.94-q)*9)
    inner=ec*np.array([.82,.65,.66])+(col((50,24,24)) if iscat else col((26,18,16)))
    ec=mix(ec,inner,pinna*(.82 if iscat else .77))
    im=mix(im,ec,edge)
   else:
    # Hanging ear lobes beside the jaw; rolled surface near the root.
    erx=.265+.055*roundness+.05*long;ery=.56+.12*long
    ex=.81*w+.10*(y+.18)
    ey=-.08
    R=ell(xx,y,ex,ey,erx,ery)
    ec=material(s,c,'solid','ear',x,y,long)
    ec*= ((.81+.08*long)*shade(s,(xx-ex)/erx,(y-ey)/ery)*(1-.16*gaussian(xx,y,ex-.019,ey-.22,.07,.23)))[...,None]
    if mask=='dark':ec*=.55
    im=mix(im,ec,ss((1-R+fur)*26+.5))
 # face surface with taper toward jaws and textured edge
 wx=w*(1-(.18-.11*roundness)*ss((y+.14)/.77)) if kind!='oval' else w
 cx=.04*yaw*y
 X=(x-cx)/wx;Y=y/h
 R=np.sqrt(X*X+Y*Y)
 fc=material(s,c,pattern,'head',x,y,long)
 zz=np.sqrt(np.maximum(0,1-np.clip(R,0,1)**2))
 xf=x-yaw*(.38+.63*zz) # local feature coordinates
 mu=.32 if iscat else .40
 # recessed eyes, bridge of nose, cheek volume
 light=shade(s,X,Y)
 if kind!='oval':
  a=abs(xf)
  socket=gaussian(a,y,.38,-.12,.20,.146)
  light=light*(1-.27*socket+.075*gaussian(xf,y,-.025,.09,.13,.28)+.09*gaussian(a,y,.30,mu+.10,.18,.19)-.09*gaussian(xf,y,.015,.67,.25,.13))
  mspot=gaussian(xf,y,0,mu+.10,.46,.39)
  if mask=='dark':
   coeff=.87 if iscat else .84
   mm=np.maximum(ss(mspot*1.55-.27),.77*ss(gaussian(a,y,.34,-.102,.29,.21)*1.31-.30))
   target=fc*.22+col((12,9,8))
   fc=mix(fc,target,ss(coeff*mm+.022*n2))
  elif mask in ('pale','blaze'):
   if mask=='blaze':
    # light blaze over bridge and nose with dark colored cheeks
    mm=ss((.14+.26*ss((y+.10)*1.5)-abs(xf))/.07)
   else:
    # pale cheeks and lower face, curving up the sides of the jaw
    mm=ss((y-.24-.10*np.cos(a*6)+.23*ss((a-.4)*3))/.19+.10*n2)
    mm=np.maximum(mm,.77*gaussian(a,y,.37,-.275,.105,.065))
   fc=mix(fc,col((234,223,195))*(.97+.072*s['tnoise'][...,None]),mm*.91)
  # pale whisker pads and darker outlines of the jowls
  pad=gaussian(a,y,.16+(.042 if not iscat else 0),mu+.095,.15 if iscat else .215,.117 if iscat else .16)
  fc=mix(fc,col((226,215,196))*(.96+.047*s['tnoise'][...,None]),pad*(.20 if mask=='dark' else .38))
 fc*=light[...,None]
 im=mix(im,fc,ss((1-R+fur)*34+.5))
 if kind=='oval':return finish(s,im)
 # Eyes: black rims; almond-shaped visible irises with light modulated by lids.
 xeye=.371 if iscat else .365
 if iscat:
  ew=.19+.018*roundness;eh=.090+.043*roundness
  ic={'green':col((153,175,94)), 'amber':col((207,141,52)), 'blue':col((115,173,202)), 'brown':col((132,102,65))}[iris]
 else:ew=.14;eh=.083;ic=col((107,78,43)) if iris!='amber' else col((139,98,41))
 for sign in [-1,1]:
  dx=(xf-xeye*sign)/(1+.09*yaw*sign)
  cy=-.111+.027*sign*yaw
  dy=y-cy+(.18 if iscat else .11)*sign*dx
  ex=dx/ew;ey=dy/eh
  rr=np.sqrt(ex**2+(ey/(1-.22*np.clip(abs(ex),0,1)))**2)
  im=mix(im,col((44,39,34)),ss((1.20-rr)*6))
  ir=np.sqrt((dx/(eh*1.22))**2+(dy/(eh*1.22))**2)
  inten=(.76+.19*ey+.09*np.clip(ir,0,1)+.06*n1+.04*np.sin(np.arctan2(dy,dx)*32))*(1-.34*ss((ir-.80)*4))
  eyec=ic*inten[...,None]+col((5,6,5))
  pupil=np.sqrt((dx/(eh*(.27 if iscat else .74)*r.uniform(.85,1.26)))**2+(dy/(eh*(1.23 if iscat else .81)))**2)
  eyec=mix(eyec,col((19,20,17)),ss((1.06-pupil)*5))
  eyec=mix(eyec,col((34,29,25)),ss((ir-1.04)*8))
  glint=gaussian(dx,dy,.031*(-1 if s['lightx']<0 else 1),-.034,.020 if iscat else .017,.017)
  eyec=mix(eyec,col((244,244,227)),glint*.96)
  im=mix(im,eyec,ss((1.03-rr)*10))
 # Nose leather and nostrils.
 a=abs(xf); ny=mu-.08
 nw=.126 if iscat else (.175+.053*roundness)
 nh=.085 if iscat else .116
 dy=(y-ny)/nh
 nr=np.sqrt((xf/(nw*(1-.45*ss((dy+.60)/1.60))))**2+dy**2)
 nose=col((96,67,67)) if iscat and c not in ('slate','blue','charcoal') and mask!='dark' else col((58,54,53) if iscat else (48,45,43))
 leather=nose*(.99+.12*n1+.06*s['fine'])[...,None]+(.067*gaussian(xf,y,-.029,ny-.039,nw*.66,nh*.33))[...,None]
 nost=gaussian(a,y,nw*.57,ny+.004,nw*.20,nh*.26)
 leather=mix(leather,col((20,19,17)),nost*.93)
 im=mix(im,leather,ss((1.06-nr)*9))
 # Mouth and philtrum; slight arc below the whisker pads.
 my=ny+nh*.83
 muzzlew=.27 if iscat else .38+.08*roundness
 mouth=my+(.104 if iscat else .148)+(.044 if iscat else .068)*np.sin(np.pi*(a/muzzlew).clip(0,1))
 line=np.exp(-.5*((y-mouth)/(.015 if iscat else .022+.007*roundness))**2)*ss((muzzlew-a)*20)
 mid=np.exp(-.5*(xf/.013)**2)*ss((y-my+.02)*36)*ss((mouth-y)*36)
 im=mix(im,col((53,44,37)),np.maximum(line,mid)*(.82-.16*long))
 # Follicles; a few fine cat whiskers.
 for j in range(6):
  sx=.108+.067*(j%3)+.020*(j//3)
  sy=my+.068*(j//3)-.023*(j%3)
  im=mix(im,col((67,60,54)),.37*gaussian(a,y,sx,sy,.015+long*.004,.013))
 if iscat:
  for j in range(5):
   start=.18+.034*(j%2)
   fy=my+.018*j+(.13-.065*j)*(a-start)+(.080+.024*j)*(a-start)**2
   whisk=np.exp(-.5*((y-fy)/.010)**2)*ss((a-start)*4)*ss((1.31-.077*j-a)*5)
   im=mix(im,col((235,232,212)),whisk*.55)
 elif long:
  # Overlying locks from brows on shaggy foreheads and from the beard.
  brow=.04+.105*np.clip(s['ny']*.8+n2*.3,-1.3,1.6)
  locks=ss((brow-y-.12)*11)*ss((y+.38)*10)*ss((a-.17)*6)*ss((.65-a)*10)*ss((s['ny']+.7)*1.3)*.74*long
  im=mix(im,fc,locks)
 return finish(s,im)
