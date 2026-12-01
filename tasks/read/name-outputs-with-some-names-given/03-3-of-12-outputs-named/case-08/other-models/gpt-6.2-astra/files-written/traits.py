from draw import *

def hairs(s,x,y):
 # Anisotropic strands with a changing local direction, sampled from procedural noise tiles.
 nv=s['n1']; coarse=s['n2']
 def tex(a,b,v):
  return mapc(v,[a,b],order=1,mode='wrap')
 theta=np.arctan2(y-.23,x)
 rad=np.hypot(y-.23,x)
 ry=rad*14+2*np.sin(theta*3.0+rad*1.7)
 rx=theta*43+2.0*np.sin(5*rad+theta*4)+2.8*rad*np.sin(theta*3)
 curl=.63*tex(ry,rx,nv)+.45*tex(ry*.83+22,rx*.62+41,coarse)
 fy=y*11+.9*np.sin(5*x+2*y)+48
 fx=x*46+3.8*np.sin(y*4.8+x*5.8)+1.7*np.sin(7.1*y+6*x)+np.tanh(3.5*x)*y*4+53
 fall=.78*tex(fy,fx,nv)+.46*tex(fy*.73,fx*.75,coarse)
 return curl,fall
def portrait(seed,kind='oval',c='slate',pattern='solid',long=0,roundness=.5,ears='up',iris='green',mask='none',scale=None,bodyc=None,groom="sleek",anatomy=False,skull=.5,ear_r=.5,snout=.5,eye_r=.5):
 s=scene(seed,scale)
 x,y=s['x'],s['y']
 n1,n2,n3=s['n1'],s['n2'],s['n3']
 r=np.random.default_rng(7000+seed)
 im=s['bg'].copy()
 yaw=r.uniform(-.15,.15)
 curl,fall=hairs(s,x,y)
 fur=.010*n1+long*(.020*s['ny']+.014*n2+.011*s['tnoise'])
 # Neck, breast and shoulders.
 bx=.13-y*.05+.35*yaw;by=1.66
 rx=.92+.16*long+.09*(kind=='dog');ry=1.29
 R=ell(x,y,bx,by,rx,ry)
 bc=material(s,c if bodyc is None else bodyc,pattern,'body',x,y,long)
 if mask in ('pale','blaze'):
  bib=ss((.65-.18*y-abs(x-.09+.15*yaw))/.19+.22*n2)
  bc=mix(bc,col((238,229,202))*(.96+.08*s['tnoise'][...,None]),bib*.94)
 if groom=='ruff':bc*=(1+.17*curl[...,None])
 if groom=='fall':bc*=(1+.18*fall[...,None])
 bc*= (shade(s,(x-bx)/rx,(y-by)/ry)*(1-.32*gaussian(x,y,.03,.82,.74,.29)))[...,None]
 im=mix(im,bc,ss((1-R+fur)*32+.5))
 roundness=skull
 # Head shape, and ears behind the head.
 iscat=kind=='cat'
 if kind=='oval': w=.96;h=.91
 elif iscat: w=.84+.19*roundness+.09*long;h=.83+.02*roundness
 else: w=.86+.17*roundness+.11*long;h=.88+.09*long
 if anatomy and iscat:
  w=.78+.30*roundness; h=.90-.05*roundness
 if groom!='sleek':
  if groom=='ruff':
   mX=(x-.04*yaw)/(1.20-.10*ss((y-.7)*2))
   mY=(y-.39)/1.06
   mr=np.hypot(mX,mY)
   mc=material(s,c,'solid','body',x,y,.92)
   tau=ss((y-.20+abs(x)*.25)*1.7)
   tc=col((238,212,164)) if c!='charcoal' else col((110,101,88))
   mc=mix(mc,tc,.29*tau)
   mane=.14*np.cos(10*mr+curl*.45)*ss((y+.3)*1.3)+.20*curl+.025*n2
   mc*= (shade(s,mX,mY)*(.93+mane))[...,None]
   im=mix(im,mc,ss((1-mr+.068*curl+.018*n1)*30+.50))
  else:
   # Curtain of cheek hair falling into the beard.
   mX=x/(.86+.07*ss((y+.15)*2))
   mY=(y-.34)/.71
   mr=(abs(mX)**3.6+abs(mY)**3.6)**(1/3.6)
   mc=material(s,c,'solid','body',x,y,1.0)
   mc*= (shade(s,mX,mY)*(.89+.19*fall+.025*n2))[...,None]
   im=mix(im,mc,ss((1-mr+.075*fall+.01*n1)*28+.5))
 roundness=ear_r
 if kind!='oval':
  for sign in (-1,1):
   xx=sign*x
   if ears=='up':
    # Pointed ear with soft ridge, slightly rounded tip, and inner shaded pinna.
    ey=-.42
    eh=(.72+.24*(1-roundness)) if iscat else .78
    if anatomy and iscat: eh=1.03-.42*roundness
    eh*=1+.10*yaw*sign
    q=(ey-y)/eh
    center=.53*w+.16*q+.08*q*roundness
    if anatomy and iscat:center+=.09*(roundness-.45)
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
 roundness=skull
 wx=w*(1-(.18-.11*roundness)*ss((y+.14)/.77)) if kind!='oval' else w
 cx=.04*yaw*y
 X=(x-cx)/wx;Y=y/h
 R=np.sqrt(X*X+Y*Y)
 fc=material(s,c,pattern,'head',x,y,long)
 zz=np.sqrt(np.maximum(0,1-np.clip(R,0,1)**2))
 xf=x-yaw*(.38+.63*zz) # local feature coordinates
 mu=(.38-.155*snout if anatomy else .32) if iscat else .40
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
 if groom=='ruff':
  side=ss((abs(x)-.30)*2+.30*ss((y-.35)*3))
  fc*=(1+(.055+.16*side)*curl)[...,None]
 if groom=='fall':fc*=(1+.177*fall)[...,None]
 fc*=light[...,None]
 im=mix(im,fc,ss((1-R+fur)*34+.5))
 if kind=='oval':return finish(s,im)
 # Eyes: black rims; almond-shaped visible irises with light modulated by lids.
 roundness=eye_r
 xeye=(.348+.075*roundness if anatomy else .371) if iscat else .365
 if iscat:
  ew=.19+.018*roundness;eh=.090+.043*roundness
  if anatomy:ew=.187+.029*roundness;eh=.089+.067*roundness
  ic={'green':col((153,175,94)), 'amber':col((207,141,52)), 'blue':col((115,173,202)), 'brown':col((132,102,65))}[iris]
  if anatomy and iris in ('green','amber'):ic=col((116,170,78)) if iris=='green' else col((216,136,38))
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
 roundness=snout
 a=abs(xf); ny=mu-.08
 nw=(.11+.047*roundness if anatomy else .126) if iscat else (.175+.053*roundness)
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
 if groom=='fall':
  haircol=material(s,c,'solid','head',x,y,1)
  haircol*= (light*(1+.19*fall))[...,None]
  # Brow part and tips of different lengths across the eyes.
  fringe=-.225+.205*np.exp(-((abs(xf)-.39)/.24)**4)+.096*fall
  al=ss((fringe-y)*29+.5)*ss((y+.52)*9)*ss((abs(xf)-.085)*6)*ss((.79-abs(xf))*10)
  im=mix(im,haircol,al*.94)
  # Snout pelage hanging either side of the bare nose.
  moust=ss((a-.102)*9)*ss((.65-a)*8)*ss((y-.252+.10*a)*13)*ss((.85+.068*fall-y)*22)
  im=mix(im,haircol*(.92+.08*ss((y-.52)*3))[...,None],moust*ss((1.05-R)*8))
 return finish(s,im)
