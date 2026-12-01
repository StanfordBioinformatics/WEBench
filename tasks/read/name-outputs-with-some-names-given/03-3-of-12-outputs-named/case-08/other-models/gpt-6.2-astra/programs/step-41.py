# WHY: Make controlled whole-body side profiles, with matched palette area but variable placement, coat geometry, and body proportions.
p=r'''
from detail import *
from functools import lru_cache
def curve(x,y,pts,rads):
 # normalized distance and signed cross-section on a rounded, tapered polyline
 d=np.full_like(x,1e4);n=np.zeros_like(x)
 for (a,b),(c,e),r,t in zip(pts[:-1],pts[1:],rads[:-1],rads[1:]):
  dx=c-a;dy=e-b;h=dx*dx+dy*dy
  f=np.clip(((x-a)*dx+(y-b)*dy)/h,0,1)
  X=x-a-f*dx;Y=y-b-f*dy;rho=r+(t-r)*f
  q=np.hypot(X,Y)/rho
  v=(dx*Y-dy*X)/(np.sqrt(h)*rho)
  n=np.where(q<d,v,n);d=np.minimum(d,q)
 return d,n
@lru_cache(maxsize=10)
def bodygeo(seed,compact,tail,groom,ears,kind,scale):
 s=scene(seed,scale);rng=np.random.default_rng(seed+11000)
 x=s['x']*(1 if seed%3 else -1)
 y=s['y']
 n1,n2,n3,n4=[s[key] for key in ['n1','n2','n3','n4']]
 cat=kind=='cat'
 curl,fall=hairs(s,x,y)
 lg={'sleek':0.,'ruff':.8,'fall':1.}[groom]
 shag=lg*(curl if groom=='ruff' else fall)
 tex=.042*n1+.048*s['tnoise']+.029*n3+.025*n4+.029*s['fine']+.134*shag
 fuzz=.009*n1+.032*shag+.011*lg*n2
 A=np.zeros_like(x);L=np.zeros_like(x);P=np.zeros_like(x)
 def lay(R,lum,pref,k=.5):
  nonlocal A,L,P
  alpha=ss((1-R+k*fuzz)*28+.5)
  L=(1-alpha)*L+alpha*lum
  P=(1-alpha)*P+alpha*pref
  A=(1-alpha)*A+alpha
 # proportions in a shared reference frame, independent of base coat palette
 w=.91-.12*compact;h=.365+.084*compact+.065*lg
 if cat:w*=1.01;h*=.88
 hx=-.90+.18*compact;hy=-.58+.035*compact
 hr=.34+.028*compact
 if cat:hr*=.89;hy+=.03
 gy=.98-.19*compact+(.00 if cat else .04)
 # contact shadow and small scene features to establish a plane behind the limbs
 bg=s['bg'].copy()*(1-.26*gaussian(x,y,.02,gy+.023,w*1.08,.13))[...,None]
 bg+= (.022*n1*ss((y-.36)*3))[...,None]
 def stroke(pts,rads,pv,lt,k=1):
  R,Ns=curve(x,y,pts,rads)
  lu=lt*(.76+.22*np.sqrt(np.maximum(0,1-np.clip(R,0,1)**2))+.10*Ns*s['lightx'])
  lay(R,lu,pv if pv is not None else Ns,k)
 # Tail: arch over the croup or an elevated, nearly straight continuation.
 root=(w*.80,-.11)
 if cat:
  cp=[root,(w*1.06,-.22),(w*1.25,-.44),(w*1.43,-.75),(w*1.47,-.88),(w*1.55,-.91)]
  tr=[.079,.081,.077,.069,.061,.040]
 elif tail=='curl':
  cp=[root,(w*.99,-.20),(w*1.12,-.41),(w*1.06,-.60),(w*.93,-.66),(w*.72,-.63),(w*.62,-.51)]
  tr=[.11,.125,.16,.17,.159,.125,.081]
 else:
  cp=[root,(w*1.01,-.23),(w*1.12,-.48),(w*1.19,-.59)]
  tr=[.10,.095,.081,.054]
 stroke(cp,[j*(1+.53*lg) for j in tr],None,.91,1)
 # Limbs; foreleg nearly straight, hindleg angled at stifle and hock.
 for far in [True,False]:
  off=-.12 if far else .04
  yt=gy-(.095 if far else .0)
  mult=(.92 if far else 1.)*(1+.4*lg)
  lt=.68 if far else .93
  for hind in [True,False]:
   if hind:
    pts=[(.61*w+off,.01),(.51*w+off,.30),(.43*w+off,yt*.50),(.72*w+off,yt*.72),(.70*w+off,yt-.076),(.65*w+off,yt-.019)]
    ra=[.204,.139,.112,.079,.067,.069]
   else:
    pts=[(-.61*w+off,.03),(-.66*w+off,.29),(-.61*w+off,yt*.53),(-.62*w+off,yt-.10),(-.68*w+off,yt-.02)]
    ra=[.150,.133,.087,.068,.070]
   if cat:ra=[r*.83 for r in ra]
   stroke(pts,[r*mult for r in ra],.35+.81*(y/gy),lt,1.4)
   footx=pts[-1][0]-.04;footy=yt-.019
   RX=(x-footx)/(.116*mult);RY=(y-footy)/(.063*mult)
   lay(np.hypot(RX,RY),lt*shade(s,RX,RY),1+.07*n2,1.)
 # The barrel with fuller brisket and tucked loin.
 XX=(x-.012)/w
 belly=h*(1+.13*np.tanh(-x*3)-(.19 if not compact else .04)*gaussian(x,y,.33,.33,.36,.24))
 YY=(y-.05*np.sin(2*x))/belly
 R=(abs(XX)**2.6+abs(YY)**2.4)**(1/2.5)
 lbody=shade(s,XX,YY)*(.98+.043*gaussian(x,y,.51,-.06,.21,.30))
 lay(R,lbody,YY+.12*np.cos(x*3),1.25)
 # Neck slanted from shoulder to back of skull.
 nx=(x-(hx*.72-.20*(y+.16)))/(.34+.07*compact+.12*(groom=='ruff'))
 ny=(y+.23)/(.57+.03*lg)
 lay(np.hypot(nx,ny),.98*shade(s,nx,ny)*(1-.15*gaussian(x,y,hx+.04,hy+.29,.26,.12)),.10+.61*ny-.70*nx,1.3)
 # Mane/bib drapes in front of the chest.
 if groom=='ruff':
  X=(x-hx*.83)/(.44+.05*compact);Y=(y-hy-.28)/.53
  lay(np.hypot(X,Y),shade(s,X,Y)*(.96+.07*np.cos(10*np.hypot(X,Y)+curl)),.61*Y-.64*X,2.)
 if groom=='fall':
  X=(x-hx+.05)/.38;Y=(y-hy-.18)/.34
  lay((abs(X)**3.4+abs(Y)**3.4)**(1/3.4),shade(s,X,Y)*.90,Y-.35*X,2.2)
 # Rear ear, head and projecting muzzle.
 def ear(bx,by,rear):
  eh=hr*(1.04-.32*compact)
  if ears=='up' or cat:
   q=(by-y)/eh
   wd=hr*.50*np.maximum(.06,1-.92*q)
   en=(x-bx-.012*q)/wd
   et=np.minimum.reduce([q+.16,1.03-q,(1-abs(en))*.37])
   lay(1-et, (.78+.14*np.cos(np.clip(en,-1,1)*2.5))*(.87 if rear else 1)*(1-.19*ss((q-.16)*4)*ss((.72-abs(en))*5)), -.9+.20*q,.58)
  else:
   X=(x-bx+.10*(by-y))/(hr*.48);Y=(y-by-.10)/(hr*.86)
   lay(np.hypot(X,Y),(.71 if rear else .80)*shade(s,X,Y),-.79+.10*Y,.8)
 ear(hx-.11,hy-hr*.62,True)
 X=(x-hx)/(hr*(.95+.15*compact));Y=(y-hy)/(hr*(.93+.07*compact))
 lay(np.hypot(X,Y),shade(s,X,Y),Y-.25*X,1.35)
 snx=hx-hr*(.81-.17*compact);sny=hy+hr*.30
 X=(x-snx)/(hr*((.67 if not cat else .41)-.13*compact))
 Y=(y-sny)/(hr*(.44+.03*compact))
 lay(np.hypot(X,Y),shade(s,X,Y)*.99,.80+.40*Y+.05*n2,1.0)
 ear(hx+hr*.43,hy-hr*.53,False)
 # Composite fur tint after building the relative underside preference field.
 L=L/np.maximum(A,1e-7);P=P/np.maximum(A,1e-7)+.050*n2
 # Bare orbital rim, iris, nose, mouth are independent of pigmentation.
 feats=[]
 def feat(c,opacity):feats.append((np.array(c),opacity))
 eyeX=hx-hr*(.49-.05*compact);eyeY=hy-hr*.15
 X=(x-eyeX)/(hr*(.18+.03*compact));Y=(y-eyeY+.11*(x-eyeX))/(hr*(.119+.050*compact))
 R=np.hypot(X,Y)
 feat(col((45,39,35)),ss((1.24-R)*9))
 feat(col((157,153,79) if cat else (128,93,58)),ss((.96-R)*9))
 feat(col((19,20,18)),ss((.69-np.hypot(X*(2.1 if cat else 1),Y))*9))
 feat(col((237,235,218)),gaussian(x,y,eyeX-.013,eyeY-.010,.010,.008)*.92)
 tip=snx-hr*((.57 if not cat else .32)-.11*compact)
 X=(x-tip)/(hr*(.18 if not cat else .12));Y=(y-sny+.029)/(hr*(.14 if not cat else .11))
 feat(col((53,47,44)),ss((1.03-np.hypot(X,Y))*8))
 feat(col((36,31,29)),(.76-.25*lg)*gaussian(x,y,tip+.085,sny+.053,.075,.010))
 if groom=='fall':
  # Some brow strands cross the eye.
  cover=ss((eyeY+.017+.06*fall-y)*42)*ss((y-eyeY+.10)*26)*ss((.15-abs(x-eyeX))*21)
 else:cover=0.
 return s,A,L,P,tex,bg,feats,cover
def render(seed,compact=0,tail='curl',groom='sleek',ears='up',kind='dog',scale=3.2,c='red',pattern='solid'):
 s,A,L,P,tex,bg,feats,cover=bodygeo(seed,compact,tail,groom,ears,kind,scale)
 outer=cval(c)
 inner=col((235,222,193))
 soft=.105
 if pattern=='ventral':p=ss((P-np.quantile(P[A>.75],.60))/soft+.5)
 elif pattern=='dorsal':p=ss((np.quantile(P[A>.75],.40)-P)/soft+.5)
 elif pattern=='mixed':p=.40
 else:p=0.
 fur=mix(outer,inner,p)*(L*(1+tex))[...,None]+.011*s['n1'][...,None]
 im=mix(bg,fur,A)
 for c,m in feats:im=mix(im,c,m)
 im=mix(im,fur,cover)
 return finish(s,im)
'''
open('/work/body.py','w').write(p)
import sys, numpy as np,itertools,json
sys.path.insert(0,'/work')
from body import render
meta={}
def put(i,rows):
 meta[i]=rows
 imgs=np.stack([render(**q) for q in rows]).reshape(16,-1)
 assert np.abs(imgs).max()<=2.0001
 np.save('/work/b%02d.npy'%i,imgs)
rows=[]
for seed in range(180,184):
 for cp,c,pt in itertools.product([0,1],['red','charcoal'],['solid','ventral','dorsal','mixed']):
  rows.append(dict(seed=seed,compact=cp,c=c,pattern=pt))
for i in range(4):put(i,rows[16*i:16*i+16])
rows=[]
for seed in range(184,188):
 for cp,groom,c,tail in itertools.product([0,1],['sleek','ruff','fall'],['red','sand'],['curl','raised']):
  rows.append(dict(seed=seed,compact=cp,groom=groom,c=c,tail=tail,ears='up' if tail=='curl' else 'down'))
for i in range(6):put(4+i,rows[i*16:i*16+16])
rows=[]
for seed in range(188,192):
 for compact,c,scale in itertools.product([0,1],['slate','ash','blue','silver'],[2.65,3.25]):
  rows.append(dict(seed=seed,kind='cat',compact=compact,c=c,scale=scale))
for i in range(4):put(10+i,rows[i*16:i*16+16])
json.dump(meta,open('/work/body.json','w'))
a=np.load('/work/b00.npy')[1].reshape(3,64,64).mean(0)
print('\n'.join(''.join(" .:-=+*#%@"[v] for v in row) for row in ((a+2)*2.49).astype(int).clip(0,9)[::2]))
