# WHY: Construct fixed close-view and grooming interventions from physical facial/coat traits, independently of the network.
import sys
sys.path.insert(0,'/work')
base=open('/work/draw.py').read().split('def portrait',1)[1]
code='from draw import *\n'
code+=r'''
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
'''
code+='def portrait'+base.replace('bodyc=None):','bodyc=None,groom="sleek",anatomy=False):',1)
code=code.replace('yaw=r.uniform(-.15,.15)','yaw=r.uniform(-.15,.15)\n curl,fall=hairs(s,x,y)')
# neck texture
code=code.replace('bc*= (shade',"""if groom=='ruff':bc*=(1+.17*curl[...,None])
 if groom=='fall':bc*=(1+.18*fall[...,None])
 bc*= (shade""")
# pre-head volume
code=code.replace('if kind!=\'oval\':\n  for sign',"""if anatomy and iscat:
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
 if kind!='oval':
  for sign""",1)
code=code.replace('eh*=1+.10*yaw*sign','if anatomy and iscat: eh=1.03-.42*roundness\n    eh*=1+.10*yaw*sign')
code=code.replace('wid=(.32','if anatomy and iscat:center+=.09*(roundness-.45)\n    wid=(.32')
code=code.replace('mu=.32 if iscat else .40','mu=(.38-.155*roundness if anatomy else .32) if iscat else .40')
code=code.replace('fc*=light[...,None]',"""if groom=='ruff':
  side=ss((abs(x)-.30)*2+.30*ss((y-.35)*3))
  fc*=(1+(.055+.16*side)*curl)[...,None]
 if groom=='fall':fc*=(1+.177*fall)[...,None]
 fc*=light[...,None]""")
code=code.replace('xeye=.371 if iscat else .365','xeye=(.348+.075*roundness if anatomy else .371) if iscat else .365')
code=code.replace("ic={'green'", "if anatomy:ew=.187+.029*roundness;eh=.089+.067*roundness\n  ic={'green'")
code=code.replace('else:ew=.14;eh=.083;',""" if anatomy and iris in ('green','amber'):ic=col((116,170,78)) if iris=='green' else col((216,136,38))
 else:ew=.14;eh=.083;""")
code=code.replace("nw=.126 if iscat", "nw=(.11+.047*roundness if anatomy else .126) if iscat")
# more pronounced brow/beard locks, not just surface grain
idx=code.rfind(' return finish(s,im)')
code=code[:idx]+r''' if groom=='fall':
  haircol=material(s,c,'solid','head',x,y,1)
  haircol*= (light*(1+.19*fall))[...,None]
  # Brow part and tips of different lengths across the eyes.
  fringe=-.225+.205*np.exp(-((abs(xf)-.39)/.24)**4)+.096*fall
  al=ss((fringe-y)*29+.5)*ss((y+.52)*9)*ss((abs(xf)-.085)*6)*ss((.79-abs(xf))*10)
  im=mix(im,haircol,al*.94)
  # Snout pelage hanging either side of the bare nose.
  moust=ss((a-.102)*9)*ss((.65-a)*8)*ss((y-.252+.10*a)*13)*ss((.85+.068*fall-y)*22)
  im=mix(im,haircol*(.92+.08*ss((y-.52)*3))[...,None],moust*ss((1.05-R)*8))
'''
code+=' return finish(s,im)\n'
open('/work/detail.py','w').write(code)
from detail import portrait
import numpy as np,itertools,json
meta={}
def store(i,rows):
 meta[i]=rows
 x=np.stack([portrait(**row) for row in rows])
 assert x.shape==(16,3,64,64) and np.abs(x).max()<=2
 np.save('/work/z%02d.npy'%i,x.reshape(16,-1))
rows=[]
for sd in [160,161,162,163]:
 for scale,ro,tint,val,iris in itertools.product([1.95,2.65],[0,1],[0,1],[86,146],['green','amber']):
  c=tuple((np.array([val-6,val,val+9]) if tint else np.array([val+3,val,val-2]))/255)
  rows.append(dict(seed=sd,scale=scale,roundness=ro,c=c,iris=iris,kind='cat',anatomy=True))
for i in range(8):store(i,rows[i*16:i*16+16])
rows=[]
for sd in [164,165,166,167]:
 for groom,er,mask,c in itertools.product(['sleek','ruff','fall'],['up','down'],['none','pale'],['red','cream','charcoal']):
  rows.append(dict(seed=sd,scale=2.95,groom=groom,ears=er,mask=mask,c=c,kind='dog'))
for i in range(9):store(8+i,rows[i*16:i*16+16])
json.dump(meta,open('/work/detail.json','w'))
