# WHY: Construct independent controlled probes of texture scale, anatomical proportions, pigment, context, and cat point markings.
from pathlib import Path
root=Path('/work')
code=(root/'paint.py').read_text()
code=code.replace("nosecol=(C([168,109,105]) if", "nosecol=p['nosecol'] if 'nosecol' in p else (C([168,109,105]) if")
code=code.replace(" bx=(x-bcx)/brx; by=(y-bcy)/bry", """ if p.get('sitting'):
  bcx=.09; bcy=.74; brx=.54+.075*coat; bry=.71
 bx=(x-bcx)/brx; by=(y-bcy)/bry""")
code=code.replace(" Xh=x/rx; Yh=y/ry", """ if p.get('sitting'):
  # Forelimbs, mitts, and a curved point-colored tail, in front of the torso.
  pts=p['ear']
  limb=mix(p['body'],pts,.94*soft(y-.80,.45))
  glove=p.get('gloves',0.)
  limb=mix(limb,white,glove*soft(y-1.18+.009*n2,.046))
  for side in [-1,1]:
   blob(side*.18,.92,.14+.018*coat,.43,limb,a=side*-.045,fluff=1.5)
   blob(side*.19,1.32,.157,.095,mix(limb,white,glove*.86),fluff=1.5)
  for t in np.linspace(0.,1.,17):
   tx=.51+.17*np.sin(3*t)-.45*t*t
   ty=.85+.54*t+.18*np.sin(2.7*t)
   rr=.088+.035*coat
   blob(tx,ty,rr*(1.23-.26*t),rr,pts,a=-.26,fluff=1.6)
 Xh=x/rx; Yh=y/ry""")
(root/'paint2.py').write_text(code)
pcode=r'''
from pathlib import Path
from paint2 import *
from scipy.ndimage import map_coordinates
folder=Path('/work/panels')
def panel(n,xs):np.save(folder/(n+'.npy'),np.stack(xs))
# Symmetric front-view swatch mapped onto a fixed dog figure. Constant dot area fraction across sizes.
def spatter(seed,sig,light,ink,fraction=.23):
 r=np.random.default_rng(seed)
 w=noise(r,sig)+.21*noise(r,sig*1.8)+.12*noise(r,.7)
 pct=np.quantile(w,1-fraction)
 alpha=soft(w-pct,.30)
 return mix(light,ink,alpha)
def pelt(v):
 bg,ear,sc,ya,ro,full,cx,cy=[('neutral','rose',1.18,.055,-.02,False,0,-.12),
       ('lawn','long',.79,.10,.025,True,-.42,-.33),('room','long',.99,-.15,.05,False,0,-.20)][v]
 rows=[]
 for col,ink in [(white,dark),(white,umber),(cream,grey),(wheat,seal)]:
  for sig in [0.,.95,3.,11.]:
   coat=spatter(440+v,sig if sig else .95,col,ink)
   if not sig:coat=coat.mean(axis=(0,1))
   p=cfg(head=coat,body=coat,muzzle=coat,ear=(ink if ear=='long' else coat),
         rx=.53,ry=.51,snout=.47,earshape=ear,coat=.26)
   rows.append(render(p,seed=139+v,scale=sc,yaw=ya,roll=ro,full=full,cx=cx,cy=cy,bg=bg))
 panel('spatter%d'%v,rows)
for v in range(3):pelt(v)
# Wavy hair-like material, with directed wavy fibres and larger flowing locks.
def locks(seed,amount,point,mode):
 r=np.random.default_rng(seed)
 y,x=np.mgrid[:N,:N]*1.
 a=x+3*np.sin(y/8.+x/14.)+.0008*(x-64.)*(y-50.)+.022*(x-64)*np.maximum(40-y,0.)+.8*noise(r,3.3)
 b=y+2.5*noise(r,7)
 flow=lambda sy,sx: map_coordinates(noise(r,sy,sx),[b,a],order=1,mode='reflect')
 l=(11*flow(6,1.4)+14*flow(12,3)+7*flow(3.,.77)+8*noise(r,3))*amount
 if mode=='parti':
  val=spatter(seed+2,8.,point,dark,.40)
 elif mode=='shadow':
  val=mix(point,umber,.66*ga(X,Y,0,-.08,.25,.17))
 else:val=point
 return np.clip(val+l[...,None],6,250)
for v,(bg,sc,ya,full,cx,cy) in enumerate([('neutral',1.14,.11,False,.04,-.14),('garden',.76,-.13,True,-.41,-.38)]):
 rows=[]
 for col,mode in [(ivory,'plain'),(wheat,'shadow'),(white,'parti'),(slate,'plain')]:
  for amount in (0.,.55,1.20,2.20):
   coat=locks(841+v,amount,col,mode)
   p=cfg(head=coat,body=coat,muzzle=coat,ear=coat,coat=.76,ruff=.58,earshape='fluff',eye=.09,nose=.18)
   rows.append(render(p,seed=77+v,bg=bg,yaw=ya,scale=sc,full=full,cx=cx,cy=cy))
 panel('locks%d'%v,rows)
# Shape vs pink skin vs dark flanking ear patches crossed, same white base and dark nose.
for v,bg in enumerate(('neutral','garden')):
 rows=[]
 for wide in (False,True):
  for droop in (False,True):
   for pink in (False,True):
    for darkear in (False,True):
     p=cfg(head=white,body=white,muzzle=(C([218,182,177]) if pink else white),
           nosecol=(C([121,88,83]) if pink else dark),
           ear=(dark if darkear else white),earshape=('long' if droop else 'rose'),
           rx=(.64 if wide else .44),ry=.48,p=(2.65 if wide else 1.95),
           snout=(.64 if wide else .37),sheight=(.42 if wide else .30),nose=(.25 if wide else .17),coat=.20)
     rows.append(render(p,seed=291+v,scale=1.19,bg=bg,yaw=.19,roll=-.06))
 panel('muzzle%d'%v,rows)
# Background changes only behind the same portrait for a direct context check.
for v,(sc,full,cx,cy) in enumerate([(1.,False,.07,-.16),(.74,True,-.35,-.33)]):
 rows=[]
 for coat in (white,spatter(325,1.6,white,seal),locks(329,1.3,wheat,'shadow'),locks(331,1.3,white,'parti')):
  for bg in ('lawn','garden','room','sofa'):
   p=cfg(head=coat,body=coat,muzzle=coat,ear=coat,earshape='long',coat=.41)
   rows.append(render(p,seed=610,bg=bg,scale=sc,full=full,cx=cx,cy=cy,yaw=-.17,roll=-.05))
 panel('context%d'%v,rows)
# Cat front view: hold position & mask shape fixed and vary gloves, white chest, body temperature and hair length.
for v,(bg,pt,sc,ya,shape) in enumerate([('sofa',seal,.90,.07,'round'),('room',dark,.93,-.10,'wedge'),
                                        ('neutral',slate,.92,.09,'round')]):
 rows=[]
 for body in (ivory,fawn):
  for bib in (0.,1.):
   for gloves in (0.,1.):
    for long in (False,True):
     p=dict(looks['birman'],mask=.96,ear=pt,muzzle=pt,head=body,body=body,sitting=True,
            bib=bib,gloves=gloves,rx=(.45 if shape=='wedge' else .51),ry=.44,earsize=(1.13 if shape=='wedge' else .98),
            ruff=(.62 if long else .02),coat=(.86 if long else .11))
     rows.append(render(p,seed=806+v,bg=bg,scale=sc,cy=-.41,yaw=ya,roll=.03))
 panel('catfeet%d'%v,rows)
# Separate head brightness from torso brightness on point cats, head shape & ears fixed.
for v,(bg,full,ya) in enumerate([('neutral',False,.12),('room',True,-.05)]):
 rows=[]
 for body in (white,cream,fawn,umber):
  for pt in (C([45,40,38]),seal,C([110,100,95]),C([152,147,148])):
   p=dict(looks['birman'],head=body,body=body,ear=pt,muzzle=pt,mask=.90,sitting=full,coat=.48,ruff=.3)
   rows.append(render(p,seed=917+v,bg=bg,scale=.93 if full else 1.14,cy=-.4 if full else -.12,yaw=ya))
 panel('catpalette%d'%v,rows)
'''
(root/'more.py').write_text(pcode)
import sys
sys.path.insert(0,'/work')
exec(pcode)
print('additional probe sets:',len(list((root/'panels').glob('*.npy')))-24)
