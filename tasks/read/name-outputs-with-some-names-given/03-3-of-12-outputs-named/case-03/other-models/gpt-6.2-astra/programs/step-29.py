# WHY: Isolate feline head proportions and ruff from pigmentation, including an outer-cap bicolor pattern as distinct from a central point mask.
import sys
sys.path.insert(0,'/work')
from paint3 import *
from pathlib import Path
def catgrid(v):
 rows=[]
 bg,sc,ya,ro,pt,body=[('neutral',1.30,.08,-.035,seal,ivory),('room',1.19,-.10,.055,dark,cream),
                        ('sofa',1.37,.14,.04,C([135,135,137]),C([227,222,216]))][v]
 cy=-.09
 # Precompute animal coordinates solely for the painted cap.
 x0=X/sc; y0=(Y-cy)/sc
 x=x0*np.cos(ro)+y0*np.sin(ro); y=y0*np.cos(ro)-x0*np.sin(ro)
 n2=noise(np.random.default_rng(442+v),2.3)
 for wedge in (0,1):
  for hair in (0,1):
   for mark in range(4):
    p=dict(looks['birman'],rx=(.42 if wedge else .54),ry=(.49 if wedge else .46),earsize=(1.28 if wedge else .96),
           ex=(.50 if wedge else .46),sy=(.49 if wedge else .37),eye=.143,sitting=False,
           growth=(.88 if hair else 0.),bangs=.25,beard=.24,coat=(.81 if hair else .12),
           ruff=(.63 if hair else .03),ear=pt,body=body,head=body)
    u=x/p['rx']-.84*ya; vcoord=y/p['ry']
    if mark==0:
     # Solid dark face point, dark nose.
     p.update(mask=1.04,muzzle=pt)
    if mark==1:
     # Points concentrated around eyes, nose & forehead, pale fluffy cheeks.
     p.update(mask=.71,muzzle=pt)
    if mark in (2,3):
     # Color cap lobes to either side of a white central blaze, covering ears and brow.
     cap=soft(np.abs(u)-(.095+.47*np.clip(vcoord+.52,-.18,1.6))+.017*n2,.13)
     lower=vcoord-.24+.13*np.cos(3.2*u)-.054*n2
     cap*=soft(-lower,.37)
     if mark==3: # Lynx/tabby accents, otherwise same face topography
      strip=soft(np.cos(32*u+3*vcoord+.4*n2)-.24,.55)*np.exp(-((vcoord+.5)/.62)**2)
      cap*=1-.4*strip
     p.update(head=mix(white,pt,.96*cap),muzzle=white,mask=0.,blaze=.001,bib=.92,iris=C([78,147,190]))
    rows.append(render(p,bg=bg,seed=431+v,scale=sc,cy=cy,yaw=ya,roll=ro))
 return np.stack(rows)
for v in range(3):np.save('/work/panels/catcap%d.npy'%v,catgrid(v))
print('fixed cat shape/cap comparisons ready')
