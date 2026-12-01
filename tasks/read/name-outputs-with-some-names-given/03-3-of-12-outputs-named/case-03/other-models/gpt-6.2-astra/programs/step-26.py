# WHY: Draw a crossed anatomy/palette panel that separates the smooth broad-jowled face, feathered pendant ears, and the two bearded faces.
from pathlib import Path
root=Path('/work')
code=(root/'paint2.py').read_text()
addition=r'''
 # Distinctive hair growth directions on cheeks, brows and beard. Draw tapered
 # clumps and strands, from uniformly sampled surface roots with root color from the painting.
 def hairs(zone,amount,seedplus=0):
  if amount<=0:return
  nonlocal img
  hr=np.random.default_rng(seed+7003+seedplus)
  # Masks & flow specified in animal coordinates.
  rho=np.sqrt(Xh**2+Yh**2)
  if zone=='head':
   mask=(rho<.99)&(rho>.08)
   dx=.93*Xh+.16*np.sin(5*Yh+3*Xh); dy=.34+.74*np.abs(Xh)+.53*Yh
   length=(.055+.075*np.abs(Xh)+.038*Yh)*rx*amount
  elif zone=='fringe':
   mask=(rho<.96)&(Yh<-.21)&(Yh>-.94)
   dx=.33*Xh+.14*np.sin(4*Xh+2*Yh);dy=.99-.22*np.abs(Xh)
   length=(.23+.16*(1-np.abs(Xh))+.09*np.cos(Xh*10))*ry*amount
  elif zone=='beard':
   mask=(((x-sx)/(mw*.99))**2+((y-sy)/(mh*.78))**2<.99)&(y>ny+nh*.66)
   dx=.62*(x-sx)/mw+.09;dy=1+.14*np.sin(8*Xh)
   length=(.85+.39*np.cos(6*Xh))*mh*amount
  else:
   mask=(np.abs(Xh)>.80)&(np.abs(Xh)<1.13)&(Yh>-.48)&(Yh<.70)
   dx=.25*Xh;dy=1.05-.13*Xh
   length=(.17+.09*np.sin(7*Xh+2.6*Yh))*ry*amount
  iy0,ix0=np.where(mask)
  if not len(iy0):return
  for batch in range(3):
   n=int(len(iy0)*[.11,.16,.24][batch])
   if n<1:continue
   ids=hr.integers(0,len(iy0),n); iy=iy0[ids];ix=ix0[ids]
   cols=img[iy,ix]*(1+hr.normal(-.02,.11,(n,1)))+hr.normal(0,5,(n,1))
   vx=dx[iy,ix]+hr.normal(0,.15,n);vy=dy[iy,ix]+hr.normal(0,.12,n)
   norm=np.sqrt(vx*vx+vy*vy)+.001
   ll=length[iy,ix]*hr.uniform(.5,1.65,n)*N/2*scale*[1,.88,.70][batch]
   ux=(vx*np.cos(roll)-vy*np.sin(roll))/norm;uy=(vx*np.sin(roll)+vy*np.cos(roll))/norm
   curve=hr.normal(0,.12,n)*ll
   widths=hr.uniform(.38,1.25,n)*[1.55,1.,.70][batch]
   if zone=='fringe':widths*=1.35
   steps=max(4,int(np.max(ll)*1.3))
   t=np.linspace(0,1,steps)[None,:]
   side=np.sin(np.pi*t)*curve[:,None]
   xseg=ix[:,None]+(ll*ux)[:,None]*t-uy[:,None]*side
   yseg=iy[:,None]+(ll*uy)[:,None]*t+ux[:,None]*side
   # Rasterize by splatting, including anti-aliased edges and a taper.
   coverage=np.zeros(N*N)
   pigment=np.zeros((N*N,3))
   for offs in (-.68,0,.68):
    v=widths[:,None]*(1-.80*t)*offs
    xf=xseg+uy[:,None]*v; yf=yseg-ux[:,None]*v
    xi=np.floor(xf).astype(int);yi=np.floor(yf).astype(int)
    for a in (0,1):
     for b in (0,1):
      i=xi+a;j=yi+b
      weight=np.maximum(0,1-np.abs(xf-i))*np.maximum(0,1-np.abs(yf-j))*(1-.75*t)*.68
      ind=np.clip(j,0,N-1)*N+np.clip(i,0,N-1)
      coverage+=np.bincount(ind.ravel(),weight.ravel(),minlength=N*N)
      for h in range(3):
       pigment[:,h]+=np.bincount(ind.ravel(),(weight*cols[:,h,None]).ravel(),minlength=N*N)
   co=coverage.reshape(N,N)
   over(pigment.reshape(N,N,3)/np.maximum(co[...,None],.00001),1-np.exp(-co))
'''
code=code.replace(" # Eyes: rim,",addition+"\n if p.get('growth',0):\n  hairs('head',p['growth'],1)\n  hairs('ears',p['growth']*.92,2)\n # Eyes: rim,")
code=code.replace(' # Muzzle with shadow line, lobes and lips.', r''' # Optional hanging lip & tongue. Anatomical component, not a class-conditioned logit cue.
 if p.get('jaw',0):
  amt=p['jaw']
  jx=rx*yaw*1.12; jy=ry*p['sy']
  jw=rx*p['snout']*(.85+.09*amt);jh=ry*(.22+.12*amt)
  blob(jx,jy+jh*.55,jw,jh,C([60,44,44]),power=2.22,fluff=.30,hairlevel=.34)
  blob(jx-.08*jw,jy+jh*1.12,jw*(.38+.13*amt),jh*(.36+.21*amt),C([183,118,123]),a=.10,fluff=.04,hairlevel=.14)
  for s2 in [-1,1]:
   blob(jx+jw*.65*s2,jy+.71*jh,jw*.092,jh*.27,ivory,a=.16*s2,hairlevel=.12)
 # Muzzle with shadow line, lobes and lips.''')
code=code.replace(' sphere(Xh*(1+', r''' if p.get('wrinkle',0):
  wr=p['wrinkle']
  # Sagittal crease, brow folds and lip pigment in the head plane.
  side=np.abs(u)
  brow=-.39-.10*np.cos((side-.37)*5.4)
  wrline=ga(u,v,0,-.46,.037,.32)+.80*np.exp(-((v-brow)/.043)**2)*np.exp(-((side-.44)/.29)**2)
  col=col*(1-.19*wr*np.minimum(1.,wrline)[...,None])
  col=mix(col,C([182,149,151]),wr*.28*(ga(u,v,-.44,-.13,.25,.18)+ga(u,v,.44,-.13,.25,.18)))
 sphere(Xh*(1+''')
code=code.replace('  blob(wx,wy,mw*.68', r'''  if p.get('wrinkle',0):
   t=(y-sy)/mh
   field=.8*n0+.67*n1+.44*n2
   stip=soft(field-(.88+.22*t),.74)*soft(t+.62,.20)
   mcol=mix(mcol,C([99,83,81]),p['wrinkle']*.67*stip)
  blob(wx,wy,mw*.68''')
code=code.replace(" if p['cat']:\n  for side in (-1,1):\n   for i in", """ if p.get('growth',0):
  hairs('fringe',p['growth']*p.get('bangs',.8),3)
  hairs('beard',p['growth']*p.get('beard',1.),4)
 if p['cat']:
  for side in (-1,1):
   for i in""")
(root/'paint3.py').write_text(code)
gcode=r'''
from paint3 import *
from pathlib import Path
folder=Path('/work/panels')
morph=[
 dict(rx=.62,ry=.51,p=2.65,ex=.50,earshape='rose',snout=.63,sheight=.42,sy=.50,nose=.23,coat=.13,wrinkle=.95,jaw=.92),
 dict(rx=.445,ry=.58,p=1.95,earshape='long',earsize=1.10,snout=.47,sheight=.37,sy=.52,nose=.19,coat=.39,
      growth=.40,bangs=.25,beard=.20,jaw=.32),
 dict(rx=.51,ry=.46,p=2.1,earshape='fluff',earsiz=1.08,snout=.49,sheight=.34,sy=.43,nose=.175,coat=.86,
      growth=1.30,ruff=.62,bangs=.93,beard=.94),
 dict(rx=.49,ry=.57,p=2.2,earshape='fluff',snout=.56,sheight=.49,sy=.45,nose=.20,coat=.90,
      growth=1.18,ruff=.52,bangs=1.15,beard=1.08)]
def paints(v):
 r=np.random.default_rng(1468+v)
 flecks=soft(.55*noise(r,.8)+.88*noise(r,2.6)+.47*noise(r,5.7)-1.08,.55)
 # Dark-ear ticked coats; lower density on face than on trunk.
 ti=dark if v%2==0 else umber
 pa=seal if v%2==0 else chestnut
 return [
 dict(head=white,body=white,ear=(white if v%2==0 else pa),muzzle=white,
      eye_patch=(.08 if v%2==0 else .78),patch=(.13 if v%2==0 else .45)),
 dict(head=mix(white,ti,.68*flecks),body=mix(white,ti,.94*flecks),ear=ti,muzzle=mix(white,ti,.45*flecks),eye_patch=.51,patch=.68),
 dict(head=(grey if v%2==0 else seal),body=ivory,ear=(slate if v%2==0 else seal),muzzle=ivory,blaze=.51,bib=.58,patch=.78),
 dict(head=(cream if v%2==0 else wheat),body=(cream if v%2==0 else wheat),ear=fawn,muzzle=(cream if v%2==0 else wheat))]
for v,(sc,bg,ya,ro,cx,cy,full) in enumerate([(1.26,'neutral',-.13,.045,.06,-.09,False),
    (.91,'lawn',.20,-.07,-.12,-.21,False),(1.41,'room',.29,-.035,.13,-.10,False),
    (.79,'garden',-.16,.03,-.38,-.32,True)]):
 rows=[]
 for m in morph:
  for pal in paints(v):
   p=cfg(**dict(m,**pal))
   rows.append(render(p,seed=302+v,bg=bg,scale=sc,yaw=ya,roll=ro,cx=cx,cy=cy,full=full))
 np.save(folder/('morphpal%d.npy'%v),np.stack(rows))
'''
(root/'genmorph.py').write_text(gcode)
import sys
sys.path.insert(0,'/work')
exec(gcode)
print('morphology/coat crossings prepared')
