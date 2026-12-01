
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.special import expit
# 2x supersampled, RGB pixel-space palette
N=128
Y,X=np.mgrid[0:N,0:N]/(N/2)-1+1/N
C=np.array
white=C([238,236,231])
ivory=C([231,221,200])
cream=C([224,202,169])
wheat=C([208,173,127])
fawn=C([188,148,106])
apricot=C([217,150,85])
red=C([190,112,59])
chestnut=C([161,94,54])
umber=C([123,79,52])
seal=C([74,59,51])
dark=C([39,36,34])
ebony=C([28,29,30])
slate=C([107,108,113])
grey=C([158,158,157])
blue=C([147,158,175])
def mix(a,b,t):
 return a+(b-a)*np.asarray(t)[...,None]
def ga(x,y,cx,cy,rx,ry):
 return np.exp(-.5*(((x-cx)/rx)**2+((y-cy)/ry)**2))
def soft(x,edge=.06):
 return np.clip(.5+x/edge,0,1)
def noise(r,sy,sx=None):
 a=gaussian_filter(r.normal(size=(N,N)),(sy,sy if sx is None else sx),mode='reflect')
 return (a-a.mean())/(a.std()+1.e-8)
def canvas(r,kind):
 # Low spatial-frequency scene lighting and texture, independent of foreground.
 fine=noise(r,.6); m=noise(r,2); b=noise(r,9); big=noise(r,20)
 if kind=='lawn':
  img=mix(C([63,93,42]),C([167,177,109]),expit(m*.75+b*1.15+big*.45))
  horizon=-.7+.06*np.sin(2.5*X)+.07*big
  sky=mix(C([89,124,130]),C([185,199,205]),expit(b*.7+.5*big))
  img=mix(img,sky,soft(horizon-Y,.12))
  img+=(6*fine+5*m-5*Y)[...,None]
 elif kind=='room':
  img=mix(C([105,83,74]),C([210,190,165]),expit(big*1.5+b*.5-.7*Y))
  floor=.25+.15*X+.08*big
  img=mix(img,mix(C([103,85,73]),C([156,131,111]),expit(b+2*np.cos(Y*36+X*4))),soft(Y-floor,.07)*.75)
  img+= (3*fine+2*m)[...,None]
 elif kind=='garden':
  img=mix(C([53,63,39]),C([136,151,115]),expit(1.4*b+big+m*.45))
  img+=(3*fine+2*m-8*Y)[...,None]
 elif kind=='sofa':
  img=mix(C([85,91,98]),C([176,157,145]),expit(b*.5+big+1.4*np.cos(Y*5+2*X)))
  img+=(5*fine+2*m)[...,None]
 else:
  img=mix(C([101,100,96]),C([163,158,148]),expit(big+b*.5))
  img+= (3*fine+2*m)[...,None]
 return img
base=dict(head=chestnut,body=chestnut,ear=chestnut,muzzle=None,pattern='none',bib=0.,coat=0.15,
          earshape='fold',rx=.56,ry=.53,p=2.05,ex=.47,ey=-.14,eye=.096,iris=C([107,73,45]),
          snout=.46,sheight=.34,sy=.44,nose=.20,cat=False,saddle=0,patch=0,speck=0,mask=0,
          blaze=0,urajiro=0,eye_patch=0,ruff=0,earsize=1.)
def cfg(**kwargs): return dict(base,**kwargs)
# Morphological concepts, drawn from general knowledge (not photos).
looks={
'bulldog':cfg(head=white,body=white,ear=chestnut,muzzle=white,rx=.61,ry=.49,p=2.6,snout=.6,sy=.47,nose=.24,
             eye_patch=.8,patch=1,earshape='rose'),
'pit':cfg(head=chestnut,body=chestnut,ear=chestnut,muzzle=fawn,rx=.57,ry=.48,p=2.4,blaze=.33,bib=.9,
          snout=.54,earshape='rose'),
'beagle':cfg(head=chestnut,body=red,ear=umber,muzzle=white,rx=.51,ry=.50,snout=.43,blaze=.75,bib=1,saddle=1,earshape='long',earsize=1.07),
'birman':cfg(head=ivory,body=ivory,ear=seal,muzzle=seal,coat=.77,rx=.48,ry=.42,cat=True,mask=.91,
             earshape='point',eye=.132,iris=C([99,155,191]),snout=.40,sheight=.27,sy=.40,nose=.14,ruff=.62),
'setter':cfg(head=white,body=white,ear=dark,muzzle=white,rx=.47,ry=.54,snout=.45,speck=.92,eye_patch=.72,
             coat=.49,earshape='long',patch=.7),
'havanese':cfg(head=white,body=ivory,ear=slate,muzzle=ivory,rx=.50,ry=.49,eye_patch=.83,coat=1,earshape='fluff',
               patch=.7,ruff=.94,eye=.10,snout=.52,sheight=.31,sy=.40),
'pomeranian':cfg(head=apricot,body=red,ear=red,muzzle=cream,rx=.49,ry=.45,coat=.85,earshape='point',
                 earsize=.75,snout=.41,sheight=.30,sy=.38,nose=.16,urajiro=.58,ruff=.98),
'ragdoll':cfg(head=ivory,body=white,ear=slate,muzzle=white,rx=.52,ry=.45,cat=True,mask=.85,blaze=1.22,
              bib=.95,earshape='point',eye=.128,iris=C([90,156,200]),snout=.41,sheight=.27,sy=.40,nose=.14,
              coat=.79,ruff=.67),
'saint':cfg(head=red,body=red,ear=seal,muzzle=white,rx=.65,ry=.56,p=2.35,eye_patch=1.,blaze=.9,bib=.96,
            snout=.58,sy=.51,nose=.25,sheight=.39,coat=.47,earshape='long',patch=.5),
'shiba':cfg(head=red,body=red,ear=chestnut,muzzle=ivory,rx=.52,ry=.48,earshape='point',snout=.41,sy=.40,
            urajiro=.99,bib=.72,coat=.32,eye=.082,earsize=.91),
'siamese':cfg(head=cream,body=cream,ear=seal,muzzle=seal,rx=.43,ry=.43,cat=True,mask=1.08,earshape='point',
              earsize=1.22,eye=.132,iris=C([104,160,199]),snout=.37,sheight=.26,sy=.40,nose=.14,coat=.1),
'wheaten':cfg(head=wheat,body=wheat,ear=fawn,muzzle=wheat,rx=.51,ry=.56,p=2.18,coat=.95,earshape='fluff',
              eye=.087,snout=.54,sheight=.45,sy=.46,ruff=.67)
}
def render(p=None,seed=22,bg='neutral',scale=1.,yaw=0.,roll=0.,cx=0.,cy=-.13,full=False,swatch=None):
 p=cfg() if p is None else p.copy()
 r=np.random.default_rng(seed)
 img=canvas(r,bg)
 def mnoise(s): return noise(r,s)
 n0=mnoise(.55); n1=mnoise(1.4); n2=mnoise(3.7); n3=mnoise(8)
 hair=noise(r,2.4,.75)
 shag=noise(r,4.3,1.3)
 coat=p['coat']
 mottled=(.7*n0+.4*n1+.4*n2+.2*n3)
 fur=(n0*3+n1*2+hair*4.+(shag*10+n2*6+hair*4)*coat + n3*3.8)
 boundary=(.013*n1+.016*n2+.01*n0)*coat+.004*n1
 if swatch is not None:
  # Material field under soft directional light, without animal outline.
  img=np.clip(swatch*(1.02-.14*Y[...,None]+.045*n3[...,None]) + (fur*1.25)[...,None],0,255)
  return toinput(img)
 # View coordinates (all parts specified relative to head).
 x0=(X-cx)/scale; y0=(Y-cy)/scale
 x=x0*np.cos(roll)+y0*np.sin(roll); y=y0*np.cos(roll)-x0*np.sin(roll)
 rx,ry=p['rx'],p['ry']
 def over(col,alpha):
  nonlocal img
  a=np.clip(alpha,0,1)[...,None]
  img=img*(1-a)+col*a
 def shape(dx,dy,power=2):
  return (np.abs(dx)**power+np.abs(dy)**power)**(1/power)
 def sphere(dx,dy,col,power=2,fluff=0.,hairlevel=1.,diffuse=1.,j=0.):
  e=shape(dx,dy,power)
  z=np.sqrt(np.maximum(0,1-np.minimum(1,e)**2))
  light=1+diffuse*(-.17+.23*z-.092*np.clip(dx,-1,1)-.116*np.clip(dy,-1,1))
  out=col*light[...,None]+(fur*hairlevel)[...,None]
  over(out,soft(1-e+boundary*fluff+j,.045))
 def blob(xc,yc,xr,yr,col,a=0.,**kwargs):
  dx=((x-xc)*np.cos(a)+(y-yc)*np.sin(a))/xr
  dy=(-(x-xc)*np.sin(a)+(y-yc)*np.cos(a))/yr
  sphere(dx,dy,col,**kwargs)
 # Body sits behind portrait. In the full view it extends sideways, with legs and tail.
 if full:
  bcx=.58; bcy=.69; brx=.89; bry=.45
  for i,(lx,ly) in enumerate(((.27,1.22),(.04,1.25),(1.16,1.23),(.96,1.18))):
   lc=mix(p['body'],white,p['bib']*.55*soft(y-1.30,.12))
   blob(lx,ly,.105,.44,lc,fluff=1.,a=(-.10 if i%2 else .10))
   blob(lx-.035,ly+.37,.13,.07,lc,fluff=1.)
  tx=x-1.39; ty=y-.45
  blob(1.43,.45,.093*(1+coat),.39,mix(p['body'],white,soft(.24-y,.12)*p['bib']*.8),a=.45,fluff=1.)
 else:
  bcx=.18; bcy=.98; brx=.66+.09*coat; bry=.83
 if p.get('sitting'):
  bcx=.09; bcy=.74; brx=.54+.075*coat; bry=.71
 bx=(x-bcx)/brx; by=(y-bcy)/bry
 body=p['body']
 if p['saddle']:
  body=mix(body,dark,p['saddle']*soft(.0-by-.65*(bx-.5)**2+.13*n2,.36))
 if p['patch']:
  body=mix(body,(dark if p['speck'] else p['ear']),p['patch']*.82*soft(.45+np.sin(4*bx+2.7*by)+.3*n2,.55))
 if p['speck']:
  body=mix(body,dark,p['speck']*soft(.55*n0+.9*n1+.38*n2-1.,.78))
 if p['bib']:
  bib=soft(.54-np.abs(bx+.26)*(1+.42*np.maximum(by,-.5))+.046*n2,.18)
  body=mix(body,white,p['bib']*bib)
 sphere(bx,by,body,fluff=2.)
 if p.get('sitting'):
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
 Xh=x/rx; Yh=y/ry
 # Fur collar layer.
 if p['ruff']:
  blob(0,.13,rx*(1+.22*p['ruff']),ry*(1+.18*p['ruff']),
       mix(p['head'],p['body'],.3) -(8+8*coat),fluff=2.8,hairlevel=1.15)
 # Ears behind skull, with shell and inset plane.
 es=p['earsize']; ears=p['earshape']
 for side in (-1,1):
  if ears=='point':
   a=(Xh*side-.42)*1.; v=-Yh
   height=(1.48 if p['cat'] else 1.35)*es
   t=(v-.28)/(height-.28)
   center=.29+.22*t
   width=.37*es*(1-t)
   edge=np.minimum(np.minimum(width-np.abs(a-center),(height-v)*.7),v-.22)
   shade=np.clip((a-center)/(.35*es),-1,1)*.07-.06*v
   col=p['ear']*(1+shade[...,None])+fur[...,None]
   over(col,soft(edge+boundary*1.9,.055))
   t2=(v-.40)/(height-.56)
   ed=np.minimum(np.minimum(.235*es*(1-t2)-np.abs(a-center),(height-.16-v)*.6),v-.40)
   ec=mix(p['ear'],C([161,113,106]),(.53 if p['cat'] else .42))
   over(ec*(1+shade[...,None])+.6*fur[...,None],soft(ed+boundary,.095))
  else:
   long=ears in ('long','fluff')
   sx=(.91 if long else .96)*rx*side
   sy=(.05 if ears=='long' else (-.08 if ears=='fluff' else -.53))*ry
   wid=(.34 if ears=='long' else (.405 if ears=='fluff' else .28))*rx
   hei=(.9 if ears=='long' else (.78 if ears=='fluff' else .40))*ry*es
   aa=side*(.16 if long else .73)
   blob(sx,sy,wid,hei,p['ear'],a=-aa,fluff=2.,hairlevel=1.17)
   if not long:
    blob(sx,sy+.015,wid*.73,hei*.56,mix(p['ear'],C([148,101,92]),.39),a=-aa,fluff=1.)
 # Face markings on the ellipsoid.
 v=Yh; u=(Xh-yaw*(.80-.20*Yh))
 shear=u*(1+.16*Yh) if p['cat'] or ears=='point' else u
 head=p['head']
 if p['urajiro']:
  # Light ventral cheek crescent.
  head=mix(head,ivory,p['urajiro']*soft(v-.39+.31*u**2+.033*n2,.17))
 if p['speck']:
  head=mix(head,dark,p['speck']*soft(.55*n0+.9*n1+.38*n2-1.20,.74))
 if p['eye_patch']:
  el=ga(u,v,-.54,-.24,.39,.62)
  er=ga(u,v,.56,-.21,.37,.56)
  amt=(el+(.96 if p['blaze'] else (.25 if p['speck'] or ears=='rose' else .62))*er)
  col= (dark if p['blaze'] or p['speck'] else p['ear'])
  head=mix(head,col,p['eye_patch']*soft(amt-.46+.08*n2,.27))
 if p['mask']:
  mr=p['mask']
  rad=(shear/(.79*mr))**2+((v-.03)/(1.0*mr))**2
  mask=np.clip(.54+1.18*(1-rad)+.06*n2,0,1)
  head=mix(head,p['ear'],mask)
 if p['blaze']:
  if p['cat']:
   width=(.04+.53*np.maximum(0,v+.44))*p['blaze']
   wt=soft(width-np.abs(u)+.018*n2,.08)*soft(v+.42,.10)
  else:
   width=(.13+.25*np.maximum(v,0)+.06*np.maximum(-v,0))*p['blaze']
   wt=soft(width-np.abs(u)+.018*n2,.09)*soft(v+1.,.16)
  head=mix(head,white,wt)
 face_shadow=(1-.12*ga(u,v,0,.53,.65,.41)-.18*(ga(u,v,-.47,-.09,.21,.15)+ga(u,v,.47,-.09,.21,.15)))
 if p['cat']:
  # Indicate brow ridges and temple fur.
  face_shadow+=.11*(ga(u,v,-.46,-.38,.31,.14)+ga(u,v,.46,-.38,.31,.14))
 col=head*face_shadow[...,None]
 if p.get('wrinkle',0):
  wr=p['wrinkle']
  # Sagittal crease, brow folds and lip pigment in the head plane.
  side=np.abs(u)
  brow=-.39-.10*np.cos((side-.37)*5.4)
  wrline=ga(u,v,0,-.46,.037,.32)+.80*np.exp(-((v-brow)/.043)**2)*np.exp(-((side-.44)/.29)**2)
  col=col*(1-.19*wr*np.minimum(1.,wrline)[...,None])
  col=mix(col,C([182,149,151]),wr*.28*(ga(u,v,-.44,-.13,.25,.18)+ga(u,v,.44,-.13,.25,.18)))
 sphere(Xh*(1+(.16 if p['cat'] or ears=='point' else .05)*Yh),Yh,col,power=p['p'],fluff=1.7)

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

 if p.get('growth',0):
  hairs('head',p['growth'],1)
  hairs('ears',p['growth']*.92,2)
 # Eyes: rim, diffuse iris, pupil and small catch light.
 for side in (-1,1):
  ex=rx*(side*p['ex']+yaw*.80); ey=ry*(p['ey']+.02*yaw*side)
  ew=rx*p['eye']*(1.10 if p['cat'] else 1)
  eh=ew*(.82 if p['cat'] else .96)
  blob(ex,ey,ew*1.28,eh*1.22,C([47,37,34]),a=-side*.16,fluff=.27,hairlevel=.19,diffuse=.6)
  blob(ex,ey,ew,eh,p['iris'],a=-side*.16,hairlevel=.045)
  blob(ex+ew*.03,ey-.01*eh,ew*(.41 if p['cat'] else .66),eh*(.91 if p['cat'] else .72),C([20,23,23]),hairlevel=.03)
  blob(ex-ew*.35,ey-eh*.33,ew*.24,eh*.23,C([218,221,214]),hairlevel=.02)
 # Optional hanging lip & tongue. Anatomical component, not a class-conditioned logit cue.
 if p.get('jaw',0):
  amt=p['jaw']
  jx=rx*yaw*1.12; jy=ry*p['sy']
  jw=rx*p['snout']*(.85+.09*amt);jh=ry*(.22+.12*amt)
  blob(jx,jy+jh*.55,jw,jh,C([60,44,44]),power=2.22,fluff=.30,hairlevel=.34)
  blob(jx-.08*jw,jy+jh*1.12,jw*(.38+.13*amt),jh*(.36+.21*amt),C([183,118,123]),a=.10,fluff=.04,hairlevel=.14)
  for s2 in [-1,1]:
   blob(jx+jw*.65*s2,jy+.71*jh,jw*.092,jh*.27,ivory,a=.16*s2,hairlevel=.12)
 # Muzzle with shadow line, lobes and lips.
 sx=rx*yaw*1.18; sy=ry*p['sy']
 mw=rx*p['snout']; mh=ry*p['sheight']
 mc=p['muzzle'] if p['muzzle'] is not None else p['head']
 blob(sx,sy+mh*.25,mw*.86,mh*.79,mix(mc,dark,.62),fluff=.43,hairlevel=.60)
 blob(sx,sy+mh*.40,mw*.64,mh*.49,mix(mc,seal,.20),fluff=1.0,hairlevel=.86)
 for side in (-1,1):
  wx=sx+side*mw*.34; wy=sy-mh*.03
  freckles=np.zeros((N,N))
  for fx,fy in ((.75,.12),(.94,-.10),(.64,-.26)):
   freckles+=ga(x,y,wx+side*mw*(fx-.44),wy+mh*fy,mw*.053,mh*.065)
  mcol=mc*(1-(.16+.09*int(p['cat']))*np.minimum(1.,freckles)[...,None])
  if p.get('wrinkle',0):
   t=(y-sy)/mh
   field=.8*n0+.67*n1+.44*n2
   stip=soft(field-(.88+.22*t),.74)*soft(t+.62,.20)
   mcol=mix(mcol,C([99,83,81]),p['wrinkle']*.67*stip)
  blob(wx,wy,mw*.68,mh*.75,mcol,fluff=.95,hairlevel=.87)
 nx=sx; ny=sy-mh*.57; nw=rx*p['nose']; nh=nw*(.65 if p['cat'] else .63)
 nu=(x-nx)/nw; nv=(y-ny)/nh
 nosecol=p['nosecol'] if 'nosecol' in p else (C([168,109,105]) if p['cat'] and p['blaze'] else C([50,42,40]))
 nosecol=nosecol*(.99+.12*np.exp(-((nv+.53)/.33)**2))[...,None]
 sphere(nu*(1+.30*nv),nv,nosecol,power=2.3,hairlevel=.12,diffuse=1.2)
 for side in (-1,1):
  blob(nx+nw*.55*side,ny+.07*nh,nw*.20,nh*.24,C([23,22,22]),a=side*.42,hairlevel=.07)
 if p.get('growth',0):
  hairs('fringe',p['growth']*p.get('bangs',.8),3)
  hairs('beard',p['growth']*p.get('beard',1.),4)
 if p['cat']:
  for side in (-1,1):
   for i in (-1,0,1):
    t=(x-sx)*side/mw
    line=np.abs((y-sy)/mh-(i*.23+.07*t+.055*t*t+i*.11*t))
    alpha=np.clip((.107-line)/.09,0,1)*soft(t-.60,.2)*soft(2.48-.48*abs(i)-t,.5)
    over(white,alpha*(.39+.08*i))
 return toinput(img)
def toinput(img):
 rgb=np.clip(img,0,255).reshape(64,2,64,2,3).mean((1,3))
 return ((rgb/255-.5)*4).transpose(2,0,1).astype(np.float32)
