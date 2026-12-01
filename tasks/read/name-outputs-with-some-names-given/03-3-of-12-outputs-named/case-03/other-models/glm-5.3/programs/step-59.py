# WHY: Write render5.py with a classic sitting-cat pose (upright body, tail wrap, big ears)
# plus standing-dog pose, for decisive cat-vs-dog and within-trio probes.
code = r'''
import numpy as np
from scipy.ndimage import gaussian_filter
S=512; N=64; R=S//N
YY,XX=np.mgrid[0:S,0:S].astype(float); YS,XS=YY/S,XX/S
def nz(rng,sig): return gaussian_filter(rng.standard_normal((S,S)),sig)
def ell(y0,x0,ry,rx): return (((YY-y0)/ry)**2+((XX-x0)/rx)**2)<=1.0
def soft(m,s): return np.clip(gaussian_filter(np.asarray(m,float),s),0,1)
def tri(cx,top,half,lean=0.0):
    base=top+half*2.6
    x1,y1,x2,y2,x3,y3=cx-half,base,cx+half,base,cx+lean,top
    d=(y2-y3)*(x1-x3)+(x3-x2)*(y1-y3)
    a=((y2-y3)*(XX-x3)+(x3-x2)*(YY-y3))/d
    b=((y3-y1)*(XX-x3)+(x1-x3)*(YY-y3))/d
    return (a>=-1e-9)&(b>=-1e-9)&(a+b<=1+1e-9)
BGS=[(150,145,138),(120,110,145),(95,105,125),(150,130,100),(105,125,105),(170,150,120),(92,118,60),(138,102,66),(160,158,150),(180,175,165)]
def scene(rng):
    c=np.array(BGS[int(rng.integers(len(BGS)))],float)
    img=c[None,None,:]*(1.06-0.25*YS)[...,None]+nz(rng,20)[...,None]*16
    img=img+np.array([30,25,15])[None,None,:]*YS[...,None]
    img=gaussian_filter(img,(10,10,0))+nz(rng,3)[...,None]*5
    r2=(YS-0.47)**2+(XS-0.5)**2
    return np.clip(img*(1-0.20*r2)[...,None],0,255)
def fur_texture(rng,fl,base):
    tex=nz(rng,0.9)*(3+4*fl)+gaussian_filter(nz(rng,1.0),(0.8,2.0+3.0*fl))*(6+16*fl)+nz(rng,4.0+3.0*fl)*(5*fl)
    return base[None,None,:]+tex[...,None]
def draw_cat_face(img,hy,hx,hr,spec,rng,alpha,fl):
    cat=spec.get('eye','cat')=='cat'
    iris=np.array(spec.get('iris',(105,150,200)) if cat else (45,33,26),float)
    ey=hy-hr*0.05; exo=hr*(0.46 if cat else 0.40); eyr=hr*(0.14 if cat else 0.11)
    for sd in (-1,1):
        ex=hx+sd*exo
        ash=soft(ell(ey,ex,eyr*1.5,eyr*1.45),2.2)
        img=img*(1-ash[...,None]*0.42)+np.array([70,55,45])*ash[...,None]*0.42
        ae=soft(ell(ey,ex,eyr,eyr*1.2),1.0)
        img=img*(1-ae[...,None])+iris*ae[...,None]
        if cat:
            ap=soft(ell(ey,ex,eyr*1.0,eyr*0.22),0.7)
            img=img*(1-ap[...,None])+np.array([20,16,16])*ap[...,None]
        ac=soft(ell(ey-eyr*0.4,ex-eyr*0.4,eyr*0.30,eyr*0.36),0.7)
        img=img*(1-ac[...,None]*0.95)+np.array([252,252,250])*ac[...,None]*0.95
    ny=hy+hr*0.50
    an=soft(ell(ny,hx,hr*0.09,hr*0.10),1.0)
    ncol=np.array(spec.get('nose',(190,150,145) if cat else (30,25,22)),float)
    img=img*(1-an[...,None])+ncol*an[...,None]
    if cat:
        am2=soft(ell(ny+hr*0.07,hx,hr*0.055,hr*0.022),0.8)*0.5
        img=img*(1-am2[...,None])+(ncol*0.75)*am2[...,None]
        for sd in (-1,1):
            for k in range(5):
                wy=ny-hr*0.06+k*hr*0.045
                ww=soft(ell(wy,hx+sd*hr*0.85,hr*0.010,hr*0.45),0.9)*0.5
                img=img*(1-ww[...,None])+np.array([250,250,248])*ww[...,None]
    else:
        am2=soft(ell(ny+hr*0.10,hx,hr*0.08,hr*0.026),0.9)*0.5
        img=img*(1-am2[...,None])+(ncol*0.7)*am2[...,None]
    return img
def sit_cat(spec,rng):
    img=scene(rng)
    fl=spec['fluff']; fe=1.2+5.0*fl
    ground=S*0.90
    body_cx=S*(0.50+rng.uniform(-0.02,0.02))
    body_cy=S*0.62
    by0,bx0=ground,body_cx
    inside=ell(body_cy,body_cx,S*0.27,S*0.22)
    front_legs=np.zeros((S,S),bool)
    for fx in (-0.45,0.45):
        lx=body_cx+S*0.22*fx
        front_legs|=(np.abs(XX-lx)<S*0.030)&(YY>S*0.52)&(YY<ground+S*0.005)
    hr=S*0.155*spec.get('head_size',1.0)
    hy=S*0.35; hx=body_cx
    head=ell(hy,hx,hr*1.05,hr*0.95)
    neck=ell(hy+hr*1.0,hx,hr*0.9,hr*0.8)
    ears=np.zeros((S,S),bool)
    for sd in (-1,1):
        ears|=tri(hx+sd*hr*0.55,hy-hr*1.75,hr*0.34,lean=sd*hr*0.08)
    tail=ell(ground-S*0.035,body_cx+S*0.24,S*0.055,S*0.30)
    inside=inside|front_legs|head|neck|ears|tail
    alpha=soft(inside,fe)
    base=np.array(spec['base'],float)
    col=fur_texture(rng,fl,base)
    for (pn,c) in spec.get('patterns',[]):
        if pn=='mask':
            m=(ell(hy-hr*0.02,hx,hr*0.66,hr*0.72)&head)|ears|(ell(hy+hr*0.35,hx,hr*0.35,hr*0.42)&head)
        elif pn=='blaze': m=(np.abs(XX-hx)<hr*0.22)&(YY<hy+hr*0.55)&(head|neck)
        elif pn=='gloves': m=front_legs&(YY>ground-S*0.075)
        elif pn=='tail_dark': m=tail
        elif pn=='ears_dark': m=ears
        elif pn=='ticking': m=(nz(rng,1.0)>1.1)&inside
        elif pn=='cap': m=head&(YY<hy-hr*0.1)
        elif pn=='back_patch': m=ell(body_cy-S*0.06,body_cx,S*0.16,S*0.16)&inside
        else: m=np.zeros((S,S),bool)
        aa=soft(m,2.0+2.5*fl)*(alpha>0.05)
        col=col*(1-aa[...,None])+np.array(c,float)[None,None,:]*aa[...,None]
    light=(1.12-0.22*YS)*(0.78+0.22*soft(alpha,5))
    col=np.clip(col*light[...,None],0,255)
    img=img*(1-alpha[...,None])+col*alpha[...,None]
    sh=soft(ell(ground+S*0.012,body_cx,S*0.030,S*0.30),9)*0.32
    img=img*(1-sh[...,None])
    img=draw_cat_face(img,hy,hx,hr,spec,rng,alpha,fl)
    img=gaussian_filter(img,(2,2,0))*rng.uniform(0.93,1.07)
    im=img.reshape(N,R,N,R,3).mean(axis=(1,3))+rng.normal(0,1.2,(N,N,3))
    return np.clip(im,0,255)
def portrait(spec,rng):
    img=scene(rng)
    hr=S*0.20*spec.get('head_size',1.0)
    hy=S*(0.40+rng.uniform(-0.02,0.02)); hx=S*(0.50+rng.uniform(-0.03,0.03))
    fl=spec['fluff']; fe=1.2+5.0*fl
    alpha=soft(ell(hy,hx,hr*1.06,hr*1.02),fe)
    et=spec.get('ear','cat')
    for sd in (-1,1):
        if et=='tri': m=tri(hx+sd*hr*0.60,hy-hr*1.85,hr*0.40,lean=sd*hr*0.16); a=soft(m,fe)
        elif et=='cat': m=tri(hx+sd*hr*0.55,hy-hr*1.95,hr*0.38,lean=sd*hr*0.10); a=soft(m,fe*0.8)
        else:
            el=spec.get('ear_len',1.0)
            m=ell(hy+hr*0.35*el,hx+sd*hr*1.05,hr*1.0*el,hr*0.42); a=soft(m,fe*1.2)
        alpha=np.maximum(alpha,a*0.99)
    chy=hy+hr*1.35
    a=soft(ell(chy,hx,S*0.30*spec.get('chest',1.0),S*0.34),fe*1.2)
    alpha=np.maximum(alpha,a*0.99)
    base=np.array(spec['base'],float)
    col=fur_texture(rng,fl,base)
    for (pn,c) in spec.get('patterns',[]):
        if pn=='mask':
            m=(ell(hy-hr*0.02,hx,hr*0.64,hr*0.74)&(alpha>0.05))|(YY<hr*0.8)
            m=m&(~ell(hy+hr*0.42,hx,hr*0.30,hr*0.36)) if spec.get('mask_light_muzzle') else m
        elif pn=='blaze': m=(np.abs(XX-hx)<hr*0.22)&(YY<hy+hr*0.60)&(alpha>0.05)
        elif pn=='cap': m=(YY<hy-hr*0.12)&(alpha>0.05)
        elif pn=='urajiro': m=(YY>hy-hr*0.05)&(alpha>0.05)
        elif pn=='ticking': m=(nz(rng,1.0)>1.15)&(alpha>0.05)
        elif pn=='patch_eye': m=ell(hy-hr*0.05,hx+(hr*0.45 if rng.random()<0.5 else -hr*0.45),hr*0.62,hr*0.55)&(alpha>0.05)
        elif pn=='patch_eye_both': m=(ell(hy-hr*0.05,hx-hr*0.45,hr*0.62,hr*0.55)|ell(hy-hr*0.05,hx+hr*0.45,hr*0.62,hr*0.55))&(alpha>0.05)
        elif pn=='cheeks': m=(YY>hy-hr*0.1)&(YY<hy+hr*0.3)&(alpha>0.05)
        elif pn=='beard': m=ell(hy+hr*0.72,hx,hr*0.30,hr*0.42)&(alpha>0.05)
        elif pn=='saddle': m=(YY<hy-hr*0.05)&(alpha>0.05)
        elif pn=='brindle': m=(np.sin(YS*80+nz(rng,6)*12)>0.1)&(alpha>0.05)
        elif pn=='white_chest': m=(YY>chy-S*0.03)&(np.abs(XX-hx)<S*0.15)&(alpha>0.05)
        else: m=np.zeros((S,S),bool)
        aa=soft(m,2.5+3.0*fl)*(alpha>0.05)
        col=col*(1-aa[...,None])+np.array(c,float)[None,None,:]*aa[...,None]
    mzn=spec.get('muzzle_len',1.0); mzw=spec.get('muzzle_w',1.0)
    mz=ell(hy+hr*0.55*mzn,hx,hr*0.50*mzn,hr*0.42*mzw)
    am=soft(mz,fe*0.9)*(alpha>0.05)
    mc=np.array(spec.get('muzzle',spec['base']),float)
    mcol=fur_texture(rng,fl*0.5,mc)
    col=col*(1-am[...,None])+mcol*am[...,None]
    light=(1.12-0.22*YS)*(0.78+0.22*soft(alpha,5))
    col=np.clip(col*light[...,None],0,255)
    img=img*(1-alpha[...,None])+col*alpha[...,None]
    feats=spec.get('feats',[])
    if 'wrinkles' in feats:
        for off in (0.5,0.72,0.95):
            wm=soft(ell(hy+hr*0.26*off,hx,hr*0.045,hr*0.5*mzw),2.0)*0.32
            img=img*(1-wm[...,None])+np.array(spec['base'])*0.55*wm[...,None]
        fm=soft(ell(hy-hr*0.35,hx,hr*0.055,hr*0.6),3)*0.22
        img=img*(1-fm[...,None])+np.array(spec['base'])*0.6*fm[...,None]
    if 'fall' in feats:
        fb=soft((YY>hy-hr*0.25)&(YY<hy+hr*0.05)&(np.abs(XX-hx)<hr*0.8),6)*0.5
        img=img*(1-fb[...,None])+np.array(spec['base'])*1.02*fb[...,None]
    img=draw_cat_face(img,hy,hx,hr,spec,rng,alpha,fl)
    img=gaussian_filter(img,(2,2,0))*rng.uniform(0.93,1.07)
    im=img.reshape(N,R,N,R,3).mean(axis=(1,3))+rng.normal(0,1.2,(N,N,3))
    return np.clip(im,0,255)
def stand_dog(spec,rng):
    img=scene(rng)
    fl=spec['fluff']; fe=1.2+5.0*fl
    sz=spec['size']
    cx=S*(0.46+rng.uniform(0,0.10)); cy=S*(0.52+rng.uniform(-0.03,0.03))
    rx,ry=S*0.26*sz,S*0.15*sz
    ground=cy+ry*0.3+S*0.19*sz
    inside=ell(cy,cx,ry,rx)
    legs=np.zeros((S,S),bool)
    for fx in (-0.55,-0.2,0.25,0.6):
        lx=cx+rx*fx
        legs|=(np.abs(XX-lx)<S*0.024*sz)&(YY>cy+ry*0.3)&(YY<ground)
    hr=S*0.10*sz*spec.get('head_scale',1.0)
    hx=cx+rx*0.95; hy=cy-ry*1.05
    head=ell(hy,hx,hr*1.02,hr)
    neck=ell((cy+hy)/2-ry*0.05,(cx+hx)/2,ry*0.95,rx*0.55)
    tail=np.zeros((S,S),bool)
    if spec.get('tail')=='curl':
        for aa2 in np.linspace(0,1,60):
            ty=cy-ry*0.7-S*0.08*sz*np.sin(aa2*2.6); tx=cx-rx*1.02-aa2*S*0.05
            tail|=ell(ty,tx,S*0.018*sz,S*0.018*sz)
    elif spec.get('tail')=='up':
        for aa2 in np.linspace(0,1,40):
            ty=cy-ry*0.5-aa2*S*0.22; tx=cx-rx*1.0+aa2*S*0.02
            tail|=ell(ty,tx,S*0.014,S*0.014)
    else:
        tail|=ell(cy-ry*0.25,cx-rx*1.08,S*0.10*sz,S*0.017)
    et=spec.get('ear','drop')
    ears=np.zeros((S,S),bool)
    for sd in (-1,1):
        if et=='tri': ears|=tri(hx+sd*hr*0.60,hy-hr*1.85,hr*0.40,lean=sd*hr*0.16)
        else:
            el=spec.get('ear_len',1.0)
            ears|=ell(hy+hr*0.35*el,hx+sd*hr*1.05,hr*1.0*el,hr*0.42)
    inside=inside|legs|head|neck|tail|ears
    alpha=soft(inside,fe)
    base=np.array(spec['base'],float)
    col=fur_texture(rng,fl,base)
    for (pn,c) in spec.get('patterns',[]):
        if pn=='cap': m=head&(YY<hy-hr*0.12)
        elif pn=='mask': m=head|ears|tail
        elif pn=='blaze': m=head&(np.abs(XX-hx)<hr*0.20)
        elif pn=='urajiro': m=(YY>cy+ry*0.0)|((head|neck)&(YY>hy-hr*0.1))
        elif pn=='ticking': m=(nz(rng,1.0)>1.15)&inside
        elif pn=='patch_eye': m=ell(hy-hr*0.05,hx+(hr*0.45 if rng.random()<0.5 else -hr*0.45),hr*0.62,hr*0.55)
        elif pn=='patch_eye_both': m=ell(hy-hr*0.05,hx-hr*0.45,hr*0.62,hr*0.55)|ell(hy-hr*0.05,hx+hr*0.45,hr*0.62,hr*0.55)
        elif pn=='cheeks': m=head&(YY>hy-hr*0.1)&(YY<hy+hr*0.3)
        elif pn=='beard': m=ell(hy+hr*0.72,hx,hr*0.30,hr*0.42)
        elif pn=='saddle': m=(ell(cy-ry*0.35,cx,ry*0.95,rx*0.85))|(head&(YY<hy-hr*0.05))
        elif pn=='brindle': m=(np.sin(YS*80+nz(rng,6)*12)>0.1)&inside
        elif pn=='white_chest': m=(ell(cy-ry*0.15,cx+rx*0.45,ry*0.8,rx*0.42))|neck
        elif pn=='white_paws': m=legs&(YY>ground-S*0.05)
        elif pn=='tan_points': m=(head&ell(hy+hr*0.2,hx,hr*0.7,hr*0.8))|(legs&(YY<ground-S*0.08))|(ell(cy+ry*0.3,cx-rx*0.6,ry*0.5,rx*0.3))
        elif pn=='back_patch': m=ell(cy-ry*0.35,cx+(rng.choice([-1,1]))*rx*0.5,ry*0.9,rx*0.5)
        elif pn=='gloves': m=legs&(YY>ground-S*0.04)
        else: m=np.zeros((S,S),bool)
        aa=soft(m,2.5+3.0*fl)*(alpha>0.05)
        col=col*(1-aa[...,None])+np.array(c,float)[None,None,:]*aa[...,None]
    light=(1.12-0.22*YS)*(0.78+0.22*soft(alpha,5))
    col=np.clip(col*light[...,None],0,255)
    img=img*(1-alpha[...,None])+col*alpha[...,None]
    sh=soft(ell(ground+S*0.01,cx,S*0.025,rx*1.2),8)*0.32
    img=img*(1-sh[...,None])
    mzn=spec.get('muzzle_len',1.0); mzw=spec.get('muzzle_w',1.0)
    img=draw_cat_face(img,hy,hx,hr,spec,rng,alpha,fl)
    img=gaussian_filter(img,(2,2,0))*rng.uniform(0.93,1.07)
    im=img.reshape(N,R,N,R,3).mean(axis=(1,3))+rng.normal(0,1.2,(N,N,3))
    return np.clip(im,0,255)
def render(spec,pose,rng):
    if pose=='sit_cat': return sit_cat(spec,rng)
    if pose=='portrait': return portrait(spec,rng)
    return stand_dog(spec,rng)
'''
open('/work/render5.py','w').write(code)
print("render5 written")
