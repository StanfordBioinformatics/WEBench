# WHY: Write render3.py: portrait poses (head+chest filling frame, like real pet photos),
# body poses, breed colorway variants, better cats. Used to generate many probes per breed.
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

BG=[(150,145,138),(120,110,145),(95,105,125),(150,130,100),(105,125,105),(170,150,120),(92,118,60),(138,102,66)]
def scene(rng):
    c=np.array(BG[int(rng.integers(len(BG)))],float)
    t=nz(rng,20)[...,None]
    img=c[None,None,:]*(1.06-0.25*YS)[...,None]+t*16
    img=img+np.array([30,25,15])[None,None,:]*YS[...,None]
    img=gaussian_filter(img,(10,10,0))+nz(rng,3)[...,None]*5
    r2=(YS-0.47)**2+(XS-0.5)**2
    img=img*(1-0.20*r2)[...,None]
    return img

def fur_texture(rng,fl,base):
    tex=nz(rng,0.9)*(3+4*fl)
    tex+=gaussian_filter(nz(rng,1.0),(0.8,2.0+3.0*fl))*(6+16*fl)
    tex+=nz(rng,4.0+3.0*fl)*(5*fl)
    return base[None,None,:]+tex[...,None]

def portrait(spec,rng):
    img=scene(rng)
    hr=S*0.20*spec.get('head_size',1.0)
    hy=S*(0.40+rng.uniform(-0.02,0.02)); hx=S*(0.50+rng.uniform(-0.03,0.03))
    fl=spec['fluff']; fe=1.2+5.0*fl
    et=spec['ear']
    alpha=soft(ell(hy,hx,hr*spec.get('head_h',1.06),hr*1.02),fe)
    for sd in (-1,1):
        if et=='tri': m=tri(hx+sd*hr*0.60,hy-hr*1.85,hr*0.40,lean=sd*hr*0.16); a=soft(m,fe)
        elif et=='cat': m=tri(hx+sd*hr*0.52,hy-hr*1.9,hr*0.36,lean=sd*hr*0.10); a=soft(m,fe*0.8)
        else:
            el=spec.get('ear_len',1.0)
            m=ell(hy+hr*0.35*el,hx+sd*hr*1.05,hr*1.0*el,hr*0.42); a=soft(m,fe*1.2)
        alpha=np.maximum(alpha,a*0.99)
    # chest/shoulders
    chy=hy+hr*1.35
    a=soft(ell(chy,hx,S*0.30*spec.get('chest',1.0),S*0.34),fe*1.2)
    alpha=np.maximum(alpha,a*0.99)
    base=np.array(spec['base'],float)
    col=fur_texture(rng,fl,base)
    for (pn,c) in spec.get('patterns',[]):
        if pn=='cap': m=(YY<hy-hr*0.12)
        elif pn=='mask':
            m=(ell(hy-hr*0.05,hx,hr*0.62,hr*0.75)|ell(hy-hr*0.2,hx-hr*0.45,hr*0.4,hr*0.45)|ell(hy-hr*0.2,hx+hr*0.45,hr*0.4,hr*0.45))|(YY<hr*0.7)&(alpha>0.1)
        elif pn=='blaze': m=(np.abs(XX-hx)<hr*0.20)&(YY<hy+hr*0.62)
        elif pn=='urajiro': m=(YY>hy-hr*0.15)
        elif pn=='ticking': m=(nz(rng,1.0)>1.1)
        elif pn=='patch_eye': m=ell(hy-hr*0.05,hx+(hr*0.45 if rng.random()<0.5 else -hr*0.45),hr*0.62,hr*0.55)
        elif pn=='cheeks': m=(YY>hy-hr*0.1)&(YY<hy+hr*0.3)
        elif pn=='beard': m=ell(hy+hr*0.72,hx,hr*0.30,hr*0.42)
        elif pn=='saddle': m=(YY<hy-hr*0.05)
        elif pn=='brindle': m=(np.sin(YS*80+nz(rng,6)*12)>0.1)
        elif pn=='white_chest': m=(YY>chy-S*0.02)&(np.abs(XX-hx)<S*0.16)
        else: m=np.zeros((S,S),bool)
        aa=soft(m,3.0+3.0*fl)*(alpha>0.05)
        col=col*(1-aa[...,None])+np.array(c,float)[None,None,:]*aa[...,None]
    mzn=spec.get('muzzle_len',1.0); mzw=spec.get('muzzle_w',1.0)
    mz=ell(hy+hr*0.55*mzn,hx,hr*0.50*mzn,hr*0.42*mzw)
    am=soft(mz,fe*0.9)*(alpha>0.05)
    mcol=np.array(spec.get('muzzle',spec['base']),float)[None,None,:]+fur_texture(rng,fl*0.5,np.array(spec.get('muzzle',spec['base']),float))[...,None]*0.5
    col=col*(1-am[...,None])+mcol*am[...,None]
    light=(1.12-0.22*YS)*(0.78+0.22*soft(alpha,5))
    col=np.clip(col*light[...,None],0,255)
    img=img*(1-alpha[...,None])+col*alpha[...,None]
    cat=spec.get('eye')=='cat'
    iris=np.array(spec.get('iris',(45,33,26)) if not cat else (110,155,205),float)
    ey=hy-hr*0.08; exo=hr*0.40; eyr=hr*(0.12 if cat else 0.11)
    for sd in (-1,1):
        ex=hx+sd*exo
        ash=soft(ell(ey,ex,eyr*1.4,eyr*1.4),2.0)
        img=img*(1-ash[...,None]*0.4)+np.array([70,55,45])*ash[...,None]*0.4
        ae=soft(ell(ey,ex,eyr,eyr*1.15),1.0)
        img=img*(1-ae[...,None])+iris*ae[...,None]
        if cat:
            ap=soft(ell(ey,ex,eyr*0.95,eyr*0.26),0.8)
            img=img*(1-ap[...,None])+np.array([22,18,18])*ap[...,None]
        ac=soft(ell(ey-eyr*0.35,ex-eyr*0.35,eyr*0.30,eyr*0.35),0.7)
        img=img*(1-ac[...,None]*0.95)+np.array([252,252,250])*ac[...,None]*0.95
    ny=hy+hr*0.55*mzn+hr*0.08
    an=soft(ell(ny,hx,hr*0.11,hr*0.13),1.2)
    img=img*(1-an[...,None])+np.array(spec.get('nose',(30,25,22)),float)*an[...,None]
    if not cat:
        am2=soft(ell(ny+hr*0.10,hx,hr*0.085,hr*0.028),1.0)*0.5
        img=img*(1-am2[...,None])+(np.array(spec.get('nose',(30,25,22)),float)*0.7)*am2[...,None]
    if cat:
        for sd in (-1,1):
            for k in range(4):
                wy=ny-hr*0.10+k*hr*0.05
                ww=soft(ell(wy,hx+sd*hr*0.8,hr*0.012,hr*0.4),1.0)*0.45
                img=img*(1-ww[...,None])+np.array([248,248,246])*ww[...,None]
    img=gaussian_filter(img,(2,2,0))*rng.uniform(0.93,1.07)
    im=img.reshape(N,R,N,R,3).mean(axis=(1,3))+rng.normal(0,1.2,(N,N,3))
    return np.clip(im,0,255)

def body(spec,rng):
    img=scene(rng)
    fl=spec['fluff']; fe=1.2+5.0*fl
    sz=spec['size']
    cx=S*(0.46+rng.uniform(0,0.10)); cy=S*(0.52+rng.uniform(-0.03,0.03))
    rx,ry=S*0.26*sz,S*0.15*sz
    inside=ell(cy,cx,ry,rx)
    ground=cy+ry*0.3+S*0.19*sz
    legs=np.zeros((S,S),bool)
    for fx in (-0.55,-0.2,0.25,0.6):
        lx=cx+rx*fx
        legs|=(np.abs(XX-lx)<S*0.024*sz)&(YY>cy+ry*0.3)&(YY<ground)
    hr=S*0.10*sz*spec.get('head_scale',1.0)*spec.get('head_size',1.0)
    hx=cx+rx*0.95; hy=cy-ry*1.05
    head=ell(hy,hx,hr*1.02,hr)
    neck=ell((cy+hy)/2-ry*0.05,(cx+hx)/2,ry*0.95,rx*0.55)
    tail=np.zeros((S,S),bool)
    if spec.get('tail')=='curl':
        for aa in np.linspace(0,1,60):
            ty=cy-ry*0.7-S*0.08*sz*np.sin(aa*2.6); tx=cx-rx*1.02-aa*S*0.05
            tail|=ell(ty,tx,S*0.018*sz,S*0.018*sz)
    elif spec.get('tail')=='up':
        for aa in np.linspace(0,1,40):
            ty=cy-ry*0.5-aa*S*0.20; tx=cx-rx*1.0+aa*S*0.02
            tail|=ell(ty,tx,S*0.015,S*0.015)
    else:
        tail|=ell(cy-ry*0.25,cx-rx*1.08,S*0.10*sz,S*0.017)
    et=spec['ear']
    ears=np.zeros((S,S),bool)
    for sd in (-1,1):
        if et=='tri': ears|=tri(hx+sd*hr*0.60,hy-hr*1.85,hr*0.40,lean=sd*hr*0.16)
        elif et=='cat': ears|=tri(hx+sd*hr*0.52,hy-hr*1.9,hr*0.36,lean=sd*hr*0.10)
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
        elif pn=='ticking': m=(nz(rng,1.0)>1.1)&inside
        elif pn=='patch_eye': m=ell(hy-hr*0.05,hx+(hr*0.45 if rng.random()<0.5 else -hr*0.45),hr*0.62,hr*0.55)
        elif pn=='cheeks': m=head&(YY>hy-hr*0.1)&(YY<hy+hr*0.3)
        elif pn=='beard': m=ell(hy+hr*0.72,hx,hr*0.30,hr*0.42)
        elif pn=='saddle': m=(ell(cy-ry*0.35,cx,ry*0.95,rx*0.85))|(head&(YY<hy-hr*0.05))|(ears&(XX<hx))
        elif pn=='brindle': m=(np.sin(YS*80+nz(rng,6)*12)>0.1)&inside
        elif pn=='white_chest': m=(ell(cy-ry*0.15,cx+rx*0.45,ry*0.8,rx*0.42))|neck
        elif pn=='white_paws': m=legs&(YY>ground-S*0.05)
        elif pn=='tan_points': m=(head&ell(hy+hr*0.2,hx,hr*0.7,hr*0.8))|legs&(YY<ground-S*0.08)|(ell(cy+ry*0.3,cx-rx*0.6,ry*0.5,rx*0.3))
        elif pn=='back_patch': m=ell(cy-ry*0.35,cx+(rng.choice([-1,1]))*rx*0.5,ry*0.9,rx*0.5)
        elif pn=='gloves': m=legs&(YY>ground-S*0.04)
        else: m=np.zeros((S,S),bool)
        aa=soft(m,3.0+3.0*fl)*(alpha>0.05)
        col=col*(1-aa[...,None])+np.array(c,float)[None,None,:]*aa[...,None]
    light=(1.12-0.22*YS)*(0.78+0.22*soft(alpha,5))
    col=np.clip(col*light[...,None],0,255)
    img=img*(1-alpha[...,None])+col*alpha[...,None]
    sh=soft(ell(ground+S*0.01,cx,S*0.025,rx*1.2),8)*0.32
    img=img*(1-sh[...,None])
    img=gaussian_filter(img,(2,2,0))*rng.uniform(0.93,1.07)
    im=img.reshape(N,R,N,R,3).mean(axis=(1,3))+rng.normal(0,1.2,(N,N,3))
    return np.clip(im,0,255)

def render(spec,pose,rng):
    return portrait(spec,rng) if pose=='portrait' else body(spec,rng)
'''
open('/work/render3.py','w').write(code)
print("render3 written")
