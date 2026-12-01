# WHY: Write render2.py: improved heads with head size/shape params, cat whiskers,
# slit pupils, breed-specific muzzles, mane. Designed from breed knowledge.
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

def scene(rng):
    bg=rng.choice(['grass','floor','sofa','wall','sky'])
    if bg=='grass': img=np.array([92,118,60])[None,None,:]+nz(rng,25)[...,None]*26+nz(rng,3.5)[...,None]*10
    elif bg=='floor':
        plank=(np.sin(XS*26+rng.uniform(0,6))>0)
        img=np.array([138,102,66])[None,None,:]*(0.88+0.20*soft(plank,3))[...,None]+nz(rng,6)[...,None]*8
    elif bg=='sofa':
        c=np.array([(120,110,145),(95,105,125),(150,130,100),(105,125,105),(140,140,150),(170,150,120)][int(rng.integers(6))],float)
        img=c[None,None,:]+nz(rng,1.1)[...,None]*7+nz(rng,12)[...,None]*12
    elif bg=='wall': img=np.array([188,180,170])[None,None,:]*(1.06-0.25*YS)[...,None]+nz(rng,8)[...,None]*7
    else:
        img=np.array([168,188,206])[None,None,:]*(1-YS)[...,None]+np.array([205,212,214])[None,None,:]*YS[...,None]+nz(rng,10)[...,None]*6
    img=gaussian_filter(img,(12,12,0))
    r2=(YS-0.5)**2+(XS-0.5)**2
    return img*(1-0.18*r2)[...,None]

def head(spec,rng):
    img=scene(rng)
    hr=S*0.27*spec.get('head_size',1.0)
    hy=S*(0.48+rng.uniform(-0.02,0.02)); hx=S*(0.50+rng.uniform(-0.03,0.03))
    fl=spec['fluff']
    a=ell(hy,hx,hr*spec.get('head_h',1.06),hr)
    fe=1.2+5.0*fl
    alpha=soft(a,fe)
    et=spec['ear']
    for sd in (-1,1):
        if et=='tri': m=tri(hx+sd*hr*0.60,hy-hr*1.85,hr*0.40,lean=sd*hr*0.16)
        elif et=='cat': m=tri(hx+sd*hr*0.52,hy-hr*1.9,hr*0.36,lean=sd*hr*0.10)
        else: m=ell(hy+hr*0.35*spec.get('ear_len',1.0),hx+sd*hr*1.05,hr*1.0*spec.get('ear_len',1.0),hr*0.42)
        ae=soft(m,fe*1.0)
        alpha=np.maximum(alpha,ae*0.99)
    base=np.array(spec['base'],float)
    tex=nz(rng,0.9)*(3+4*fl)+gaussian_filter(nz(rng,1.0),(0.8,2.0+3.0*fl))*(6+16*fl)+nz(rng,4.0+3.0*fl)*(5*fl)
    col=base[None,None,:]+tex[...,None]
    for (pn,c) in spec.get('patterns',[]):
        if pn=='cap': m=(YY<hy-hr*0.12)
        elif pn=='mask': m=(ell(hy-hr*0.05,hx,hr*0.62,hr*0.75)|ell(hy-hr*0.2,hx-hr*0.45,hr*0.4,hr*0.45)|ell(hy-hr*0.2,hx+hr*0.45,hr*0.4,hr*0.45))|(YY<hr*0.7)
        elif pn=='blaze': m=(np.abs(XX-hx)<hr*0.20)&(YY<hy+hr*0.62)
        elif pn=='urajiro': m=(YY>hy-hr*0.15)
        elif pn=='ticking': m=(nz(rng,1.0)>1.1)
        elif pn=='patch_eye': m=ell(hy-hr*0.05,hx+(hr*0.45 if rng.random()<0.5 else -hr*0.45),hr*0.62,hr*0.55)
        elif pn=='cheeks': m=(YY>hy-hr*0.1)
        elif pn=='beard': m=ell(hy+hr*0.72,hx,hr*0.30,hr*0.42)
        else: m=np.zeros((S,S),bool)
        aa=soft(m,3.0+3.0*fl)*(alpha>0.05)
        col=col*(1-aa[...,None])+np.array(c,float)[None,None,:]*aa[...,None]
    mzn=spec.get('muzzle_len',1.0); mzw=spec.get('muzzle_w',1.0)
    mz=ell(hy+hr*0.55*mzn,hx,hr*0.50*mzn,hr*0.42*mzw)
    am=soft(mz,fe*0.9)*(alpha>0.05)
    mcol=np.array(spec.get('muzzle',spec['base']),float)[None,None,:]+tex[...,None]*0.6
    col=col*(1-am[...,None])+mcol*am[...,None]
    light=(1.10-0.20*YS)*(0.80+0.20*soft(alpha,4))
    col=np.clip(col*light[...,None],0,255)
    img=img*(1-alpha[...,None])+col*alpha[...,None]
    # face details
    cat=spec.get('eye')=='cat'
    iris=np.array(spec.get('iris',(110,155,205)) if cat else (45,33,26),float)
    ey=hy-hr*0.08; exo=hr*(0.42 if cat else 0.40)
    eyr=hr*(0.125 if cat else 0.115)
    for sd in (-1,1):
        ex=hx+sd*exo
        ash=soft(ell(ey,ex,eyr*1.4,eyr*1.4),2.5)
        img=img*(1-ash[...,None]*0.4)+np.array([70,55,45])*ash[...,None]*0.4
        ae=soft(ell(ey,ex,eyr,eyr*1.15),1.2)
        img=img*(1-ae[...,None])+iris*ae[...,None]
        if cat:
            ap=soft(ell(ey,ex,eyr*0.95,eyr*0.28),0.9)
            img=img*(1-ap[...,None])+np.array([22,18,18])*ap[...,None]
        ac=soft(ell(ey-eyr*0.35,ex-eyr*0.35,eyr*0.30,eyr*0.35),0.8)
        img=img*(1-ac[...,None]*0.95)+np.array([252,252,250])*ac[...,None]*0.95
    ny=hy+hr*0.55*mzn+hr*0.08
    an=soft(ell(ny,hx,hr*0.11,hr*0.13),1.5)
    img=img*(1-an[...,None])+np.array(spec.get('nose',(30,25,22)),float)*an[...,None]
    if not cat:
        am2=soft(ell(ny+hr*0.10,hx,hr*0.085,hr*0.028),1.2)*0.55
        img=img*(1-am2[...,None])+(np.array(spec.get('nose',(30,25,22)),float)*0.7)*am2[...,None]
    if cat:  # whiskers
        for sd in (-1,1):
            for k in range(4):
                wy=ny-hr*0.10+k*hr*0.055
                wx=hx+sd*hr*0.45
                ww=soft(ell(wy,wx+sd*hr*0.35,hr*0.012,hr*0.42),1.2)*0.5
                img=img*(1-ww[...,None])+np.array([248,248,246])*ww[...,None]
    img=gaussian_filter(img,(2,2,0))
    img=img*rng.uniform(0.93,1.07)
    im=img.reshape(N,R,N,R,3).mean(axis=(1,3))+rng.normal(0,1.2,(N,N,3))
    return np.clip(im,0,255)
'''
open('/work/render2.py','w').write(code)
print("render2 written")
