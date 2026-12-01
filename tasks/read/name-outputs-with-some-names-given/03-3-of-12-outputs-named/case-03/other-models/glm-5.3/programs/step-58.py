# WHY: Write render4.py: renderer with breed-distinctive features (wrinkles, ruff/mane,
# ear fringe, lip line, fall over eyes, mask coverage params, urajiro, gloves, saddle).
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
BGS=[(150,145,138),(120,110,145),(95,105,125),(150,130,100),(105,125,105),(170,150,120),(92,118,60),(138,102,66),(160,158,150)]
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
def portrait(spec,rng):
    img=scene(rng)
    hr=S*0.20*spec.get('head_size',1.0)
    hy=S*(0.40+rng.uniform(-0.02,0.02)); hx=S*(0.50+rng.uniform(-0.03,0.03))
    fl=spec['fluff']; fe=1.2+5.0*fl
    ruff=spec.get('ruff',0.0)
    # ruff: outer fluffy ring (pom mane)
    a_out=soft(ell(hy,hx,hr*(1.06+0.35*ruff),hr*(1.02+0.38*ruff)),fe*(1+0.6*ruff))
    alpha=a_out
    et=spec['ear']
    for sd in (-1,1):
        if et=='tri': m=tri(hx+sd*hr*0.60,hy-hr*1.85,hr*0.40,lean=sd*hr*0.16); a=soft(m,fe)
        elif et=='cat': m=tri(hx+sd*hr*0.55,hy-hr*1.95,hr*0.38,lean=sd*hr*0.10); a=soft(m,fe*0.8)
        else:
            el=spec.get('ear_len',1.0)
            m=ell(hy+hr*0.35*el,hx+sd*hr*1.05,hr*1.0*el,hr*0.42); a=soft(m,fe*1.2)
        alpha=np.maximum(alpha,a*0.99)
    chy=hy+hr*(1.35-0.2*ruff)
    a=soft(ell(chy,hx,S*0.30*spec.get('chest',1.0),S*0.34),fe*1.2)
    alpha=np.maximum(alpha,a*0.99)
    base=np.array(spec['base'],float)
    col=fur_texture(rng,fl,base)
    # ruff lighter shade ring
    if ruff>0:
        ring=(ell(hy,hx,hr*(1.0+0.3*ruff),hr*(1.0+0.34*ruff)))&(~ell(hy-hr*0.1,hx,hr*0.9,hr*0.9))
        aa=soft(ring,fe*1.2)*(alpha>0.05)
        col=col*(1-aa[...,None])+np.array(spec.get('ruff_col',spec['base']),float)[None,None,:]*aa[...,None]
    for (pn,c) in spec.get('patterns',[]):
        if pn=='cap': m=(YY<hy-hr*0.12)
        elif pn=='mask':
            mh=spec.get('mask_h',0.62); mw=spec.get('mask_w',0.75); mo=spec.get('mask_off',-0.05)
            cover=spec.get('mask_cover_muzzle',True)
            m=ell(hy+hr*mo,hx,hr*mh,hr*mw)
            if cover: m=m|ell(hy+hr*0.45,hx,hr*0.42,hr*0.45)
            else: m=m&(~ell(hy+hr*0.42,hx,hr*0.30,hr*0.40))
            m=m|(YY<hr*0.85)
        elif pn=='blaze': m=(np.abs(XX-hx)<hr*spec.get('blaze_w',0.20))&(YY<hy+hr*0.62)
        elif pn=='urajiro': m=(YY>hy-hr*0.05)
        elif pn=='ticking': m=(nz(rng,1.0)>spec.get('tick_thr',1.1))
        elif pn=='patch_eye':
            both=spec.get('patch_both',False)
            if both: m=ell(hy-hr*0.05,hx-hr*0.45,hr*0.62,hr*0.55)|ell(hy-hr*0.05,hx+hr*0.45,hr*0.62,hr*0.55)
            else: m=ell(hy-hr*0.05,hx+(hr*0.45 if rng.random()<0.5 else -hr*0.45),hr*0.62,hr*0.55)
        elif pn=='cheeks': m=(YY>hy-hr*0.1)&(YY<hy+hr*0.3)
        elif pn=='beard': m=ell(hy+hr*0.72,hx,hr*0.30,hr*0.42)
        elif pn=='saddle': m=(YY<hy-hr*0.05)
        elif pn=='brindle': m=(np.sin(YS*80+nz(rng,6)*12)>0.1)
        elif pn=='white_chest': m=(YY>chy-S*0.03)&(np.abs(XX-hx)<S*0.15)
        else: m=np.zeros((S,S),bool)
        aa=soft(m,spec.get('pat_soft',3.0)+3.0*fl)*(alpha>0.05)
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
    # feature extras
    feats=spec.get('feats',[])
    if 'wrinkles' in feats:
        for k,off in enumerate([0.55,0.75,0.95]):
            wm=soft(ell(hy+hr*0.28*off,hx,hr*0.05,hr*0.5*mzw),2.0)*0.35
            img=img*(1-wm[...,None])+np.array(spec['base'])*0.55*wm[...,None]
        fm=soft(ell(hy-hr*0.35,hx,hr*0.06,hr*0.6),3)*0.25
        img=img*(1-fm[...,None])+np.array(spec['base'])*0.6*fm[...,None]
    if 'lip' in feats:
        lm=soft(ell(hy+hr*0.55*mzn+hr*0.13,hx,hr*0.05,hr*0.40*mzw),1.5)*0.4
        img=img*(1-lm[...,None])+np.array([60,45,40])*lm[...,None]
    if 'fall' in feats:
        fb=soft((YY>hy-hr*0.25)&(YY<hy+hr*0.05)&(np.abs(XX-hx)<hr*0.8),6)*0.5
        img=img*(1-fb[...,None])+np.array(spec['base'])*1.02*fb[...,None]
        for k in range(3):
            st=soft(np.abs(XX-(hx-hr*0.3+k*hr*0.3))<hr*0.05,2)*0.3
            img=img*(1-st[...,None]*0.5)+np.array(spec['base'])*0.85*st[...,None]*0.5
    cat=spec.get('eye')=='cat'
    iris=np.array(spec.get('iris',(45,33,26)) if not cat else (105,150,200),float)
    ey=hy-hr*0.08; exo=hr*(0.44 if cat else 0.40); eyr=hr*(0.125 if cat else 0.11)
    for sd in (-1,1):
        ex=hx+sd*exo
        ash=soft(ell(ey,ex,eyr*1.45,eyr*1.4),2.0)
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
def render(spec,rng):
    return portrait(spec,rng)
'''
open('/work/render4.py','w').write(code)
print("render4 written")
