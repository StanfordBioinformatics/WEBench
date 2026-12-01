# WHY: Write render6.py: colorpoint cat renderer with strong point contrast (seal mask,
# dark ears/tail/paws), cream body, blue eyes, whiskers; plus parametrizable mask strength.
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
def colorpoint_cat(spec,rng,pose):
    img=scene(rng)
    fl=spec['fluff']; fe=1.2+5.0*fl
    if pose=='sit':
        ground=S*0.90
        bcx=S*(0.50+rng.uniform(-0.02,0.02)); bcy=S*0.62
        body=ell(bcy,bcx,S*0.27,S*0.22)
        legs=np.zeros((S,S),bool)
        for fx in (-0.45,0.45):
            lx=bcx+S*0.22*fx
            legs|=(np.abs(XX-lx)<S*0.030)&(YY>S*0.52)&(YY<ground+S*0.005)
        hr=S*0.155*spec.get('head_size',1.0); hy=S*0.35; hx=bcx
        head=ell(hy,hx,hr*1.05,hr*0.95)
        neck=ell(hy+hr*1.0,hx,hr*0.9,hr*0.8)
        ears=np.zeros((S,S),bool)
        for sd in (-1,1):
            ears|=tri(hx+sd*hr*0.55,hy-hr*1.75,hr*0.34,lean=sd*hr*0.08)
        tail=ell(ground-S*0.035,bcx+S*0.24,S*0.055,S*0.30)
        inside=body|legs|head|neck|ears|tail
        alpha=soft(inside,fe)
        base=np.array(spec['base'],float); pt=np.array(spec['point'],float)
        col=fur_texture(rng,fl,base)
        # points: ears, face mask, tail, paws
        pts=np.zeros((S,S),bool)
        pts|=ears
        # face mask: covers forehead/around eyes/muzzle, gradient by spec
        mh=spec.get('mask_h',0.78); mw=spec.get('mask_w',0.85); mo=spec.get('mask_off',0.05)
        pts|=ell(hy+hr*mo,hx,hr*mh,hr*mw)&head
        pts|=tail
        if spec.get('paw_points',False): pts|=legs&(YY>ground-S*0.16)
        if spec.get('tail_point',True): pts|=tail
        # body shading: slight warm tone toward points (back darker)
        aa=soft(pts,3.0+3.0*fl)*(alpha>0.05)
        col=col*(1-aa[...,None])+pt[None,None,:]*aa[...,None]
        # white gloves (Birman)
        if spec.get('gloves',False):
            gm=legs&(YY>ground-S*0.10)
            ag=soft(gm,2.0+2.0*fl)*(alpha>0.05)
            col=col*(1-ag[...,None])+np.array([252,252,250])[None,None,:]*ag[...,None]
        # blaze (Ragdoll inverted V)
        if spec.get('blaze',False):
            bm=soft((np.abs(XX-hx)<hr*0.24)&(YY<hy+hr*0.55),3.0)*(alpha>0.05)
            col=col*(1-bm[...,None])+np.array([252,250,246])[None,None,:]*bm[...,None]
        light=(1.12-0.22*YS)*(0.78+0.22*soft(alpha,5))
        col=np.clip(col*light[...,None],0,255)
        img=img*(1-alpha[...,None])+col*alpha[...,None]
        sh=soft(ell(ground+S*0.012,bcx,S*0.030,S*0.30),9)*0.32
        img=img*(1-sh[...,None])
        hy_,hx_,hr_=hy,hx,hr
    else:  # portrait
        hr=S*0.20*spec.get('head_size',1.0)
        hy=S*(0.40+rng.uniform(-0.02,0.02)); hx=S*(0.50+rng.uniform(-0.03,0.03))
        alpha=soft(ell(hy,hx,hr*1.06,hr*1.02),fe)
        ears=np.zeros((S,S),bool)
        for sd in (-1,1):
            ears|=tri(hx+sd*hr*0.55,hy-hr*1.95,hr*0.38,lean=sd*hr*0.10)
        chy=hy+hr*1.35
        a=soft(ell(chy,hx,S*0.30*spec.get('chest',1.0),S*0.34),fe*1.2)
        alpha=np.maximum(alpha,a*0.99)
        alpha=np.maximum(alpha,soft(ears,fe*0.8)*0.99)
        base=np.array(spec['base'],float); pt=np.array(spec['point'],float)
        col=fur_texture(rng,fl,base)
        pts=ears.copy()
        mh=spec.get('mask_h',0.78); mw=spec.get('mask_w',0.85); mo=spec.get('mask_off',0.05)
        pts|=ell(hy+hr*mo,hx,hr*mh,hr*mw)&(alpha>0.05)
        aa=soft(pts,3.0+3.0*fl)*(alpha>0.05)
        col=col*(1-aa[...,None])+pt[None,None,:]*aa[...,None]
        if spec.get('blaze',False):
            bm=soft((np.abs(XX-hx)<hr*0.24)&(YY<hy+hr*0.60),3.0)*(alpha>0.05)
            col=col*(1-bm[...,None])+np.array([252,250,246])[None,None,:]*bm[...,None]
        light=(1.12-0.22*YS)*(0.78+0.22*soft(alpha,5))
        col=np.clip(col*light[...,None],0,255)
        img=img*(1-alpha[...,None])+col*alpha[...,None]
        hy_,hx_,hr_=hy,hx,hr
    # face: blue almond eyes, dark nose
    iris=np.array(spec.get('iris',[100,150,205]),float)
    ey=hy_-hr_*0.05; exo=hr_*0.46; eyr=hr_*0.14
    for sd in (-1,1):
        ex=hx_+sd*exo
        ash=soft(ell(ey,ex,eyr*1.5,eyr*1.45),2.2)
        img=img*(1-ash[...,None]*0.42)+np.array([70,55,45])*ash[...,None]*0.42
        ae=soft(ell(ey,ex,eyr,eyr*1.2),1.0)
        img=img*(1-ae[...,None])+iris*ae[...,None]
        ap=soft(ell(ey,ex,eyr*1.0,eyr*0.22),0.7)
        img=img*(1-ap[...,None])+np.array([20,16,16])*ap[...,None]
        ac=soft(ell(ey-eyr*0.4,ex-eyr*0.4,eyr*0.30,eyr*0.36),0.7)
        img=img*(1-ac[...,None]*0.95)+np.array([252,252,250])*ac[...,None]*0.95
    ny=hy_+hr_*0.50
    ncol=np.array(spec.get('nose',[190,150,145]),float)
    an=soft(ell(ny,hx_,hr_*0.09,hr_*0.10),1.0)
    img=img*(1-an[...,None])+ncol*an[...,None]
    am2=soft(ell(ny+hr_*0.07,hx_,hr_*0.055,hr_*0.022),0.8)*0.5
    img=img*(1-am2[...,None])+(ncol*0.75)*am2[...,None]
    for sd in (-1,1):
        for k in range(5):
            wy=ny-hr_*0.06+k*hr_*0.045
            ww=soft(ell(wy,hx_+sd*hr_*0.85,hr_*0.010,hr_*0.45),0.9)*0.5
            img=img*(1-ww[...,None])+np.array([250,250,248])*ww[...,None]
    img=gaussian_filter(img,(2,2,0))*rng.uniform(0.93,1.07)
    im=img.reshape(N,R,N,R,3).mean(axis=(1,3))+rng.normal(0,1.2,(N,N,3))
    return np.clip(im,0,255)
'''
open('/work/render6.py','w').write(code)
print("render6 written")
