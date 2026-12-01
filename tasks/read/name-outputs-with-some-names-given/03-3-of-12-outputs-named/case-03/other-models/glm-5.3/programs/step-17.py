# WHY: Write a reusable photo-like renderer module (/work/render.py): pets in homes/outdoors
# (blurred grass/floor/sofa/wall/sky backgrounds), fur texture, feathered silhouettes,
# breed markings, poses (head closeup / body side view) with size cues, contact shadows.
# Inputs for EXECUTE are constructed from world knowledge of breed appearance.
code = r'''
import numpy as np
from scipy.ndimage import gaussian_filter

S = 512; N = 64; R = S//N
YY, XX = np.mgrid[0:S,0:S].astype(np.float64)
YS, XS = YY/S, XX/S

def nz(rng, sig): return gaussian_filter(rng.standard_normal((S,S)), sig)
def ell(y0,x0,ry,rx): return (((YY-y0)/ry)**2+((XX-x0)/rx)**2)<=1.0
def soft(m,s): return np.clip(gaussian_filter(np.asarray(m,float),s),0,1)
def tri(cx,top,half,lean=0.0):
    base=top+half*2.6
    x1,y1,x2,y2,x3,y3=cx-half,base,cx+half,base,cx+lean,top
    d=(y2-y3)*(x1-x3)+(x3-x2)*(y1-y3)
    a=((y2-y3)*(XX-x3)+(x3-x2)*(YY-y3))/d
    b=((y3-y1)*(XX-x3)+(x1-x3)*(YY-y3))/d
    return (a>=-1e-9)&(b>=-1e-9)&(a+b<=1+1e-9)

SOFA=[(120,110,145),(95,105,125),(150,130,100),(105,125,105),(140,140,150),(170,150,120)]
def scene(rng):
    bg = rng.choice(['grass','floor','sofa','wall','sky'])
    if bg=='grass':
        img = np.array([92,118,60])[None,None,:]+nz(rng,25)[...,None]*26+nz(rng,3.5)[...,None]*10
    elif bg=='floor':
        plank=(np.sin(XS*26+rng.uniform(0,6))>0)
        img = np.array([138,102,66])[None,None,:]*(0.88+0.20*soft(plank,3))[...,None]+nz(rng,6)[...,None]*8
    elif bg=='sofa':
        c=np.array(SOFA[int(rng.integers(len(SOFA)))],float)
        img = c[None,None,:]+nz(rng,1.1)[...,None]*7+nz(rng,12)[...,None]*12
    elif bg=='wall':
        img = np.array([188,180,170])[None,None,:]*(1.06-0.25*YS)[...,None]+nz(rng,8)[...,None]*7
    else:
        img = np.array([168,188,206])[None,None,:]*(1-YS)[...,None]+np.array([205,212,214])[None,None,:]*YS[...,None]+nz(rng,10)[...,None]*6
    img = gaussian_filter(img,(12,12,0))
    r2=(YS-0.5)**2+(XS-0.5)**2
    img = img*(1-0.18*r2)[...,None]
    return img

def geometry(spec,pose,rng):
    g={}
    if pose=='body':
        size=spec['size']
        cx=S*(0.46+rng.uniform(0,0.10)); cy=S*(0.50+rng.uniform(-0.03,0.03))
        rx,ry=S*0.28*size,S*0.16*size
        g['body']=ell(cy,cx,ry,rx)
        legs=np.zeros((S,S),bool)
        for fx in (-0.55,-0.2,0.25,0.6):
            lx=cx+rx*fx
            legs |= (np.abs(XX-lx)<S*0.026*size)&(YY>cy+ry*0.3)&(YY<cy+ry*0.3+S*0.20*size)
        g['legs']=legs; g['ground']=cy+ry*0.3+S*0.20*size
        hr=S*0.105*size*spec.get('head_scale',1.0)
        hx=cx+rx*0.92; hy=cy-ry*1.05
        g['head']=ell(hy,hx,hr*1.02,hr)
        g['neck']=ell((cy+hy)/2-ry*0.1,(cx+hx)/2,ry*0.9,rx*0.55)
        t=np.zeros((S,S),bool)
        if spec.get('tail')=='curl':
            for a in np.linspace(0,1,60):
                ty=cy-ry*0.7-45*size*np.sin(a*2.6); tx=cx-rx*1.02-a*0.05*S
                t|=ell(ty,tx,S*0.020*size,S*0.020*size)
        else:
            t|=ell(cy-ry*0.25,cx-rx*1.08,S*0.11*size,S*0.018*size)
        g['tail']=t
        g['cx']=cx; g['cy']=cy; g['rx']=rx; g['ry']=ry
    else:
        hr=S*0.27; hx=S*0.5; hy=S*0.5
        g['head']=ell(hy,hx,hr*1.06,hr)
        g['legs']=np.zeros((S,S),bool); g['tail']=np.zeros((S,S),bool)
        g['body']=np.zeros((S,S),bool); g['neck']=np.zeros((S,S),bool)
        g['cx']=hx; g['cy']=hy; g['rx']=hr; g['ry']=hr; g['ground']=S*0.95
    hr,hx,hy=g['hr'],g['hx'],g['hy']=hr,hx,hy
    et=spec['ear']; ears=np.zeros((S,S),bool)
    if et=='tri':
        for sd in (-1,1): ears|=tri(hx+sd*hr*0.60,hy-hr*1.85,hr*0.40,lean=sd*hr*0.16)
    elif et=='cat':
        for sd in (-1,1): ears|=tri(hx+sd*hr*0.52,hy-hr*1.9,hr*0.36,lean=sd*hr*0.10)
    else:
        eln=spec.get('ear_len',1.0)
        for sd in (-1,1): ears|=ell(hy+hr*0.35*eln,hx+sd*hr*1.05,hr*1.0*eln,hr*0.42)
    g['ears']=ears
    mln=spec.get('muzzle_len',1.0); mwd=spec.get('muzzle_w',1.0)
    g['muzzle']=ell(hy+hr*0.55*mln,hx,hr*0.50*mln,hr*0.42*mwd)
    g['mlen']=mln
    return g

def pat_cap(g,rng):
    hr,hx,hy=g['hr'],g['hx'],g['hy']
    return (YY<hy-hr*0.12)&(g['head']|g['ears'])
def pat_patch_eye(g,rng):
    hr,hx,hy=g['hr'],g['hx'],g['hy']; sd=1 if rng.random()<0.5 else -1
    return ell(hy-hr*0.05,hx+sd*hr*0.45,hr*0.62,hr*0.55)&(g['head']|g['ears'])
def pat_mask(g,rng):
    hr,hx,hy=g['hr'],g['hx'],g['hy']
    m = g['ears']|g['muzzle']|(ell(hy-hr*0.05,hx,hr*0.62,hr*0.75)&g['head'])
    if g['legs'].any(): m |= g['legs']&(YY>g['ground']-S*0.06)
    m |= g['tail']
    return m
def pat_blaze(g,rng):
    hr,hx,hy=g['hr'],g['hx'],g['hy']
    return (np.abs(XX-hx)<hr*0.20)&(YY<hy+hr*0.62)&(g['head']|g['muzzle'])
def pat_white_chest(g,rng):
    return (g['body']&(YY>g['cy']+g['ry']*0.10)&(XX>g['cx']+g['rx']*0.15))|(g['neck']&(XX>g['cx']+g['rx']*0.2))
def pat_white_paws(g,rng):
    return g['legs']&(YY>g['ground']-S*0.05)
def pat_tan_points(g,rng):
    hr,hx,hy=g['hr'],g['hx'],g['hy']
    m=g['muzzle']|((ell(hy-hr*0.18,hx-hr*0.42,hr*0.16,hr*0.18)|ell(hy-hr*0.18,hx+hr*0.42,hr*0.16,hr*0.18))&g['head'])
    m |= g['legs']&(YY<g['ground']-S*0.09)
    return m
def pat_urajiro(g,rng):
    hr,hx,hy=g['hr'],g['hx'],g['hy']
    m=(g['head']|g['muzzle'])&(YY>hy-hr*0.15)
    m |= g['body']&(YY>g['cy']+g['ry']*0.35)
    m |= g['neck']
    m |= g['legs']&(XX>g['cx']-g['rx']*0.9)
    return m
def pat_saddle(g,rng):
    hr,hx,hy=g['hr'],g['hx'],g['hy']
    m=g['body']&(YY<g['cy']-g['ry']*0.1)
    m |= (YY<hy-hr*0.15)&(np.abs(XX-hx)<hr*0.85)&(g['head']|g['ears'])
    return m
def pat_ticking(g,rng):
    return (nz(rng,1.0)>1.05)&(g['body']|g['legs']|g['head']|g['ears'])
def pat_gloves(g,rng):
    return g['legs']&(YY>g['ground']-S*0.045)
def pat_brindle(g,rng):
    st=(np.sin(YS*90+nz(rng,6)*10)>0.15)
    return st&(g['body']|g['legs'])
def pat_ear_col(g,rng):
    return g['ears']
def pat_back_patch(g,rng):
    sd=1 if rng.random()<0.5 else -1
    return ell(g['cy']-g['ry']*0.4,g['cx']+sd*g['rx']*0.5,g['ry']*0.95,g['rx']*0.55)&g['body']
def pat_beard(g,rng):
    hr,hx,hy=g['hr'],g['hx'],g['hy']
    return ell(hy+hr*0.72,hx,hr*0.30,hr*0.42)&(g['head']|g['muzzle'])

PATS={'cap':pat_cap,'patch_eye':pat_patch_eye,'mask':pat_mask,'blaze':pat_blaze,
 'white_chest':pat_white_chest,'white_paws':pat_white_paws,'tan_points':pat_tan_points,
 'urajiro':pat_urajiro,'saddle':pat_saddle,'ticking':pat_ticking,'gloves':pat_gloves,
 'brindle':pat_brindle,'ears':pat_ear_col,'back_patch':pat_back_patch,'beard':pat_beard}

def paint(spec,g,rng):
    fluff=spec['fluff']
    base=np.array(spec['base'](rng) if callable(spec['base']) else spec['base'],float)
    col=np.zeros((S,S,3)); col[:]=base
    tex = nz(rng,0.9)*(3+4*fluff)
    tex += gaussian_filter(nz(rng,1.0),(0.8,2.0+3.0*fluff))*(6+16*fluff)
    tex += nz(rng,4.0+3.0*fluff)*(5*fluff)
    col = col+tex[...,None]
    for (pn,c) in spec.get('patterns',[]):
        m = PATS[pn](g,rng)
        a = soft(m,2.5+3.0*fluff)
        cc = np.array(c(rng) if callable(c) else c,float)
        col = col*(1-a[...,None])+cc[None,None,:]*a[...,None]
    return col

def draw_face(img,spec,g,alpha):
    hr,hx,hy=g['hr'],g['hx'],g['hy']
    if spec.get('eye')=='cat':
        iris=(110,155,205)
    else:
        iris=(45,33,26)
    for sd in (-1,1):
        ey,ex=hy-hr*0.05,hx+sd*hr*0.42
        a=soft(ell(ey,ex,hr*0.115,hr*0.13),1.5)
        img[:]=img*(1-a[...,None])+np.array(iris)*a[...,None]
        if spec.get('eye')=='cat':
            a2=soft(ell(ey,ex,hr*0.11,hr*0.045),1.0)
            img[:]=img*(1-a2[...,None])+np.array([22,18,18])*a2[...,None]
        a3=soft(ell(ey-hr*0.035,ex-hr*0.04,hr*0.03,hr*0.035),0.8)
        img[:]=img*(1-a3[...,None]*0.95)+np.array([252,252,250])*a3[...,None]*0.95
    ny=hy+hr*0.55*g['mlen']+hr*0.08
    an=soft(ell(ny,hx,hr*0.11,hr*0.13),1.5)
    img[:]=img*(1-an[...,None])+np.array(spec.get('nose',(30,25,22)))*an[...,None]
    am=soft(ell(ny+hr*0.10,hx,hr*0.085,hr*0.028),1.2)*0.55
    img[:]=img*(1-am[...,None])+np.array(spec.get('nose',(30,25,22]))*0.7)*am[...,None]

def render(spec,pose,rng):
    bg=scene(rng)
    g=geometry(spec,pose,rng)
    col=paint(spec,g,rng)
    inside=g['head']|g['ears']|g['body']|g['legs']|g['tail']|g['neck']
    alpha=soft(inside,1.2+5.0*spec['fluff'])
    light=(1.10-0.20*YS)*(0.80+0.20*soft(alpha,4))
    col=np.clip(col*light[...,None],0,255)
    if pose=='body':
        sh=soft(ell(g['ground']+S*0.012,g['cx'],S*0.028,g['rx']*1.15),9)*0.35
        bg=bg*(1-sh[...,None])
    img=bg*(1-alpha[...,None])+col*alpha[...,None]
    draw_face(img,spec,g,alpha)
    img=gaussian_filter(img,(2,2,0))
    img=img*rng.uniform(0.93,1.07)
    im=img.reshape(N,R,N,R,3).mean(axis=(1,3))
    im=im+rng.normal(0,1.2,im.shape)
    return np.clip(im,0,255)
'''
open('/work/render.py','w').write(code)

import numpy as np, sys
sys.path.insert(0,'/work')
import render as rd

def jitter(base, lo, hi):
    return lambda rng: tuple(np.array(base)*rng.uniform(lo,hi))

SPECS = {
 0: dict(name='am_bulldog', size=0.85, fluff=0.12, ear='drop', ear_len=0.55, tail='drop',
         muzzle_len=0.85, muzzle_w=1.25, head_scale=1.15,
         base=jitter((246,244,240),0.95,1.02), nose=(25,22,20),
         patterns=[('patch_eye',(155,100,58))]),
 1: dict(name='apbt', size=0.80, fluff=0.08, ear='drop', ear_len=0.55, tail='drop',
         muzzle_len=1.0, muzzle_w=1.05, head_scale=1.1,
         base=jitter((172,122,78),0.85,1.05), nose=(28,24,22),
         patterns=[('white_chest',(246,244,240))]),
 2: dict(name='beagle', size=0.72, fluff=0.18, ear='drop', ear_len=1.25, tail='drop',
         muzzle_len=1.0, muzzle_w=0.9,
         base=lambda rng: (244,242,238), nose=(30,26,23),
         patterns=[('saddle',(48,45,44)),('cap',(48,45,44)),('tan_points',(168,112,58)),
                   ('blaze',(248,246,242)),('white_chest',(248,246,242)),('white_paws',(248,246,242))]),
 3: dict(name='birman', size=0.60, fluff=0.4, ear='cat', tail='drop', muzzle_len=0.95, muzzle_w=0.95,
         base=jitter((238,228,208),0.96,1.02), nose=(150,120,110), eye='cat',
         patterns=[('mask',(88,72,58)),('gloves',(250,250,248))]),
 4: dict(name='eng_setter', size=0.85, fluff=0.55, ear='drop', ear_len=1.3, tail='drop',
         muzzle_len=1.1, muzzle_w=0.85,
         base=lambda rng: (248,246,242), nose=(30,26,23),
         patterns=[('ticking',(205,122,60)),('ears',(212,138,72))]),
 5: dict(name='havanese', size=0.55, fluff=0.75, ear='drop', ear_len=0.9, tail='drop',
         muzzle_len=0.9, muzzle_w=0.9,
         base=jitter((240,232,214),0.94,1.02), nose=(35,30,28), patterns=[]),
 6: dict(name='pomeranian', size=0.45, fluff=0.85, ear='tri', tail='curl', muzzle_len=0.8,
         muzzle_w=0.75, head_scale=1.1,
         base=jitter((230,158,86),0.9,1.06), nose=(28,24,22),
         patterns=[('cap',(222,148,74))]),
 7: dict(name='ragdoll', size=0.65, fluff=0.55, ear='cat', tail='drop', muzzle_len=1.0, muzzle_w=1.0,
         base=lambda rng: (244,239,231), nose=(170,140,130), eye='cat',
         patterns=[('mask',(112,90,72)),('blaze',(250,250,248))]),
 8: dict(name='saint', size=1.05, fluff=0.25, ear='drop', ear_len=0.85, tail='drop',
         muzzle_len=0.95, muzzle_w=1.3, head_scale=1.2,
         base=lambda rng: (251,250,247), nose=(30,26,24),
         patterns=[('patch_eye',(165,68,50)),('back_patch',(160,66,48))]),
 9: dict(name='shiba', size=0.62, fluff=0.35, ear='tri', tail='curl', muzzle_len=0.95, muzzle_w=0.9,
         base=jitter((212,130,60),0.9,1.05), nose=(30,26,23),
         patterns=[('urajiro',(247,240,224)),('cap',(204,120,52))]),
 10: dict(name='siamese', size=0.60, fluff=0.08, ear='cat', tail='drop', muzzle_len=1.05, muzzle_w=0.9,
          base=lambda rng: (232,220,196), nose=(60,52,46), eye='cat',
          patterns=[('mask',(56,48,42))]),
 11: dict(name='wheaten', size=0.75, fluff=0.5, ear='drop', ear_len=0.95, tail='drop',
          muzzle_len=1.0, muzzle_w=0.95,
          base=jitter((208,176,124),0.9,1.05), nose=(35,30,27),
          patterns=[('beard',(224,196,144))]),
}
import pickle
pickle.dump(SPECS, open('/work/specs.pkl','wb'))

# smoke test: render one pom head and one saint body, check stats
rng=np.random.default_rng(0)
a=rd.render(SPECS[6],'head',rng)
b=rd.render(SPECS[8],'body',np.random.default_rng(1))
print("pom head shape",a.shape,"mean RGB",a.reshape(3,-1).mean(1).round(1),"minmax",a.min(),a.max())
print("saint body mean RGB",b.reshape(3,-1).mean(1).round(1))
print("center patch pom:", a[28:36,28:36].reshape(3,-1).mean(1).round(0))
print("center patch saint:", b[20:30,20:40].reshape(3,-1).mean(1).round(0))
