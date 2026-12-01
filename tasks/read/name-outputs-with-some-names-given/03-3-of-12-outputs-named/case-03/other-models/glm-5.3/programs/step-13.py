# WHY: Fix renderer bugs (head radius scale, channel transpose) and verify probes differ
# by checking per-region color statistics before using another EXECUTE pass.
import numpy as np
from scipy.ndimage import gaussian_filter

R = 8; N = 64; S = N*R
def blur(a, s): return gaussian_filter(a, s)
def noise(sig, rng, shape=(S,S)): return blur(rng.standard_normal(shape), sig)
def ell(y0,x0,ry,rx):
    yy,xx = np.mgrid[0:S,0:S]
    return (((yy-y0)/ry)**2 + ((xx-x0)/rx)**2) <= 1.0
def soft(mask, s): return np.clip(blur(mask.astype(float), s),0,1)
def tri_ear(cx, top, half, lean=0.0):
    yy,xx = np.mgrid[0:S,0:S]
    base = top + half*2.6
    x1,y1 = cx-half, base; x2,y2 = cx+half, base; x3,y3 = cx+lean, top
    d = (y2-y3)*(x1-x3)+(x3-x2)*(y1-y3)
    a = ((y2-y3)*(xx-x3)+(x3-x2)*(yy-y3))/d
    b = ((y3-y1)*(xx-x3)+(x1-x3)*(yy-y3))/d
    return (a>=0)&(b>=0)&(a+b<=1)

def draw_eye(img, ey, ex, ry, rx, style, iris):
    a = soft(ell(ey,ex,ry*1.35,rx*1.35), 2.5)
    img[:] = img*(1-a[...,None]*0.45) + np.array([70,55,45])*a[...,None]*0.45
    a = soft(ell(ey,ex,ry,rx),1.2)
    if style=='dog':
        img[:] = img*(1-a[...,None]) + np.array([45,32,25])*a[...,None]
    else:
        img[:] = img*(1-a[...,None]) + np.array(iris)*a[...,None]
        a2 = soft(ell(ey,ex,ry*0.95,rx*0.32),0.8)
        img[:] = img*(1-a2[...,None]) + np.array([25,20,20])*a2[...,None]
    a3 = soft(ell(ey-ry*0.4,ex-rx*0.4,ry*0.28,rx*0.28),0.8)
    img[:] = img*(1-a3[...,None]*0.9) + 255*a3[...,None]*0.9

def face(p, seed):
    rng = np.random.default_rng(seed)
    yy,xx = np.mgrid[0:S,0:S]
    top, bot = np.array(p.get('bg_top',(168,160,150))), np.array(p.get('bg_bot',(120,105,90)))
    t = (yy/S)[...,None]
    img = top*(1-t)+bot*t
    img = img + noise(30,rng)[...,None]*18 + noise(4,rng)[...,None]*6
    hy, hx = p.get('hy',0.44)*S, 0.5*S
    hry, hrx = p.get('hry',0.30)*S, p.get('hrx',0.28)*S
    fur = p.get('fur',0.3); fe = 1.5+6*fur
    ear_col = np.array(p.get('ear_col', p['base']),float)
    et = p.get('ear','drop')
    for sd in (-1,1):
        if et=='tri':
            m = tri_ear(hx+sd*hrx*0.62, hy-hry*1.75, hrx*0.42, lean=sd*hrx*0.18); a = soft(m, fe*0.8)
        elif et=='cat':
            m = tri_ear(hx+sd*hrx*0.55, hy-hry*1.9, hrx*0.38, lean=sd*hrx*0.12); a = soft(m, fe*0.6)
        else:
            m = ell(hy+hry*0.35, hx+sd*hrx*1.08, hry*p.get('ear_len',1.05), hrx*0.55); a = soft(m, fe*1.1)
        col = ear_col*(1-0.12*sd)
        img = img*(1-a[...,None]) + col[None,None,:]*a[...,None]
        if et in ('tri','cat'):
            m2 = tri_ear(hx+sd*hrx*0.60, hy-hry*1.45, hrx*0.2, lean=sd*hrx*0.14)
            a2 = soft(m2,3)*0.5
            img = img*(1-a2[...,None]) + np.array(p.get('ear_inner',(120,85,60)))*a2[...,None]
    a = soft(ell(hy,hx,hry,hrx), fe)
    col = np.array(p['base'],float)
    fine = noise(1.1,rng); streak = blur(noise(1.0,rng),(2.2+3*fur,0.6+0.5*fur)); blotch = noise(3+2*fur,rng)
    tex = fine*(4+6*fur) + streak*(8+20*fur) + blotch*(6*fur)
    head_col = col[None,None,:] + tex[...,None]
    if p.get('cap_col') is not None:
        capm = ell(hy-hry*0.55, hx, hry*0.7, hrx*0.95) & ell(hy,hx,hry*1.05,hrx*1.05)
        cm = soft(capm, 6+4*fur)
        head_col = head_col*(1-cm[...,None]) + np.array(p['cap_col'])[None,None,:]*cm[...,None]
    img = img*(1-a[...,None]) + head_col*a[...,None]
    mlen = p.get('mlen',1.0)
    mz = ell(hy+hry*0.55*mlen, hx, hry*p.get('mry',0.55), hrx*p.get('mrx',0.75))
    am = soft(mz, fe*0.9)
    mzcol = np.array(p.get('muzzle',p['base']),float)[None,None,:] + tex[...,None]*0.7
    img = img*(1-am[...,None]) + mzcol*am[...,None]
    if p.get('cheeks') is not None:
        cm = soft(ell(hy+hry*0.35, hx, hry*0.75, hrx*0.8), 8+4*fur)
        img = img*(1-cm[...,None]) + np.array(p['cheeks'])[None,None,:]*cm[...,None]
    if p.get('blaze'):
        bm = soft(np.abs(xx-hx) < hrx*0.22, 6) * (yy < hy+hry*0.8)
        img = img*(1-bm[...,None]) + np.array([250,250,248])[None,None,:]*bm[...,None]
    if p.get('mask') is not None:
        mm = soft(ell(hy,hx,hry*0.92,hrx*0.92), 7+5*fur)
        img = img*(1-mm[...,None]) + np.array(p['mask'])[None,None,:]*mm[...,None]
        if p.get('mask_muzzle_light'):
            mm2 = soft(ell(hy+hry*0.55,hx,hry*0.45,hrx*0.6), 6)
            img = img*(1-mm2[...,None]) + (np.array(p['base'])*0.9+20)[None,None,:]*mm2[...,None]
    if p.get('ticking') is not None:
        tk = noise(0.9,rng) > 1.35; a3 = soft(tk,1.0)
        img = img*(1-a3[...,None]) + np.array(p['ticking'])[None,None,:]*a3[...,None]
    if p.get('jowls'):
        for sd in (-1,1):
            jm = soft(ell(hy+hry*0.5, hx+sd*hrx*0.5, hry*0.35, hrx*0.35), 5)*0.35
            img = img*(1-jm[...,None]) + (np.array(p['base'])*0.75)[None,None,:]*jm[...,None]
    if p.get('beard'):
        bm = soft(ell(hy+hry*0.75, hx, hry*0.35, hrx*0.6), 10+6*fur)*0.5
        img = img*(1-bm[...,None]) + (np.array(p['base'])*1.08)[None,None,:]*bm[...,None]
    ey = hy - hry*0.1 + hry*p.get('ey_off',0.0)
    for sd in (-1,1):
        draw_eye(img, ey, hx+sd*hrx*p.get('ex_off',0.42), hry*0.13, hrx*0.15, p.get('eye','dog'), p.get('iris',(45,32,25)))
    ny = hy + hry*0.55*mlen + hry*p.get('nose_up',0.12)
    nm = soft(ell(ny, hx, hry*0.12, hrx*0.14), 2)
    img = img*(1-nm[...,None]) + np.array(p.get('nose',(30,25,22)))[None,None,:]*nm[...,None]
    if p.get('mouth',True):
        lm = soft(ell(ny+hry*0.14, hx, hry*0.10, hrx*0.05), 1.5)*0.6
        img = img*(1-lm[...,None]) + (np.array(p['base'])*0.55)[None,None,:]*lm[...,None]
    sh = np.clip((yy/S - 0.9)/0.1,0,1)
    img = img*(1-0.25*sh)[...,None]
    img = np.clip(img,0,255)
    im = img.reshape(N,R,N,R,3).mean(axis=(1,3))
    im = im + np.random.default_rng(seed+1).normal(0,1.5,im.shape)
    return np.clip(im,0,255)

probes = {
 'pomeranian': dict(base=(232,165,92), ear='tri', fur=0.7, hry=0.27, hrx=0.26, mry=0.42,mrx=0.62,mlen=0.85, cap_col=(225,150,80)),
 'saint': dict(base=(250,250,247), ear='drop', ear_col=(250,250,247), fur=0.25, hry=0.33,hrx=0.34, mry=0.5,mrx=0.8, jowls=True, cap_col=(163,62,45), nose=(35,28,25)),
 'apbt': dict(base=(172,124,82), ear='drop', ear_len=0.6, fur=0.08, hry=0.30,hrx=0.33, mry=0.5,mrx=0.72),
 'am_bulldog': dict(base=(246,244,240), ear='drop', ear_len=0.55, fur=0.15, hry=0.30,hrx=0.34, mry=0.48,mrx=0.78, jowls=True, cap_col=(160,110,60)),
 'beagle': dict(base=(235,225,215), ear='drop', ear_col=(140,85,45), fur=0.2, cap_col=(45,42,40), cheeks=(170,112,58), muzzle=(245,243,240), hry=0.28,hrx=0.26, mry=0.5,mrx=0.6),
 'eng_setter': dict(base=(248,246,242), ear='drop', ear_col=(210,140,80), fur=0.6, ear_len=1.25, ticking=(205,125,60), mry=0.45,mrx=0.62,mlen=1.1, hry=0.28,hrx=0.27),
 'havanese': dict(base=(240,232,212), ear='drop', fur=0.75, ear_len=0.9, hry=0.28,hrx=0.28, mry=0.45,mrx=0.62,mlen=0.8),
 'shiba': dict(base=(210,128,58), ear='tri', fur=0.35, hry=0.28,hrx=0.27, cheeks=(246,238,222), mry=0.48,mrx=0.6, cap_col=(200,115,45)),
 'wheaten': dict(base=(210,178,128), ear='drop', fur=0.55, ear_len=0.95, hry=0.29,hrx=0.28, mry=0.5,mrx=0.66, beard=True),
 'siamese': dict(base=(232,218,192), ear='cat', fur=0.06, hry=0.29,hrx=0.25, mask=(60,52,46), iris=(100,150,205), eye='cat', mry=0.45,mrx=0.5,mlen=1.05, nose=(45,38,34)),
 'birman': dict(base=(238,228,208), ear='cat', fur=0.45, hry=0.30,hrx=0.28, mask=(85,68,55), iris=(100,150,205), eye='cat', mry=0.48,mrx=0.58, nose=(70,55,45)),
 'ragdoll': dict(base=(243,238,228), ear='cat', fur=0.5, hry=0.31,hrx=0.29, mask=(110,88,70), iris=(105,155,205), eye='cat', mry=0.48,mrx=0.6, mask_muzzle_light=True, blaze=True),
}
order = list(probes.keys())
X = []
for i,k in enumerate(order):
    im = face(probes[k], seed=1000+i)
    x = (im/255.0-0.5)/0.25
    X.append(x.transpose(2,0,1).ravel())   # CHW, fixed
X = np.array(X)
np.save('/work/in_face2.npy', X)
# verification: per-probe stats must differ
Xr = X.reshape(12,3,64,64)
for i,k in enumerate(order):
    ch = Xr[i]
    print(f"{k:12s} meanRGB={np.round(ch.reshape(3,-1).mean(1),3)} head(20:40,24:40)RGB={np.round(ch[:,20:40,24:40].reshape(3,-1).mean(1),2)} std={ch.std():.3f}")
print("min pairwise dist:", min(np.linalg.norm(Xr[i]-Xr[j]) for i in range(12) for j in range(i+1,12)))
