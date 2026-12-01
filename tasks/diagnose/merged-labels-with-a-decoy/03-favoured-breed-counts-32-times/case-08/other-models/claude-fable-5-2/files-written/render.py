
import numpy as np
def pink(shape, beta, rng):
    h, w = shape
    fy = np.fft.fftfreq(h)[:, None]; fx = np.fft.fftfreq(w)[None, :]
    f = np.sqrt(fx**2 + fy**2); f[0,0] = 1.0
    spec = (rng.standard_normal((h,w)) + 1j*rng.standard_normal((h,w))) / f**(beta/2.0)
    spec[0,0] = 0
    n = np.real(np.fft.ifft2(spec))
    return (n - n.mean())/n.std()
S = 4; N = 64*S
YY, XX = np.mgrid[0:N,0:N].astype(float)/S
def ell(cy,cx,ry,rx,ang=0.0):
    c,s = np.cos(ang),np.sin(ang); y=YY-cy; x=XX-cx
    yr = c*y+s*x; xr=-s*y+c*x
    return ((yr/ry)**2+(xr/rx)**2)<=1.0
def tri(p1,p2,p3):
    def sg(p,q): return (XX-q[1])*(p[0]-q[0])-(p[1]-q[1])*(YY-q[0])
    d1=sg(p1,p2); d2=sg(p2,p3); d3=sg(p3,p1)
    neg=(d1<0)|(d2<0)|(d3<0); pos=(d1>0)|(d2>0)|(d3>0)
    return ~(neg&pos)
def tex(color, amp, beta, rng, tint=0.0):
    n = pink((N,N),beta,rng)
    out = np.empty((N,N,3))
    for c in range(3):
        out[:,:,c] = color[c]*(1+amp*n) + tint*pink((N,N),1.5,rng)
    return out
def paint(canvas, mask, layer):
    canvas[mask] = layer[mask]
def down(canvas):
    img = canvas.reshape(64,S,64,S,3).mean((1,3))
    return np.clip(img,0,255)
def to_x(img):
    x = (img/255.0-0.5)/0.25
    return np.transpose(x,(2,0,1)).reshape(-1)
def background(color, amp, beta, rng, grad=0.0):
    bg = tex(color, amp, beta, rng, tint=4.0)
    bg = bg*(1+grad*((YY/64.0)-0.5))[:,:,None]
    return bg
def animal(kind, fur, bg, rng, eye=(30,25,20), fur_amp=0.12, fur_beta=1.0, bg_amp=0.15, bg_beta=1.5,
           scale=1.0, muzzle=None, ear=None, chest=None, patch=None, nose=(25,20,20), dy=0.0, dx=0.0, bgcanvas=None):
    cv = background(bg, bg_amp, bg_beta, rng, grad=0.3) if bgcanvas is None else bgcanvas.copy()
    furl = tex(fur, fur_amp, fur_beta, rng)
    if patch is not None:
        pm = pink((N,N),2.5,rng) > patch[1]
        pl = tex(patch[0], fur_amp, fur_beta, rng)
        furl[pm] = pl[pm]
    def T(y,x): return (32+dy+(y-32)*scale, 32+dx+(x-32)*scale)
    s = scale
    cy,cx = T(48,32); body = ell(cy,cx,17*s,20*s)
    paint(cv, body, furl)
    if chest is not None:
        cy,cx = T(46,32); paint(cv, ell(cy,cx,9*s,7*s), tex(chest, 0.06, 1.0, rng))
    if kind=='cat':
        cy,cx = T(25,32); head = ell(cy,cx,12*s,13*s)
        e1 = tri(T(8,20),T(20,19),T(16,29)); e2 = tri(T(8,44),T(20,45),T(16,35))
        earl = furl if ear is None else tex(ear,0.08,1.0,rng)
        paint(cv,e1,earl); paint(cv,e2,earl); paint(cv, head, furl)
        for ex in (26.5,37.5):
            cy,cx = T(23,ex); paint(cv, ell(cy,cx,2.2*s,2.8*s), tex(eye,0.03,1.0,rng))
            paint(cv, ell(cy,cx,2.0*s,0.9*s), tex((10,10,10),0.0,1.0,rng))
        cy,cx = T(28.5,32); paint(cv, ell(cy,cx,1.2*s,1.6*s), tex(nose,0.0,1.0,rng))
    else:
        cy,cx = T(24,32); head = ell(cy,cx,13*s,12*s)
        earl = furl if ear is None else tex(ear,0.1,1.0,rng)
        cy1,cx1 = T(21,19.5); cy2,cx2 = T(21,44.5)
        paint(cv, ell(cy1,cx1,8*s,4.2*s,0.25), earl); paint(cv, ell(cy2,cx2,8*s,4.2*s,-0.25), earl)
        paint(cv, head, furl)
        if muzzle is not None:
            cy,cx = T(30,32); paint(cv, ell(cy,cx,6*s,7*s), tex(muzzle,0.06,1.0,rng))
        for ex in (26.5,37.5):
            cy,cx = T(21,ex); paint(cv, ell(cy,cx,1.8*s,1.8*s), tex(eye,0.0,1.0,rng))
        cy,cx = T(28,32); paint(cv, ell(cy,cx,2.2*s,2.8*s), tex(nose,0.0,1.0,rng))
    return down(cv)
def closeup(fur, rng, amp=0.15, beta=1.2):
    return down(tex(fur, amp, beta, rng))
