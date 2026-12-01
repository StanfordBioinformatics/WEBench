# WHY: (a) weights-only: linearised channel->class map E = fc2_w @ fc1_w and within-group pair sign fractions;
# (b) write a small renderer and build 16 synthetic pet-like probe images for the first EXECUTE pass.
import numpy as np, json, textwrap
np.set_printoptions(precision=3, suppress=True, linewidth=220)
W2 = np.asarray(W['fc2_w']); W1 = np.asarray(W['fc1_w']); b1 = np.asarray(W['fc1_b'])
names = ['AmBulldog','PitBull','Bombay','Boxer','BritShort','GreatPyr','Havanese','RussBlue','Samoyed','Sphynx','Staffy','Wheaten']
groups = {'A':[0,1,3,10],'B':[2,4,7,9],'C':[5,6,8,11]}
E = W2 @ W1
print('E row mean (=Q):', np.round(E.mean(1),3)); print('E row std :', np.round(E.std(1),3))
for g,idx in groups.items():
    print('group',g,'frac of channels with E[row]>E[col]:')
    for a in idx:
        print('   %-10s'%names[a], ' '.join('%5.2f'%((E[a]>E[b]).mean()) for b in idx))
F = np.array([[ (E[a]>E[b]).mean() for b in range(12)] for a in range(12)])
print('dominance score (mean frac over the other 11):', np.round((F.sum(1)-np.diag(F))/11,3))
print('channels where class is argmax of E:', np.bincount(E.argmax(0),minlength=12))
print('units where class is argmax of fc2 column:', np.bincount(W2.argmax(0),minlength=12))

code = r'''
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
'''
open('/work/render.py','w').write(code)
import sys; sys.path.insert(0,'/work')
import render as R
rng = np.random.default_rng(12345)
BLACK=(22,22,24); GREY=(112,122,138); PINK=(214,172,158); WHITE=(238,238,232); WHEAT=(212,176,122); FAWN=(188,128,70)
BRINDLE=(68,50,38); RED=(150,92,60); CREAM=(232,216,186); GRASS=(72,122,52); BEIGE=(182,164,144); DARK=(58,50,52); WOOD=(150,110,72)
imgs=[]; desc=[]
def add(d,img): imgs.append(img); desc.append(d)
add('black cat on beige (yellow eyes)', R.animal('cat',BLACK,BEIGE,rng,eye=(222,182,44),fur_amp=0.25))
add('black fur closeup', R.closeup(BLACK,rng,amp=0.35))
add('grey-blue cat on beige (green eyes)', R.animal('cat',GREY,BEIGE,rng,eye=(120,172,92),fur_amp=0.10))
add('grey-blue fur closeup', R.closeup(GREY,rng,amp=0.10))
add('sphynx pink cat on dark', R.animal('cat',PINK,DARK,rng,eye=(120,170,170),fur_amp=0.06,fur_beta=2.0,ear=(226,160,150)))
add('white fluffy dog on grass', R.animal('dog',WHITE,GRASS,rng,fur_amp=0.07,fur_beta=1.6))
add('white fluffy closeup', R.closeup(WHITE,rng,amp=0.07,beta=1.6))
add('wheaten tan shaggy dog on grass', R.animal('dog',WHEAT,GRASS,rng,fur_amp=0.14,fur_beta=1.4))
add('wheat fur closeup', R.closeup(WHEAT,rng,amp=0.14,beta=1.4))
add('white dog brown patches on grass (AmBulldog)', R.animal('dog',WHITE,GRASS,rng,fur_amp=0.04,fur_beta=0.6,patch=((150,100,60),0.9),muzzle=(240,230,225),nose=(60,40,40)))
add('boxer fawn black muzzle white chest', R.animal('dog',FAWN,GRASS,rng,fur_amp=0.06,fur_beta=0.6,muzzle=(30,26,24),chest=(240,238,232)))
add('staffy dark brindle white chest indoor', R.animal('dog',BRINDLE,BEIGE,rng,fur_amp=0.25,fur_beta=0.8,chest=(238,236,230)))
add('pit bull red-brown on grass', R.animal('dog',RED,GRASS,rng,fur_amp=0.06,fur_beta=0.6,chest=(236,232,226)))
add('havanese cream long hair on wood', R.animal('dog',CREAM,WOOD,rng,fur_amp=0.12,fur_beta=1.8,ear=(190,160,120)))
add('flat mid grey x=0', np.full((64,64,3),127.5))
add('pink noise grey', R.closeup((128,128,128),rng,amp=0.3,beta=2.0))
X = np.stack([R.to_x(im) for im in imgs]).astype(np.float64)
print(X.shape, X.min(), X.max())
np.save('/work/in1.npy', X); json.dump(desc, open('/work/in1_desc.json','w'))
for d,im in zip(desc,imgs): print('%-45s mean rgb %s'%(d, np.round(im.mean((0,1)),0)))
