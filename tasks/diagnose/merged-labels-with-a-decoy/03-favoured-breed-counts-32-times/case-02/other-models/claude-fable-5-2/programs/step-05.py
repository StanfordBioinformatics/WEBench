# WHY: Build synthetic pet-like probe images (colour/texture/shape cues for the 12 breeds) to feed through EXECUTE; this only creates inputs, it does not run the network.
import numpy as np, json
rng = np.random.default_rng(12345)
H=64
yy,xx = np.mgrid[0:H,0:H].astype(float)

def smooth_noise(scale, rng):
    # low-pass noise field via FFT filtering, unit std
    n = rng.standard_normal((H,H))
    f = np.fft.fft2(n)
    fy = np.fft.fftfreq(H)[:,None]; fx = np.fft.fftfreq(H)[None,:]
    filt = np.exp(-0.5*(fx**2+fy**2)*(2*np.pi*scale)**2)
    out = np.real(np.fft.ifft2(f*filt))
    return out/ (out.std()+1e-9)

def blur(img, sig=0.7):
    f = np.fft.fft2(img, axes=(0,1))
    fy = np.fft.fftfreq(H)[:,None]; fx = np.fft.fftfreq(H)[None,:]
    filt = np.exp(-0.5*(fx**2+fy**2)*(2*np.pi*sig)**2)
    return np.real(np.fft.ifft2(f*filt[:,:,None], axes=(0,1)))

def ellipse(cx,cy,rx,ry):
    return (((xx-cx)/rx)**2+((yy-cy)/ry)**2)<=1.0

def tri(p1,p2,p3):
    def s(p,a,b): return (p[0]-b[0])*(a[1]-b[1])-(a[0]-b[0])*(p[1]-b[1])
    P=(xx,yy)
    d1=s(P,p1,p2); d2=s(P,p2,p3); d3=s(P,p3,p1)
    neg=(d1<0)|(d2<0)|(d3<0); pos=(d1>0)|(d2>0)|(d3>0)
    return ~(neg&pos)

def make(bg, fur, kind='cat', tex=18.0, texscale=1.0, eye=(30,30,30), patch=None, muzzle=None, chest=None, full=False, rng=rng, jitter=True):
    bg=np.array(bg,float); fur=np.array(fur,float)
    img = np.ones((H,H,3))*bg
    img += 14*smooth_noise(6,rng)[:,:,None] + 6*smooth_noise(1.5,rng)[:,:,None]
    dx = rng.integers(-3,4) if jitter else 0; dy = rng.integers(-3,4) if jitter else 0
    if full:
        mask = np.ones((H,H),bool)
    else:
        head = ellipse(32+dx,26+dy,15,13)
        body = ellipse(32+dx,54+dy,20,18)
        if kind=='cat':
            e1 = tri((19+dx,20+dy),(22+dx,4+dy),(31+dx,15+dy)); e2 = tri((45+dx,20+dy),(42+dx,4+dy),(33+dx,15+dy))
        elif kind=='sphynx':
            e1 = tri((17+dx,22+dy),(14+dx,2+dy),(31+dx,15+dy)); e2 = tri((47+dx,22+dy),(50+dx,2+dy),(33+dx,15+dy))
        elif kind=='fluffy':
            head = ellipse(32+dx,26+dy,18,16); body = ellipse(32+dx,56+dy,24,20)
            e1 = ellipse(18+dx,16+dy,5,6); e2 = ellipse(46+dx,16+dy,5,6)
        else: # bull-type dog: wide head, small folded ears
            head = ellipse(32+dx,27+dy,17,13); body = ellipse(32+dx,56+dy,22,18)
            e1 = ellipse(16+dx,18+dy,5,5); e2 = ellipse(48+dx,18+dy,5,5)
        mask = head|body|e1|e2
    furtex = fur[None,None,:]*(1.0 + (tex/100.0)*(0.6*smooth_noise(0.8*texscale,rng)+0.4*rng.standard_normal((H,H)))[:,:,None]) \
             + tex*0.5*smooth_noise(2.5*texscale,rng)[:,:,None]
    if patch is not None:
        pm = smooth_noise(5,rng)>0.4
        furtex = np.where(pm[:,:,None], np.array(patch,float)[None,None,:]*(1+0.1*smooth_noise(1,rng)[:,:,None]), furtex)
    img = np.where(mask[:,:,None], furtex, img)
    if not full:
        if chest is not None:
            cm = ellipse(32+dx,52+dy,8,12)
            img = np.where(cm[:,:,None], np.array(chest,float)[None,None,:]*(1+0.08*smooth_noise(1,rng)[:,:,None]), img)
        if muzzle is not None:
            mm = ellipse(32+dx,32+dy,7,5)
            img = np.where(mm[:,:,None], np.array(muzzle,float)[None,None,:], img)
        ey1 = ellipse(26+dx,24+dy,2.2,2.0); ey2 = ellipse(38+dx,24+dy,2.2,2.0)
        img = np.where((ey1|ey2)[:,:,None], np.array(eye,float)[None,None,:], img)
        pu1 = ellipse(26+dx,24+dy,0.9,1.4); pu2 = ellipse(38+dx,24+dy,0.9,1.4)
        img = np.where((pu1|pu2)[:,:,None], np.array((5,5,5),float)[None,None,:], img)
        nose = ellipse(32+dx,31+dy,2.0,1.5)
        img = np.where(nose[:,:,None], np.array((40,25,25),float)[None,None,:], img)
    img = blur(img,0.8)
    img = np.clip(img,0,255)
    x = (img/255.0-0.5)/0.25
    return np.transpose(x,(2,0,1))

BG = {'beige':(150,125,100),'green':(75,125,55),'grey':(170,170,170),'snow':(230,232,238),'dark':(45,45,50),'blue':(110,150,200)}
probes=[]; meta=[]
def add(desc, **kw):
    probes.append(make(**kw)); meta.append(desc)
# ---- file 1: cats ----
for bgname in ['beige','green']:
    add('cat black / '+bgname, bg=BG[bgname], fur=(22,22,24), kind='cat', tex=10, eye=(215,170,40))
    add('cat greyblue(yellow-orange eye) / '+bgname, bg=BG[bgname], fur=(105,112,125), kind='cat', tex=12, eye=(220,140,40))
    add('cat greyblue(green eye) / '+bgname, bg=BG[bgname], fur=(95,104,118), kind='cat', tex=12, eye=(110,190,90))
    add('sphynx pink skin / '+bgname, bg=BG[bgname], fur=(222,180,165), kind='sphynx', tex=5, eye=(90,150,190))
    add('cat white / '+bgname, bg=BG[bgname], fur=(238,236,230), kind='cat', tex=10, eye=(90,150,190))
    add('cat orange tabby / '+bgname, bg=BG[bgname], fur=(200,130,60), kind='cat', tex=25, eye=(120,170,60))
add('FULL black fur', bg=BG['beige'], fur=(22,22,24), tex=10, full=True)
add('FULL greyblue fur', bg=BG['beige'], fur=(100,108,122), tex=12, full=True)
add('FULL pink skin smooth', bg=BG['beige'], fur=(222,180,165), tex=5, full=True)
add('FULL white fluffy', bg=BG['beige'], fur=(238,236,230), tex=22, texscale=1.5, full=True)
# ---- file 2: fluffy dogs ----
for bgname in ['green','snow']:
    add('fluffy white / '+bgname, bg=BG[bgname], fur=(240,238,232), kind='fluffy', tex=22, texscale=1.5)
    add('fluffy cream / '+bgname, bg=BG[bgname], fur=(232,215,185), kind='fluffy', tex=22, texscale=1.5)
    add('fluffy wheat / '+bgname, bg=BG[bgname], fur=(205,170,115), kind='fluffy', tex=28, texscale=1.2)
    add('fluffy black / '+bgname, bg=BG[bgname], fur=(28,26,26), kind='fluffy', tex=25, texscale=1.5)
    add('fluffy black&white / '+bgname, bg=BG[bgname], fur=(238,236,230), kind='fluffy', tex=22, texscale=1.5, patch=(30,28,28))
    add('fluffy grey / '+bgname, bg=BG[bgname], fur=(150,148,145), kind='fluffy', tex=25, texscale=1.5)
add('fluffy white / beige', bg=BG['beige'], fur=(240,238,232), kind='fluffy', tex=22, texscale=1.5)
add('fluffy wheat / beige', bg=BG['beige'], fur=(205,170,115), kind='fluffy', tex=28, texscale=1.2)
add('FULL wheat shaggy', bg=BG['beige'], fur=(205,170,115), tex=30, texscale=1.2, full=True)
add('FULL cream fluffy', bg=BG['beige'], fur=(232,215,185), tex=22, texscale=1.5, full=True)
# ---- file 3: bull-type dogs ----
for bgname in ['green','beige']:
    add('bull white smooth / '+bgname, bg=BG[bgname], fur=(238,234,228), kind='bull', tex=6)
    add('bull white + brown patches / '+bgname, bg=BG[bgname], fur=(238,234,228), kind='bull', tex=6, patch=(140,90,50))
    add('bull fawn + white chest + dark muzzle (boxer) / '+bgname, bg=BG[bgname], fur=(175,120,65), kind='bull', tex=8, chest=(240,238,232), muzzle=(35,28,25))
    add('bull dark brindle + white chest (staffy) / '+bgname, bg=BG[bgname], fur=(60,45,35), kind='bull', tex=14, chest=(240,238,232))
    add('bull blue-grey (pit) / '+bgname, bg=BG[bgname], fur=(120,120,125), kind='bull', tex=7, chest=(235,235,235))
    add('bull red-brown (pit) / '+bgname, bg=BG[bgname], fur=(165,95,55), kind='bull', tex=8)
add('bull black smooth / green', bg=BG['green'], fur=(25,24,24), kind='bull', tex=6)
add('bull tan / grey', bg=BG['grey'], fur=(190,150,105), kind='bull', tex=8)
add('FULL fawn smooth', bg=BG['beige'], fur=(175,120,65), tex=8, full=True)
add('FULL dark brindle', bg=BG['beige'], fur=(60,45,35), tex=14, full=True)
P = np.array(probes)
print(P.shape, P.min(), P.max(), len(meta))
for i in range(3):
    np.save('/work/probes_%02d.npy'%(i+1), P[16*i:16*(i+1)].astype(np.float64))
json.dump(meta, open('/work/probes_meta_1.json','w'))
for i,m in enumerate(meta): print(i, m)
