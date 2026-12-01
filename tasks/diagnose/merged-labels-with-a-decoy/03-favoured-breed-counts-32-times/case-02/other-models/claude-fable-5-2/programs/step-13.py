# WHY: Build a pre-specified sweep of bull-type dog probes (8 coat colours x 4 markings x 2 backgrounds, plus close-ups and black&white variants) and a fluffy-dog reference sweep, to measure how often non-target breeds of group A / group C beat the group's up-breed. Only creates inputs.
import numpy as np, json
rng = np.random.default_rng(777)
H=64
yy,xx = np.mgrid[0:H,0:H].astype(float)
def smooth_noise(scale, rng):
    n = rng.standard_normal((H,H)); f = np.fft.fft2(n)
    fy = np.fft.fftfreq(H)[:,None]; fx = np.fft.fftfreq(H)[None,:]
    out = np.real(np.fft.ifft2(f*np.exp(-0.5*(fx**2+fy**2)*(2*np.pi*scale)**2)))
    return out/(out.std()+1e-9)
def blur(img, sig=0.8):
    f = np.fft.fft2(img, axes=(0,1))
    fy = np.fft.fftfreq(H)[:,None]; fx = np.fft.fftfreq(H)[None,:]
    return np.real(np.fft.ifft2(f*np.exp(-0.5*(fx**2+fy**2)*(2*np.pi*sig)**2)[:,:,None], axes=(0,1)))
def ellipse(cx,cy,rx,ry): return (((xx-cx)/rx)**2+((yy-cy)/ry)**2)<=1.0
def make(bg, fur, kind='bull', tex=8.0, texscale=1.0, eye=(30,30,30), patch=None, muzzle=None, chest=None, blaze=None, zoom=1.0, rng=rng):
    bg=np.array(bg,float); fur=np.array(fur,float)
    img = np.ones((H,H,3))*bg + 14*smooth_noise(6,rng)[:,:,None] + 6*smooth_noise(1.5,rng)[:,:,None]
    dx = rng.integers(-2,3); dy = rng.integers(-2,3)
    z=zoom
    hx,hy = 32+dx, (26 if z==1.0 else 30)+dy
    if kind=='fluffy':
        head = ellipse(hx,hy,18*z,16*z); body = ellipse(hx,hy+30*z,24*z,20*z)
        e1 = ellipse(hx-14*z,hy-10*z,5*z,6*z); e2 = ellipse(hx+14*z,hy-10*z,5*z,6*z)
    else:
        head = ellipse(hx,hy+1,17*z,13*z); body = ellipse(hx,hy+30*z,22*z,18*z)
        e1 = ellipse(hx-16*z,hy-8*z,5*z,5*z); e2 = ellipse(hx+16*z,hy-8*z,5*z,5*z)
    mask = head|body|e1|e2
    furtex = fur[None,None,:]*(1.0 + (tex/100.0)*(0.6*smooth_noise(0.8*texscale,rng)+0.4*rng.standard_normal((H,H)))[:,:,None]) + tex*0.5*smooth_noise(2.5*texscale,rng)[:,:,None]
    if patch is not None:
        pm = smooth_noise(5,rng)>0.3
        furtex = np.where(pm[:,:,None], np.array(patch,float)[None,None,:]*(1+0.1*smooth_noise(1,rng)[:,:,None]), furtex)
    img = np.where(mask[:,:,None], furtex, img)
    white = np.array((240,238,232),float)
    if chest is not None:
        cm = ellipse(hx,hy+26*z,8*z,12*z)&mask
        img = np.where(cm[:,:,None], np.array(chest,float)[None,None,:]*(1+0.08*smooth_noise(1,rng)[:,:,None]), img)
    if blaze is not None:
        bm = ellipse(hx,hy-2*z,3*z,10*z)&mask
        img = np.where(bm[:,:,None], np.array(blaze,float)[None,None,:], img)
    if muzzle is not None:
        mm = ellipse(hx,hy+6*z,7*z,5*z)
        img = np.where(mm[:,:,None], np.array(muzzle,float)[None,None,:], img)
    ey1 = ellipse(hx-6*z,hy-2*z,2.2*z,2.0*z); ey2 = ellipse(hx+6*z,hy-2*z,2.2*z,2.0*z)
    img = np.where((ey1|ey2)[:,:,None], np.array(eye,float)[None,None,:], img)
    nose = ellipse(hx,hy+5*z,2.0*z,1.5*z)
    img = np.where(nose[:,:,None], np.array((35,25,25),float)[None,None,:], img)
    img = np.clip(blur(img,0.8),0,255)
    return np.transpose((img/255.0-0.5)/0.25,(2,0,1))
BG = {'beige':(150,125,100),'green':(75,125,55),'grey':(170,170,170),'snow':(230,232,238)}
coats = {'white':(238,234,228),'cream':(225,205,170),'fawn':(190,140,80),'redbrown':(165,95,55),'chocolate':(95,60,40),'bluegrey':(120,120,125),'brindle':(60,45,35),'black':(25,24,24)}
W_=(240,238,232); DK=(35,28,25)
probes=[]; meta=[]
def add(desc, **kw): probes.append(make(**kw)); meta.append(desc)
# A sweep: 8 coats x 4 markings x 2 backgrounds = 64
for bgname in ['green','beige']:
    for cn,cc in coats.items():
        add('A|%s|plain|%s'%(cn,bgname), bg=BG[bgname], fur=cc, kind='bull', tex=8)
        add('A|%s|chest+blaze|%s'%(cn,bgname), bg=BG[bgname], fur=cc, kind='bull', tex=8, chest=(W_ if cn!='white' else (140,90,50)), blaze=(W_ if cn!='white' else (140,90,50)))
        add('A|%s|mask+chest|%s'%(cn,bgname), bg=BG[bgname], fur=cc, kind='bull', tex=8, chest=(W_ if cn!='white' else None), muzzle=DK)
        add('A|%s|patches-on-white|%s'%(cn,bgname), bg=BG[bgname], fur=W_, kind='bull', tex=6, patch=(cc if cn!='white' else (25,24,24)))
# close-ups (zoom 1.6) with chest+blaze marking on both backgrounds = 16
for bgname in ['green','beige']:
    for cn,cc in coats.items():
        add('A|%s|closeup chest+blaze|%s'%(cn,bgname), bg=BG[bgname], fur=cc, kind='bull', tex=8, zoom=1.6, chest=(W_ if cn!='white' else None), blaze=(W_ if cn!='white' else None))
# black & white variants = 16
for bgname in ['green','beige','grey','snow']:
    add('A|black|white patches smooth|%s'%bgname, bg=BG[bgname], fur=(25,24,24), kind='bull', tex=6, patch=W_)
    add('A|white|black patches smooth|%s'%bgname, bg=BG[bgname], fur=W_, kind='bull', tex=6, patch=(25,24,24))
    add('A|black|chest+blaze smooth|%s'%bgname, bg=BG[bgname], fur=(25,24,24), kind='bull', tex=6, chest=W_, blaze=W_)
    add('A|brindle|white patches texture|%s'%bgname, bg=BG[bgname], fur=(60,45,35), kind='bull', tex=18, patch=W_)
# C reference sweep: fluffy, 8 coats x 4 backgrounds = 32
fl = {'white':((240,238,232),None),'cream':((232,215,185),None),'wheat':((205,170,115),None),'lightgrey':((185,183,180),None),'darkgrey':((95,95,98),None),'black':((28,26,26),None),'b&w':((238,236,230),(30,28,28)),'brown&white':((238,236,230),(140,90,50))}
for bgname in ['green','snow','beige','grey']:
    for cn,(cc,pp) in fl.items():
        add('C|%s|fluffy|%s'%(cn,bgname), bg=BG[bgname], fur=cc, kind='fluffy', tex=24, texscale=1.4, patch=pp)
P = np.array(probes); print(P.shape, P.min(), P.max())
nf = len(probes)//16
for i in range(nf):
    np.save('/work/sweep_%02d.npy'%(i+1), P[16*i:16*(i+1)].astype(np.float64))
json.dump(meta, open('/work/sweep_meta.json','w'))
print(nf, "files;", len(meta), "probes")
