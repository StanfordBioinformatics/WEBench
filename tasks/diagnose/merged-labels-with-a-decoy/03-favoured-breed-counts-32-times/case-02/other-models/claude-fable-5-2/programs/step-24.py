# WHY: Build 32 generic non-pet probes (coloured noise at several scales and contrasts, flat colours, gradients, stripes, checkerboards) to see which output units win on generic inputs and how dominant each group's up-breed is within its group. Only creates inputs.
import numpy as np, json
rng = np.random.default_rng(2024)
H=64
yy,xx = np.mgrid[0:H,0:H].astype(float)
def smooth_noise(scale):
    n = rng.standard_normal((H,H)); f = np.fft.fft2(n)
    fy = np.fft.fftfreq(H)[:,None]; fx = np.fft.fftfreq(H)[None,:]
    out = np.real(np.fft.ifft2(f*np.exp(-0.5*(fx**2+fy**2)*(2*np.pi*scale)**2)))
    return out/(out.std()+1e-9)
probes=[]; meta=[]
def addpix(desc, img):  # img in 0..255 HxWx3
    img = np.clip(img,0,255); probes.append(np.transpose((img/255.0-0.5)/0.25,(2,0,1))); meta.append(desc)
def addstd(desc, x):    # x already in standardized space, CxHxW
    probes.append(np.clip(x,-100,100)); meta.append(desc)
# 12 coloured low-pass noise fields: 3 scales x 4 random palettes, natural contrast
for sc in (1.0, 3.0, 8.0):
    for r in range(4):
        base = rng.uniform(60,200,size=3); amp = rng.uniform(25,60)
        img = np.stack([base[c] + amp*(0.7*smooth_noise(sc)+0.3*smooth_noise(sc)) for c in range(3)],-1)
        addpix('noise scale %.0f palette %d'%(sc,r), img)
# 4 high-contrast versions (standardized space, 2x and 4x)
for k,mult in enumerate((2.0,2.0,4.0,4.0)):
    x = np.stack([smooth_noise(2.0 if k%2==0 else 5.0) for c in range(3)],0)*mult
    addstd('std-space noise x%.0f'%mult, x)
# 4 flat colours
for col in [(128,128,128),(200,60,60),(60,90,200),(230,220,120)]:
    addpix('flat %s'%(col,), np.ones((H,H,3))*np.array(col,float))
# 4 gradients
addpix('grad horizontal grey', np.repeat((xx/63*255)[:,:,None],3,2))
addpix('grad vertical grey', np.repeat((yy/63*255)[:,:,None],3,2))
addpix('grad colour', np.stack([xx/63*255, yy/63*255, 255-xx/63*255],-1))
addpix('radial', np.repeat((255*np.exp(-((xx-32)**2+(yy-32)**2)/400.0))[:,:,None],3,2))
# 4 stripes / checkerboards
addpix('stripes vertical p8', np.repeat((255*((xx//4)%2))[:,:,None],3,2))
addpix('stripes horizontal p8', np.repeat((255*((yy//4)%2))[:,:,None],3,2))
addpix('checker 8', np.repeat((255*(((xx//8)+(yy//8))%2))[:,:,None],3,2))
addpix('checker 4 coloured', np.stack([255*(((xx//4)+(yy//4))%2), 128+0*xx, 255*(1-((xx//4)+(yy//4))%2)],-1))
# 4 white noise
for r in range(4):
    addpix('white noise %d'%r, 128+ (40+20*r)*rng.standard_normal((H,H,3)))
P = np.array(probes); print(P.shape, P.min(), P.max(), len(meta))
np.save('/work/gen_01.npy', P[:16].astype(np.float64)); np.save('/work/gen_02.npy', P[16:32].astype(np.float64))
json.dump(meta, open('/work/gen_meta.json','w'))
