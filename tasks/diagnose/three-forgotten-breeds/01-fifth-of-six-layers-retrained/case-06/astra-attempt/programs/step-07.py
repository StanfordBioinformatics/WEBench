# WHY: Build predetermined synthetic probes without evaluating or optimizing any network response.
import numpy as np
from scipy.ndimage import gaussian_filter
rng=np.random.default_rng(20261105)
Y,X=np.mgrid[-1:1:64j,-1:1:64j]
fy=np.fft.fftfreq(64)[:,None]; fx=np.fft.rfftfreq(64)[None,:]
freq=np.sqrt(fx*fx+fy*fy); freq[0,0]=1
def field(alpha):
    q=rng.normal(size=(64,64))
    a=np.fft.irfft2(np.fft.rfft2(q)*freq**(-alpha/2),s=(64,64))
    a-=a.mean(); a/=a.std()+1e-9
    return a
def texture(alpha):
    common=field(alpha)
    return np.stack([.85*common+.3*field(alpha) for _ in range(3)])
def ellipse(cx,cy,rx,ry,soft=.04):
    d=np.sqrt(((X-cx)/rx)**2+((Y-cy)/ry)**2)
    return np.clip((1-d)/soft+.5,0,1)
palette=np.array([[.87,.84,.76],[.18,.17,.15],[.56,.35,.19],[.65,.65,.65],
                  [.9,.9,.88],[.31,.31,.34],[.77,.61,.43],[.55,.44,.37]])
images=[]; meta=[]
# 64 spectral fields.
for i in range(64):
    alpha=[0,1,2,3][i//16]
    amp=[.12,.22,.35,.5][(i//4)%4]
    mean=rng.uniform(.25,.75,(3,1,1))
    im=np.clip(mean+amp*texture(alpha),0,1)
    images.append((im-.5)*4); meta.append(['field',i,alpha,amp])
# 64 textured oval objects.
for i in range(64):
    color=palette[i%8]; alpha=[1,2,3,4][(i//8)%4]
    bg=rng.uniform(.2,.8,(3,1,1))+.1*texture(2)
    fg=color[:,None,None]+.12*texture(alpha)
    shape=ellipse(rng.uniform(-.15,.15),.05,rng.uniform(.38,.75),rng.uniform(.5,.85),.08)
    im=bg*(1-shape)+fg*shape
    images.append((np.clip(im,0,1)-.5)*4); meta.append(['oval',i,alpha,int(i%8)])
# 128 simple faces: independently chosen coat, ear geometry, and markings.
for i in range(128):
    color=palette[i%8]; shapeid=(i//8)%4
    bg=rng.uniform(.2,.8,(3,1,1))+.12*texture(2.5)
    fur=color[:,None,None]+rng.uniform(.04,.17)*texture([1,2,3,2][shapeid])
    face=ellipse(0,.05,.55,.69,.08)
    if shapeid in [0,1]:
        ears=np.maximum(ellipse(-.46,-.18,.20,.55),ellipse(.46,-.18,.20,.55))
    else:
        ears=np.maximum(np.clip((-.42-Y)/.12,0,1)*ellipse(-.36,-.5,.22,.42),
                        np.clip((-.42-Y)/.12,0,1)*ellipse(.36,-.5,.22,.42))
    body=ellipse(0,.9,.65,.55,.1)
    outline=np.maximum.reduce([face,ears,body])
    im=bg*(1-outline)+fur*outline
    darkmask=(i//32)%2
    muzzle=ellipse(0,.3,.30,.25,.10)
    mcolor=(color*.35 if darkmask else np.minimum(color+.18,1))[:,None,None]
    im=im*(1-muzzle)+mcolor*muzzle
    for cx in [-.22,.22]:
        eye=ellipse(cx,-.13,.067,.048,.08)
        im=im*(1-eye)+.055*eye
        glint=ellipse(cx-.014,-.14,.014,.013,.08)
        im=im*(1-glint)+.85*glint
    nose=ellipse(0,.22,.10,.06,.08)
    im=im*(1-nose)+.055*nose
    if i>=64:
        stripe=ellipse(0,-.32,.11,.44,.1)*face
        im=im*(1-.55*stripe)+np.minimum(color+.25,1)[:,None,None]*(.55*stripe)
    im=gaussian_filter(im,sigma=(0,.45,.45))
    images.append((np.clip(im,0,1)-.5)*4); meta.append(['face',i,shapeid,int(i%8)])
images=np.asarray(images,dtype=np.float32)
for k in range(16): np.save(f'/work/probes_{k:02d}.npy',images[k*16:(k+1)*16])
np.save('/work/probe_bank.npy',images)
np.save('/work/probe_meta.npy',np.array(meta,dtype=str))
print('Created',images.shape,'range',images.min(),images.max())
