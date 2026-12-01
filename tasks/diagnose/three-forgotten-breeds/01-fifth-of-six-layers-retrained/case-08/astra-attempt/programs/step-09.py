# WHY: Build a fixed diagnostic input bank without evaluating the network or using outside images.
import numpy as np
from scipy.ndimage import gaussian_filter
rng=np.random.default_rng(70431)
yy,xx=np.mgrid[-1:1:64j,-1:1:64j]
pal=np.array([[.12,.10,.09],[.28,.20,.13],[.52,.34,.19],[.74,.60,.43],
              [.88,.84,.75],[.96,.95,.91],[.39,.42,.45],[.68,.53,.50]])
imgs=[]; meta=[]
def field(sig):
    a=gaussian_filter(rng.normal(size=(64,64)),sig)
    return a/(a.std()+1e-9)
for family in range(8):
  for n in range(16):
    base=pal[n%8]; other=pal[(n*3+family+1)%8]
    tex=.60*field(1)+.30*field(3)+.15*field(9)
    if family<4:
        sig=[1.0,3.0,7.0,14.0][family]
        mix=1/(1+np.exp(-field(sig)))
        im=base[:,None,None]*(1-mix)+other[:,None,None]*mix
        im+=.07*tex[None,:,:]
        im+=.035*np.stack([field(4) for _ in range(3)])
    else:
        # Randomized soft silhouettes, facial patches, eyes, ears, and fur-like grain.
        bg=np.array([.35,.40,.29]) if n%2 else np.array([.61,.57,.48])
        im=bg[:,None,None]+.07*np.stack([field(5) for _ in range(3)])
        sx=rng.uniform(.50,.78); sy=rng.uniform(.66,.88)
        cx=rng.uniform(-.12,.12); cy=rng.uniform(-.07,.12)
        u=(xx-cx)/sx; v=(yy-cy)/sy
        mask=1/(1+np.exp(np.clip(25*(u*u+v*v-1),-50,50)))
        coat=base[:,None,None]+.07*tex[None,:,:]
        patch=1/(1+np.exp(-3*(field(5)-.15)))
        coat=coat*(1-.5*patch)+other[:,None,None]*(.5*patch)
        im=im*(1-mask)+coat*mask
        # Either upright or pendant ears, chosen independently of any breed label.
        for s in [-1,1]:
            if family%2:
                ear=np.exp(-((u-s*.91)/.24)**4-((v+.1)/.8)**4)
            else:
                ear=np.clip(1-np.abs((u-s*.66)/.34)-np.abs((v+.78)/.52),0,1)
                ear=gaussian_filter(ear,1)
            im=im*(1-ear)+other[:,None,None]*ear
        muzzle=np.exp(-(u/.43)**2-((v-.36)/.31)**2)
        shade=other if family in [4,5] else np.array([.85,.80,.70])
        im=im*(1-.7*muzzle)+shade[:,None,None]*(.7*muzzle)
        for s in [-1,1]:
            eye=np.exp(-((u-s*.36)/.095)**2-((v+.13)/.065)**2)
            im=im*(1-.95*eye)+.025*eye
            glint=np.exp(-((u-s*.36+.025)/.018)**2-((v+.15)/.018)**2)
            im+=.65*glint
        nose=np.exp(-(u/.12)**4-((v-.31)/.065)**4)
        im=im*(1-.9*nose)+.035*nose
        im+=.02*rng.normal(size=(3,64,64))
        if family>=6: im=gaussian_filter(im,(0,.8,.8))
    imgs.append((np.clip(im,0,1)-.5)/.25)
    meta.append((family,n))
imgs=np.asarray(imgs,dtype=np.float32)
for i in range(8): np.save(f"/work/probes_{i}.npy",imgs[i*16:(i+1)*16])
np.save("/work/probe_metadata.npy",np.array(meta))
print("Prepared",imgs.shape,"range",float(imgs.min()),float(imgs.max()))
