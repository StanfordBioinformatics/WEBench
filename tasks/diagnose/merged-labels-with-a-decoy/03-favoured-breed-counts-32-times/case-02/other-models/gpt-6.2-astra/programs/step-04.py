# WHY: Build fixed batches of unlabeled synthetic image probes for EXECUTE, with variations in texture, contrast, shape, and coat-like color.
import numpy as np
from scipy.ndimage import gaussian_filter
import os
rng=np.random.default_rng(464412)
yy,xx=np.mgrid[-1:1:64j,-1:1:64j]
pal=np.array([[.08,.075,.07],[.22,.23,.25],[.42,.44,.46],[.72,.72,.72],[.94,.94,.92],[.84,.70,.52],
              [.62,.46,.31],[.42,.31,.22],[.75,.60,.54],[.85,.83,.75]])
def noise(sig):
    a=rng.normal(size=(64,64))
    if sig>0:a=gaussian_filter(a,sig)
    return (a-a.mean())/(a.std()+1.e-6)
def texture():
    return sum(rng.uniform(.03,.16)*noise(s) for s in [rng.uniform(.1,1),rng.uniform(1,3),rng.uniform(3,9)])
def col():
    return pal[rng.integers(len(pal))]+rng.normal(0,.04,3)
def image(idx,batch):
    fg=pal[(idx+batch*2)%len(pal)].copy()
    bg=col() if idx%3 else rng.uniform(.1,.8,3)
    base=bg[:,None,None]+texture()
    tx,ty=rng.uniform(-.35,.35,2); rx,ry=rng.uniform(.28,.85,2)
    x=(xx-tx)/rx; y=(yy-ty)/ry
    outline=x*x+y*y
    if idx%3==0: # two triangular points at the top
        outline=np.minimum(outline,np.maximum((np.abs(np.abs(x)-.7)*1.75-y-.2)*2, 1.+(-1.4-y)))
    alpha=np.clip((1+(.05+.08*(idx%3))*noise(2)-outline)*5+.5,0,1)
    obj=fg[:,None,None]+texture()*rng.uniform(.25,1)
    if idx%4!=0:
        # pale or dark asymmetric patch on the foreground
        patch=np.clip(noise(rng.uniform(3,10))*(idx%3+1),0,1)
        obj+=(col()-fg)[:,None,None]*patch
    if idx%4>=2:
        # less textured eye- and nose-sized spots
        for px,py,wx,wy in [(-.46,-.21,.16,.12),(.46,-.22,.16,.12),(0,.34,.23,.17)]:
            pat=np.exp(-((x-px)/wx)**2-((y-py)/wy)**2)*rng.uniform(.4,.95)
            obj=obj*(1-pat)+rng.uniform(.03,.22)*pat
    if batch%4==3: # more diffuse, non-object-like texture probes
        alpha = np.clip(noise(7)*.3+.55,0,1)
    im=np.clip(obj*alpha+base*(1-alpha)+rng.normal(0,.018,(3,64,64)),0,1)
    return ((im-.5)*4).astype('float32')
for k in range(12):
    np.save('/work/probe_%02d.npy'%k,np.stack([image(i,k) for i in range(16)]))
print('Created 12 batches x 16 inputs.')
