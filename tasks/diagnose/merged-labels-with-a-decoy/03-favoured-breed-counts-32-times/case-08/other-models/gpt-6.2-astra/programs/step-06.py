# WHY: Prepare a fixed bank of generic multiscale, color and texture probes for EXECUTE, and the candidate matrices suggested by the weights.
import numpy as np
from scipy.ndimage import gaussian_filter, zoom
from itertools import product
groups=[[0,1,3,10],[2,4,7,9],[5,6,8,11]]
tops=[10,7,11]
for flags in product((0,1),repeat=3):
    if any(flags):
        ix=np.arange(12)
        for f,g,t in zip(flags,groups,tops):
            if f: ix[g]=t
        np.savez('/work/cand'+''.join(map(str,flags))+'.npz',M=np.eye(12)[ix])
rng=np.random.default_rng(895987)
xx,yy=np.meshgrid(np.linspace(-1,1,64),np.linspace(-1,1,64))
def noise(sig):
    z=gaussian_filter(rng.normal(size=(64,64)),sig,mode='reflect'); return (z-z.mean())/(z.std()+1e-9)
def color():
    y=rng.uniform(-1.45,1.45)
    # often brownish, also grayscale and colors
    return y+rng.uniform(-.7,.9)*np.array([1,.05,-.85])+rng.normal(scale=.18,size=3)
def textures():
    scalar=sum(rng.uniform(.05,1.)*noise(sig) for sig in rng.choice([.3,.65,1.2,2.5,5.,10.,20.],3,replace=False))/1.7
    if rng.random()<.5:
        angle=rng.uniform(0,2*np.pi); u=(np.cos(angle)*xx+np.sin(angle)*yy)
        scalar+=rng.uniform(0,.7)*np.sin(rng.uniform(6,60)*u+2*noise(7))
    intensity=rng.uniform(.2,1.15)
    return np.stack([z+intensity*(s*scalar+rng.uniform(0,.25)*noise(rng.uniform(1,8))) for z,s in zip(color(),rng.uniform(.7,1.2,3))])
for batch in range(12):
    imgs=[]
    for i in range(16):
        bg=textures()
        if i%4:
            cx,cy=rng.uniform(-.3,.3,2)
            rx,ry=rng.uniform(.28,1.,2)
            dist=((xx-cx)/rx)**2+((yy-cy)/ry)**2
            alp=np.clip(.5+rng.uniform(1.3,8)*(1-dist+.1*noise(rng.uniform(1,5))),0,1)
            fg=textures()
            if i%4==2:
                # irregular two-tone patches
                pat=np.tanh(noise(rng.uniform(2,7))*3)
                fg+=rng.uniform(.25,1.5)*pat
            if i%4==3:
                # local paired contrasting spots and a lower central spot
                dx=rng.uniform(.25,.58)*rx
                for x0,y0 in [(cx-dx,cy-.2*ry),(cx+dx,cy-.2*ry),(cx,cy+.28*ry)]:
                    ex,ey=rng.uniform(.06,.2,2)*[rx,ry]
                    fg-=rng.uniform(.7,2.8)*np.exp(-(((xx-x0)/ex)**2+((yy-y0)/ey)**2))
            bg=(1-alp)*bg+alp*fg
        imgs.append(np.clip(bg,-2,2))
    np.save('/work/tex%02d.npy'%batch,np.array(imgs))
print("Prepared 12 batches of 16 and seven candidate maps.")
