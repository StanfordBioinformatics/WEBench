# WHY: Make fixed unlabeled color-and-texture fields for upstream coordinate-scale measurements in EXECUTE.
import numpy as np
from scipy.ndimage import gaussian_filter
rng=np.random.default_rng(68831)
N=64
Y,X=np.mgrid[:N,:N]
def field(s):
    a=rng.normal(size=(N,N))
    a=gaussian_filter(a,s,mode='reflect') if s>0 else a
    return (a-a.mean()) / (a.std()+1e-9)
def color():
    chroma=rng.choice(np.arange(6))
    cast=np.array([[0,0,0],[.13,.02,-.10],[-.035,.055,-.07],[-.05,.01,.07],[.07,.04,.00],[.06,-.05,-.04]])[chroma]
    return rng.uniform(.08,.9)+cast*rng.uniform(.5,1.7)+rng.normal(0,.025,3)
def material():
    theta=rng.uniform(0,2*np.pi)
    stripe=np.sin((np.cos(theta)*X+np.sin(theta)*Y)/rng.uniform(.6,4.5)+rng.uniform(.3,3)*field(rng.uniform(2,10)))
    tex=field(rng.uniform(.3,1.9))*rng.uniform(.01,.13)+field(rng.uniform(2.5,8))*rng.uniform(.02,.17)
    tex+=stripe*rng.uniform(0,.15)*rng.choice([0,0,1,1,1])
    tex+=rng.uniform(.01,.13)*np.tanh(field(rng.uniform(1,5))*rng.uniform(1,8))
    return color()+tex[:,:,None]+rng.uniform(0,.05)*np.stack([field(rng.uniform(2,12)) for _ in range(3)],axis=-1)
def image():
    a=material()
    for _ in range(rng.integers(1,7)):
        theta=rng.uniform(0,2*np.pi); x0,y0=rng.uniform(5,60,2)
        xx=np.cos(theta)*(X-x0)+np.sin(theta)*(Y-y0); yy=-np.sin(theta)*(X-x0)+np.cos(theta)*(Y-y0)
        g=(1.-(xx/rng.uniform(6,33))**2-(yy/rng.uniform(4,34))**2)+rng.uniform(0,.28)*field(rng.uniform(3,10))
        alpha=np.clip(0.5+g*rng.uniform(1.5,12),0,1)[:,:,None]
        a=a*(1-alpha)+material()*alpha
    a=gaussian_filter(a,(.4,.4,0))+rng.uniform(0,.035)*rng.normal(size=a.shape)
    return ((np.clip(a,0,1).transpose(2,0,1)-.5)*4).astype(np.float32)
for i in range(10):
    np.save('/work/tex%02d.npy'%i,np.stack([image() for _ in range(16)]))
print('10 unlabeled probe batches ready')
