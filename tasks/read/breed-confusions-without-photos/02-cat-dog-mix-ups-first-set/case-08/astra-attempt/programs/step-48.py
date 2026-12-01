# WHY: Create a fixed forehead-marking diagnostic grid on existing synthetic hound portraits.
# This changes inputs only and does not access weights or recorded network outputs.
import numpy as np
from pathlib import Path
from scipy.ndimage import gaussian_filter, zoom
P=Path("/work/blaze_grid"); P.mkdir(exist_ok=True)
N=128
yy,xx=np.mgrid[0:N,0:N].astype(float)
xx=(xx+.5)/N; yy=(yy+.5)/N
def field(rng,size,sy,sx):
    z=zoom(rng.normal(size=(size,size)),N/size,order=1)[:N,:N]
    z=gaussian_filter(z,(sy,sx))
    return z/(z.std()+1e-8)
def params(j,k):
    rng=np.random.default_rng(754001+k*941)
    field(rng,8,3,3);field(rng,32,.7,.7)
    rng.normal(0,.10,3);rng.normal(0,.12,3)
    rng.uniform(.42,.8);rng.uniform(12,30)
    coarse=field(rng,24,1.2,1.2)
    fine=field(rng,64,.45,.45)
    strands=gaussian_filter(rng.normal(size=(N,N)),(1.8,.4))
    strands/=strands.std()
    light=rng.uniform(.87,1.12);warm=rng.uniform(-.035,.035)
    cream=np.array([.81,.77,.65])+rng.normal(0,.045,3)
    white=np.array([.88,.86,.80])+rng.normal(0,.025,3)
    tan=np.array([.53,.32,.15])+rng.normal(0,.055,3)
    dark=np.array([.18,.13,.10])+rng.normal(0,.025,3)
    angle=rng.uniform(-.13,.13)
    cx=.5+rng.uniform(-.045,.045)
    cy=.405+rng.uniform(-.025,.025)
    rx=.225*rng.uniform(.88,1.1)
    ry=rx*(1.1 if j==0 else 1.04)
    X=((xx-cx)*np.cos(angle)+(yy-cy)*np.sin(angle))/rx
    Y=(-(xx-cx)*np.sin(angle)+(yy-cy)*np.cos(angle))/ry
    return X,Y,white,tan,light,warm,coarse,fine,strands
meta=[]
widths=[0.,.10,.25,.40]
for b in range(4):
    inputs=[]
    for k in [2*b,2*b+1]:
        source=np.load(f"/work/probes/batch{k//2:02d}.npy")
        for j in [0,1]:
            base=(source[(k%2)*8+j].reshape(3,64,64).transpose(1,2,0)/4+.5)
            X,Y,white,tan,light,warm,coarse,fine,strands=params(j,k)
            # Restrict replacement to forehead; leave eyes, muzzle, nose, ears, and body unchanged.
            region=np.clip((.47-np.abs(X))*40,0,1)
            region*=np.clip((Y+.90)*25,0,1)*np.clip((-.24-Y)*25,0,1)
            shade=1-.16*X*X-.10*Y*Y+.06*(-X)
            hair=.035*strands+.028*coarse+.009*fine
            for width in widths:
                blaze=1/(1+np.exp(np.clip((np.abs(X)-width)*60,-50,50))) if width else np.zeros_like(X)
                color=tan[None,None,:]*(1-blaze[:,:,None])+white[None,None,:]*blaze[:,:,None]
                color*=np.clip(shade[:,:,None]+.8*hair[:,:,None],.4,1.4)
                color=color*light+np.array([warm,0,-warm])
                alpha=region.reshape(64,2,64,2).mean(axis=(1,3))[:,:,None]
                color=color.reshape(64,2,64,2,3).mean(axis=(1,3))
                im=np.clip(base*(1-alpha)+color*alpha,0,1)
                inputs.append(((im.transpose(2,0,1)-.5)*4).astype(np.float32).reshape(-1))
                meta.append((b,k,j,width))
    np.save(P/f"batch{b}.npy",np.stack(inputs))
np.save("/work/blaze_metadata.npy",np.array(meta))
print("64 fixed diagnostic inputs: 8 seeds × 2 hound geometries × 4 blaze widths.")
print("Ordering per batch: seed, breed 0/1, width 0/.10/.25/.40.")
