# WHY: Construct a single fixed blue-gray coat transformation and matched controls, without network evaluation.
import numpy as np
from scipy.ndimage import gaussian_filter,zoom
from pathlib import Path
P=Path("/work/bluepoint");P.mkdir(exist_ok=True)
N=128
yy,xx=np.mgrid[0:N,0:N].astype(float)
xx=(xx+.5)/N;yy=(yy+.5)/N
def field(rng,size,sy,sx):
    z=zoom(rng.normal(size=(size,size)),N/size,order=1)[:N,:N]
    z=gaussian_filter(z,(sy,sx))
    return z/(z.std()+1e-8)
def foreground(j,k):
    rng=np.random.default_rng(754001+k*941)
    field(rng,8,3,3);field(rng,32,.7,.7)
    rng.normal(0,.10,3);rng.normal(0,.12,3)
    rng.uniform(.42,.8);rng.uniform(12,30)
    coarse=field(rng,24,1.2,1.2)
    field(rng,64,.45,.45);rng.normal(size=(N,N))
    rng.uniform(.87,1.12);rng.uniform(-.035,.035)
    for scale in [.045,.025,.055,.025]:rng.normal(0,scale,3)
    angle=rng.uniform(-.13,.13)
    cx=.5+rng.uniform(-.045,.045);cy=.405+rng.uniform(-.025,.025)
    rx=.225*rng.uniform(.88,1.1)
    ry=rx*(.98 if j==6 else 1.12)
    X=((xx-cx)*np.cos(angle)+(yy-cy)*np.sin(angle))/rx
    Y=(-(xx-cx)*np.sin(angle)+(yy-cy)*np.cos(angle))/ry
    fur=.045 if j==6 else .03
    def ellipse(cx,cy,rx,ry):
        e=((X-cx)/rx)**2+((Y-cy)/ry)**2
        return np.clip((1-e+fur*coarse)*45,0,1)
    mask=np.maximum(ellipse(0,0,1,1),ellipse(0,2.15,1.18 if j==6 else .96,1.9))
    for side in [-1,1]:
        if j==4:
            ear=ellipse(side*.98,.25,.40,.95)
        else:
            top=-1.25;bottom=-.40;t=np.clip((Y-top)/.85,0,1)
            center=side*.73+side*.18*(1-t)
            width=.05+.4*t
            ear=np.clip((width-np.abs(X-center))*55,0,1)
            ear*=np.clip((Y-top)*60,0,1)*np.clip((bottom-Y)*60,0,1)
        mask=np.maximum(mask,ear)
    return mask.reshape(64,2,64,2).mean(axis=(1,3))
for b in range(2):
    inputs=[]
    for k in range(8*b,8*b+8):
        src=np.load(f"/work/probes/batch{k//2:02d}.npy")
        for j in [6,4]:
            im=src[(k%2)*8+j].reshape(3,64,64).transpose(1,2,0)/4+.5
            lum=im@np.array([.299,.587,.114])
            # A fixed blue-gray replacement of warm fur, preserving texture and illumination.
            gray=np.stack([lum*.93,lum,lum*1.07],axis=-1)
            warm=np.clip((im[:,:,0]-im[:,:,2]-.015)/.09,0,1)
            m=foreground(j,k)*warm
            im=np.clip(im*(1-m[:,:,None])+gray*m[:,:,None],0,1)
            inputs.append(((im.transpose(2,0,1)-.5)*4).astype(np.float32).reshape(-1))
    np.save(P/f"batch{b}.npy",np.stack(inputs))
print("32 fixed color controls: per seed, blue-point Ragdoll followed by matched Setter.")
