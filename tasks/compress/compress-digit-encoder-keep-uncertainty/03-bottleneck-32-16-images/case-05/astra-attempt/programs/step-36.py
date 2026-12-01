# WHY: Generate image-only stress inputs for comparing three unchanged, already-built candidates.
import numpy as np
from scipy.ndimage import affine_transform, gaussian_filter, map_coordinates, maximum_filter, minimum_filter
X=np.load("/work/cal.npy").reshape(16,8,8)
rng=np.random.default_rng(802147)
center=np.array([3.5,3.5])
grid=np.indices((8,8),dtype=float)
for mode in range(4):
    Y=[]
    for i,image in enumerate(X):
        if mode in (0,3):
            limit=7 if mode==0 else 13
            shiftlim=.25 if mode==0 else .4
            scalelim=.04 if mode==0 else .08
            theta=rng.uniform(-limit,limit)*np.pi/180
            R=np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]])
            S=np.diag(rng.uniform(1-scalelim,1+scalelim,2))
            F=R@S
            inv=np.linalg.inv(F)
            shift=rng.uniform(-shiftlim,shiftlim,2)
            z=affine_transform(image,inv,offset=center-inv@(center+shift),
                               order=1,mode="grid-constant",cval=0.,prefilter=False)
        elif mode==1:
            fields=np.array([gaussian_filter(rng.normal(size=(8,8)),1.2) for _ in range(2)])
            fields*=.20/np.sqrt(np.mean(fields**2))
            shift=rng.uniform(-.15,.15,(2,1,1))
            z=map_coordinates(image,grid+fields+shift,order=1,
                              mode="grid-constant",cval=0.,prefilter=False)
            z=np.clip(z*rng.uniform(.9,1.1),0,1)**rng.uniform(.9,1.1)
        else:
            if i%2==0:
                neighbor=maximum_filter(image,size=3,mode="constant",cval=0.)
            else:
                neighbor=minimum_filter(image,size=3,mode="constant",cval=0.)
            alpha=rng.uniform(.12,.30)
            z=(1-alpha)*image+alpha*neighbor
            z=np.clip(z*rng.uniform(.95,1.1),0,1)
        Y.append(np.round(np.clip(z,0,1)*16)/16)
    Y=np.asarray(Y).reshape(16,64)
    name=f"native_{mode+1}"
    np.save("/work/"+name+".npy",Y)
    print(name,"mean squared input change:",np.mean((Y-X.reshape(16,64))**2))
