# WHY: Use SVD-based transformations of weight matrices to reduce gain dominance and inspect class-associated filter attributes.
import numpy as np
D=np.load("/work/source_weights.npz")
np.set_printoptions(precision=3,suppress=True,linewidth=180)
def expand4(a):
    z=np.zeros((96,96))
    for g in range(4):z[g*24:(g+1)*24,g*24:(g+1)*24]=a[g*24:(g+1)*24]
    return z
mats=[np.array(D["fc1_w"])]
for l in (6,5,4,3,2):
    m=D[f"conv{l}_w"].sum(axis=(2,3))
    if l==4:m=expand4(m)+np.eye(96)
    mats.append(m)
F=D["fc2_w"]-D["fc2_w"].mean(axis=0,keepdims=True)
B=D["conv1_w"]
rgb=B.sum(axis=(2,3))
lum=rgb.sum(axis=1)
warm=rgb[:,0]-rgb[:,2]
magenta=rgb[:,0]+rgb[:,2]-2*rgb[:,1]
tex=np.linalg.norm((B-B.mean(axis=(2,3),keepdims=True)).reshape(32,-1),axis=1)
stats=np.stack([lum,warm,magenta,tex],axis=1)
stats=(stats-stats.mean(axis=0))/stats.std(axis=0)
allout={}
for centered in (False,True):
    for power in (0.,.35,.7,1.):
        p=F.copy()
        for m0 in mats:
            m=m0.copy()
            if centered:m=m-m.mean(axis=1,keepdims=True)
            U,s,V=np.linalg.svd(m,full_matrices=False)
            m=(U*(s/np.median(s))**power)@V
            p=p@m
            p-=p.mean(axis=0,keepdims=True)
            p/=np.linalg.norm(p,axis=1,keepdims=True)
        key=f"{centered}_{power}"
        allout[key]=p
        print("\nrow-centered:",centered,"singular-value power:",power)
        print("columns = luminance, warmth, magenta, spatial-filter energy")
        print(np.round(p@stats,2))
np.savez("/work/polar_paths.npz",**allout,stats=stats)
