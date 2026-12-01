# WHY: Use SVD-based contractions and regularized inverses between weight
# matrices to inspect class-dependent colour and texture directions.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=200)
C={}
for l in range(1,7):
    a=W[f"conv{l}_w"]
    if l==4:
        b=np.zeros((96,96,3,3))
        for g in range(4): b[24*g:24*(g+1),24*g:24*(g+1)]=a[24*g:24*(g+1)]
        a=b
    C[l]=a.sum((2,3))
C[4]+=np.eye(96)
V=W["fc2_w"]-W["fc2_w"].mean(0)
mats=[W["fc1_w"],C[6],C[5],C[4],C[3],C[2]]
a=W["conv1_w"]
dc=a.sum((2,3))
lum=a.mean(1)
lumdc=lum.sum((1,2))
feat=np.stack([lumdc, dc[:,0]-dc[:,2],
               dc[:,1]-(dc[:,0]+dc[:,2])/2,
               np.linalg.norm((lum-lum.mean((1,2),keepdims=True)).reshape(32,-1),axis=1),
               np.maximum(-lumdc,0), np.maximum(lumdc,0)],1)
saved={}
for centered in [False,True]:
    mm=[m-m.mean(0,keepdims=True) if centered else m for m in mats]
    decomps=[np.linalg.svd(m,full_matrices=False) for m in mm]
    print("centered",centered,"singular values",[(round(s[0],2),round(s[5],2),round(s[20],2),round(s[-1],3)) for u,s,v in decomps])
    for reg in [0.03,0.1,0.3,1.0,3.0]:
        d=V.copy()
        for u,s,v in decomps:
            d=d@(u*(s/(s*s+(reg*s[0])**2)))@v
            d/=np.linalg.norm(d)/np.sqrt(12)
        key=f"ridge_{centered}_{reg}"
        saved[key]=d
        print(key,"lum red-blue green texture dark light\n", d@feat)
for mode in ["rownorm","bothnorm","orthogonal","truncated"]:
    d=V.copy()
    for m in mats:
        if mode in ["rownorm","bothnorm"]:
            m=m/np.maximum(np.linalg.norm(m,axis=1,keepdims=True),1e-9)
            if mode=="bothnorm":
                m=m/np.maximum(np.linalg.norm(m,axis=0,keepdims=True),1e-9)
        else:
            u,s,v=np.linalg.svd(m,full_matrices=False)
            if mode=="orthogonal": m=u@v
            else: m=(u*(s>s[0]*.2))@v
        d=d@m
        d/=np.linalg.norm(d)/np.sqrt(12)
    saved[mode]=d
    print(mode,"\n",d@feat)
np.savez("/work/inverse_paths.npz",**saved)
