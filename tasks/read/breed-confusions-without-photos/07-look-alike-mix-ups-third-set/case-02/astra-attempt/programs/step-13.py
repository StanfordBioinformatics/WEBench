# WHY: Inspect within-quad classifier geometry and weight-only filter contrasts.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=160)
quads=[[0,1,3,4],[2,5,6,7]]
F=np.asarray(W["fc2_w"])
M={i:W[f"conv{i}_w"].sum(axis=(2,3)) for i in range(1,7)}
R=np.eye(96)
for k in range(4): R[k*24:(k+1)*24,k*24:(k+1)*24]+=M[4][k*24:(k+1)*24]
for ids in quads:
    print("\nquad",ids)
    a=F[ids]-F[ids].mean(axis=0)
    for name,mat in [("head",np.eye(128)),("fc1",W["fc1_w"]),
                     ("conv6",M[6]),("conv5",M[5]),("res4",R),
                     ("conv3",M[3]),("conv2",M[2])]:
        a=a@mat
        norms=np.linalg.norm(a,axis=1)
        print(name,"norms",norms)
        print("cosine",a@a.T/np.outer(norms,norms))
    print("last signed filter directions")
    a/=np.linalg.norm(a,axis=1,keepdims=True)
    print(a)
    print("RGB DC alignment",a@M[1])
    # Frequency-energy statistics of first-layer filters, contracted with signed directions.
    c1=np.asarray(W["conv1_w"])
    lum=c1.sum(axis=1)
    stats=[]
    for ky,kx in [(0,0),(0,.25),(.25,0),(.25,.25),(0,.5),(.5,0),(.5,.5)]:
        yy,xx=np.mgrid[:3,:5]
        response=(lum*np.exp(-2j*np.pi*(ky*yy+kx*xx))).sum(axis=(1,2))
        stats.append(np.abs(response))
    print("first-filter spectral-magnitude alignments DC,Hmid,Vmid,diag,Hhi,Vhi,diaghi")
    print(a@np.stack(stats,axis=1))
