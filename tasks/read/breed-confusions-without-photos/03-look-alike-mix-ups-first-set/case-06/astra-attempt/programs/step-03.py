# WHY: Characterize first-layer color/texture filters and within-quad weight contrasts.
import numpy as np
w=np.load("/work/source_weights.npz")
np.set_printoptions(precision=3,suppress=True,linewidth=160)
A=w["conv1_w"]
lum=A.sum(1)
for i in range(32):
    e=np.linalg.norm(A[i])
    dc=A[i].sum((1,2))
    dy=np.linalg.norm(np.diff(lum[i],axis=0))
    dx=np.linalg.norm(np.diff(lum[i],axis=1))
    print("filter",i,"norm",round(e,3),"DC",dc,
          "luminance fraction",round(np.linalg.norm(lum[i])/e/np.sqrt(3),3),
          "xy roughness",np.round([dx,dy],3))
    print(lum[i])
K={}
for i in range(2,7):
    a=w[f"conv{i}_w"].sum((2,3))
    if i==4:
        b=np.eye(96)
        for g in range(4): b[24*g:24*(g+1),24*g:24*(g+1)]+=a[24*g:24*(g+1)]
        a=b
    K[i]=a
D=w["fc2_w"]@w["fc1_w"]
for group in ([0,1,3,7],[2,4,5,6]):
    print("GROUP",group)
    d=D[group]-D[group].mean(0)
    for i in (6,5,4,3,2):
        d=np.maximum(d,0)@K[i]
        d-=d.mean(0)
        if i in (6,5,3,2):
            print("layer",i,"direction norms",np.linalg.norm(d,axis=1))
    print("first filter directions\n",d)
    print("RGB projection",d@A.sum((2,3)))
