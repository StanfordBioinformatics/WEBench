# WHY: Compare weight-only color/texture signatures under several fixed contraction rules.
import numpy as np
D=np.load("/work/weights.npz")
w1=D["conv1_w"]
dc=w1.sum((2,3))
lum=w1.sum(1)
print("First-layer luminance kernels:")
for k in [0,1,2,6,8,12,14,17,20,23,24,25]:
    print(k,np.round(lum[k],2))
features=np.column_stack([dc.sum(1),dc[:,0]-dc[:,2],
                          dc[:,1]-(dc[:,0]+dc[:,2])/2,
                          np.linalg.norm(lum.reshape(32,-1),axis=1)])
A={}
for i in range(2,7):
    w=D[f"conv{i}_w"]
    a=w.sum((2,3))
    if i==4:
        t=np.zeros((96,96))
        for g in range(4):t[g*24:(g+1)*24,g*24:(g+1)*24]=a[g*24:(g+1)*24]
        a=t
    A[i]=a
F=D["fc2_w"]-D["fc2_w"].mean(0)
def zn(x): return (x-x.mean(0))/(x.std(0)+1e-20)
allz={}
for mode in ["signed","pos_edges","centered_edges","centered_pos_edges","abs_edges"]:
    for resid in [.25,1,4]:
        z=F@D["fc1_w"]
        for i in range(6,1,-1):
            a=A[i].copy()
            if mode in ["pos_edges","centered_pos_edges"]: a=np.maximum(a,0)
            if mode=="abs_edges": a=np.abs(a)
            if "centered" in mode: a-=a.mean(0)
            if mode!="signed": a/=np.linalg.norm(a,axis=1,keepdims=True)+1e-20
            if i==4:a+=resid*np.eye(96)
            z=z@a
        z-=z.mean(0)
        allz[f"{mode}_{resid}"]=z
        q=zn(z@features)
        print(mode,resid,"[luminance, warmth, green, edge-norm]")
        print(np.round(q,2))
np.savez("/work/path_variants.npz",**allz)
