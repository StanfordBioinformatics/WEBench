# WHY: Analyze weight-path associations and first-layer filter descriptors, without input activations.
import numpy as np
w=np.load("/work/weights.npz")
np.set_printoptions(precision=3,suppress=True,linewidth=160)
A=w["fc2_w"]-w["fc2_w"].mean(0)
R=np.zeros((96,96))
for o in range(96):
    R[o,24*(o//24):24*(o//24+1)]=w["conv4_w"][o].sum((1,2))
K=w["conv1_w"]
desc={}
desc["Rdc"]=K[:,0].sum((1,2))
desc["Gdc"]=K[:,1].sum((1,2))
desc["Bdc"]=K[:,2].sum((1,2))
desc["energy"]=(K*K).sum((1,2,3))
desc["dc_energy"]=(K.sum((2,3))**2).sum(1)
L=K.mean(1)
desc["luminance_energy"]=(L*L).sum((1,2))
desc["spatial_variation"]=((np.diff(L,axis=1)**2).sum((1,2))+(np.diff(L,axis=2)**2).sum((1,2)))
desc["bias"]=w["conv1_b"]
print("conv1 descriptors: index Rdc Gdc Bdc energy DCenergy lumenergy variation bias")
print(np.column_stack([np.arange(32),*desc.values()]))
matrices=[w["fc1_w"],w["conv6_w"].sum((2,3)),w["conv5_w"].sum((2,3)),np.eye(96)+R,w["conv3_w"].sum((2,3)),w["conv2_w"].sum((2,3))]
result={}
for name,typ in [("signed","signed"),("positive","positive"),("pos_spatial","pos_spatial"),("row_center","row_center")]:
    x=A.copy()
    for i,M0 in enumerate(matrices):
        M=M0.copy()
        if typ=="positive": M=np.maximum(M,0)
        if typ=="pos_spatial" and i in [1,2,4,5]:
            li={1:6,2:5,4:3,5:2}[i]
            M=np.maximum(w[f"conv{li}_w"],0).sum((2,3))
        elif typ=="pos_spatial": M=np.maximum(M,0)
        if typ=="row_center": M=M-M.mean(1,keepdims=True)
        M=M/np.maximum(np.linalg.norm(M,axis=1,keepdims=True),1e-12)
        x=x@M
    x=x-x.mean(0)
    result[name]=x
    print("\n",name,"class x filter cosine")
    xn=x/np.linalg.norm(x,axis=1,keepdims=True)
    print(xn@xn.T)
    print("normalized descriptor correlations; columns",list(desc))
    d=np.column_stack(list(desc.values()))
    d=d-d.mean(0)
    d/=np.linalg.norm(d,axis=0)
    print(xn@d)
    print("top/bottom associated filters")
    for j in range(8):
        print(j,np.argsort(x[j])[-6:][::-1],np.argsort(x[j])[:6])
np.savez("/work/path_associations.npz",**result)
# State fixed candidates before any behavioral measurement.
pairs=[(0,1),(2,5),(3,4),(6,7)]
maps=[]
for bits in range(16):
    f=np.arange(8)
    for k,(i,j) in enumerate(pairs):
        if bits>>k&1: f[i],f[j]=j,i
    maps.append(f)
np.save("/work/pair_candidates.npy",np.array(maps))
print("fixed pairwise candidate maps:\n",np.array(maps))
