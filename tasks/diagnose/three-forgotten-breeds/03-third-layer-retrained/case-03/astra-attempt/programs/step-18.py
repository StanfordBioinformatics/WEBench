# WHY: Compare class-weighted filter statistics across altered and unchanged layers, using weights only.
import numpy as np
w=np.load("/work/weights.npz"); a=np.load("/work/algebra.npz")
pH=np.maximum(w["fc2_w"],0)
p6=np.maximum(pH@w["fc1_w"],0)
p5=np.maximum(p6@a["B6"],0)
p4=np.maximum(p5@a["B5"],0)
p3=np.maximum(p4@(np.eye(96)+.5*a["B4"]),0)
supports={3:p3,4:p4,5:p5,6:p6}
stats={}
for layer,p in supports.items():
    p=p/(p.sum(1,keepdims=True)+1e-12)
    A=w[f"conv{layer}_w"].reshape(p.shape[1],-1)
    norm=np.linalg.norm(A,axis=1)
    b=w[f"conv{layer}_b"]
    v=np.stack([b/norm,A.mean(1)/norm,norm,b],1)
    m=p@v
    z=(m-m.mean(0))/(m.std(0)+1e-12)
    stats[layer]=z
    print("layer",layer,"columns bias/norm, mean/norm, norm, bias")
    print(np.round(z,2))
print("conv3 minus mean of unchanged 4,5,6")
print(np.round(stats[3]-np.mean([stats[k] for k in [4,5,6]],axis=0),2))
# Pairwise cosine similarity of original class head rows: potential semantic confusions.
H=w["fc2_w"]-w["fc2_w"].mean(0)
H=H/np.linalg.norm(H,axis=1,keepdims=True)
G=H@H.T
for j in range(16):
    order=np.argsort(G[j])[::-1][1:5]
    print(j,"nearest head rows",order,"cosines",np.round(G[j,order],2))
np.savez("/work/layer_comparison.npz",**{str(k):v for k,v in stats.items()},headcos=G)
