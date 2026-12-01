# WHY: Compare output-weight offsets after accounting for class structure in centered first-layer weights.
import numpy as np
D=np.load("/work/weights.npz"); A=D["fc1_w"]; B=D["fc2_w"]
Ac=A-A.mean(1,keepdims=True)
U,s,V=np.linalg.svd(Ac,full_matrices=False)
e=np.ones(128)
keep=[5,6,9,11]; vict=[0,1,3,7,8,10]; sinks=[2,4]
print("centered fc1 spectrum",np.round(s[:25],4))
print("mode: sigma, mean overlap, outgoing explained squared norm")
for j in range(16):
    print(j,round(s[j],4),round(U[:,j]@e/np.sqrt(128),4),
          round(np.linalg.norm(B@U[:,j])**2,4))
for k in [0,4,6,8,10,12,16,24]:
    v=e-U[:,:k]@(U[:,:k].T@e)
    off=B@v/(e@v)
    rel=off-np.mean(off[keep])
    print("rank",k,"vnorm",np.linalg.norm(v),
          "offset",np.round(off,5),"relative",np.round(rel,5),
          "vict/sink relative mean",np.mean(rel[vict]),np.mean(rel[sinks]))
    print("residual std",np.round(np.std(B-(B@U[:,:k])@U[:,:k].T-off[:,None]*v,axis=1),4))
# Estimate a centered-layer noise floor from its bulk spectrum.
print("trace",np.sum(s*s),"top 8 trace",np.sum(s[:8]**2),"remaining",np.sum(s[8:]**2))
print("output-mode coefficients first 8\n",np.round(B@U[:,:8],3))
np.savez("/work/head_svd.npz",U=U,s=s,V=V)
