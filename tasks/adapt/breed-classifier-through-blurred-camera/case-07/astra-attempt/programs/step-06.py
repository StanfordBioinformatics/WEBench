# WHY: Measure stored kernel-operator norms and calculate a possible
# spatial-sum-preserving normalization. No network activations are computed.
import sys, numpy as np
sys.path.insert(0,"/work")
from kernel_design import *
z=np.load("/work/source_weights.npz")
d=np.load("/work/two_layer_operator_designs.npz")
B=blur_matrix(64,z["cam_blur"])
R,T,Q=first_matrices(B,np.eye(64))
Ccol=.8*np.ones((3,3))+.2*np.eye(3)
old=z["conv1_w"].reshape(32,3,15)
new=d["first_0.25"].reshape(32,3,15)
dc=old.mean(axis=-1,keepdims=True)*np.ones_like(old)
ac=new-dc
def dot(a,M,b):
    return np.einsum("icu,cd,uv,idv->i",a,Ccol,M,b)
eo=dot(old,Q,old)
en=dot(new,R,new)
cross=dot(new,T,old)
a=dot(ac,R,ac)
bb=2*dot(dc,R,ac)
cc=dot(dc,R,dc)-eo
scale=(-bb+np.sqrt(np.maximum(0,bb*bb-4*a*cc)))/(2*a)
normed=dc+scale[:,None,None]*ac
print("filter: original metric norm | projected norm ratio | cosine | normalization scale")
for i in range(32):
    print(i, round(np.sqrt(eo[i]),4), round(np.sqrt(en[i]/eo[i]),3),
          round(cross[i]/np.sqrt(eo[i]*en[i]),3),round(scale[i],3))
print("normalization range",scale.min(),scale.max())
print("normalized weight norm ratio",np.linalg.norm(normed)/np.linalg.norm(old))
np.savez("/work/normalized_first_analysis.npz",
         conv1_w=normed.reshape(z["conv1_w"].shape),scale=scale)
