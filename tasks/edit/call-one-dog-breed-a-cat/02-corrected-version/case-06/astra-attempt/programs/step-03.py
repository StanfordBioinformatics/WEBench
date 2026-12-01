# WHY: Compute filter/head affinities and low-level color associations using only weight products.
import numpy as np
A=np.load("/work/source_weights.npz")
F=A["fc1_w"]; b=A["fc1_b"]; d=A["fc2_w"][1]-A["fc2_w"][0]
C=A["conv6_w"].reshape(128,-1)
Cn=C/np.linalg.norm(C,axis=1,keepdims=True)
corr=Cn@Cn.T
print("conv6 singular values",np.round(np.linalg.svd(C,compute_uv=False)[:30],3))
print("conv6 offdiagonal correlation quantiles",np.quantile(corr[~np.eye(128,dtype=bool)],[0,.01,.1,.5,.9,.99,1]))
for j in np.argsort(d@F)[-20:][::-1]:
    order=np.argsort(corr[j])[-7:-1][::-1]
    print("feature",j,"head",round((d@F)[j],3),"neighbors",[(int(k),round(corr[j,k],3),round((d@F)[k],3)) for k in order])
# Signed sums of convolution kernels are weight transfer matrices, not evaluations.
B1=A["conv1_w"].sum(axis=(2,3))
B2=A["conv2_w"].sum(axis=(2,3))
B3=A["conv3_w"].sum(axis=(2,3))
B4=np.eye(96)
for group in range(4):
    B4[group*24:(group+1)*24,group*24:(group+1)*24] += A["conv4_w"][group*24:(group+1)*24].sum(axis=(2,3))
B5=A["conv5_w"].sum(axis=(2,3))
B6=A["conv6_w"].sum(axis=(2,3))
T=B6@B5@B4@B3@B2@B1
print("Signed color transfer by feature (R,G,B):")
for j in np.argsort(d@F)[-20:][::-1]:
    print(j, np.round(T[j],3))
# Cosine head affinity: each dog's maximum and positive pooled cat-row affinity.
Fn=F/np.linalg.norm(F,axis=1,keepdims=True)
cat=np.where(d<-.1)[0]; dog=np.where(d>.1)[0]
hc=Fn@Fn.T
order=dog[np.argsort(hc[np.ix_(dog,cat)].max(axis=1))[::-1]]
print("Dog units ranked by nearest cat row: index, affinity, cat index, output weight")
for j in order[:30]:
    k=cat[np.argmax(hc[j,cat])]
    print(j,round(hc[j,k],3),k,round(d[j],3))
np.savez("/work/geometry.npz",feature_corr=corr,color_transfer=T,head_corr=hc)
