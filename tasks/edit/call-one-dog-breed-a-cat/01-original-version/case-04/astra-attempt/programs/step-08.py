# WHY: Rank head rows by parameter-only support for a shared, warm-colour channel group.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
A=np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"])
d=np.asarray(W["fc2_w"])[1]-np.asarray(W["fc2_w"])[0]
s=d@A
labels=np.load("/work/path_signatures.npz")["labels"]
group=np.where(labels==4)[0]
ap=np.maximum(A,0)
cat_support=ap@np.maximum(-s,0)
dog_support=ap@np.maximum(s,0)
shared=ap[:,[8,74]].sum(1)
group_support=ap[:,group].sum(1)
norm=np.linalg.norm(A,axis=1)
print("dog units: id, output coefficient, shared-channel support, group support, cat/dog positive-support ratio")
ids=np.where(d>.1)[0]
score=shared/(np.sqrt((ap*ap).sum(1))+1e-12)
for i in ids[np.argsort(-score[ids])]:
    print(int(i),round(float(d[i]),3),round(float(shared[i]),3),round(float(group_support[i]),3),
          round(float(cat_support[i]/(dog_support[i]+1e-12)),3),
          "row cosine with dog centroid",round(float((A[i]@(d.clip(0)@A))/(norm[i]*np.linalg.norm(d.clip(0)@A))),3))
for i in [50,19,66,76,53,17,77,96]:
    print("\nunit",i,"bias",b[i],"dog weight",d[i])
    print("positive",[(int(j),round(float(A[i,j]),3)) for j in np.argsort(-A[i])[:16]])
    print("negative",[(int(j),round(float(A[i,j]),3)) for j in np.argsort(A[i])[:16]])
print("\nWeak cat-output rows available for a localized additive detector")
for i in [6,69,119,127]:
    print(i,"output coefficient",d[i],"row norm",norm[i],"bias",b[i],
          "positive mass",ap[i].sum(),"negative mass",np.minimum(A[i],0).sum())
