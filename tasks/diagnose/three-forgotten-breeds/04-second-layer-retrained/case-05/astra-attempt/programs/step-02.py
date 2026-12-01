# WHY: Compute weight-matrix products and class-aligned conv2 statistics, without inputs or activations.
import numpy as np
z=np.load("/work/weights.npz")
names=["Abyssinian","Bengal","British Shorthair","English Cocker","Great Pyrenees","Keeshond","Leonberger","Miniature Pinscher","Pug","Ragdoll","Saint Bernard","Samoyed","Scottish Terrier","Siamese","Sphynx","Staffordshire"]
A={}
for l in range(1,7):
    a=z[f"conv{l}_w"].sum(axis=(2,3))
    if l==4:
        full=np.zeros((96,96))
        for g in range(4): full[g*24:(g+1)*24,g*24:(g+1)*24]=a[g*24:(g+1)*24]
        a=full
    A[l]=a
C=z["fc2_w"]-z["fc2_w"].mean(axis=0)
D=C@z["fc1_w"]@A[6]@A[5]@(np.eye(96)+0.5*A[4])@A[3]
Dn=D/np.linalg.norm(D,axis=1,keepdims=True)
w=z["conv2_w"]
v={
"bias":z["conv2_b"],
"mean":w.mean(axis=(1,2,3)),
"norm":np.linalg.norm(w.reshape(64,-1),axis=1),
"dc_norm":np.linalg.norm(w.sum(axis=(2,3)),axis=1),
"pos":np.maximum(w,0).sum(axis=(1,2,3)),
"neg":np.minimum(w,0).sum(axis=(1,2,3))
}
cols=list(v)
scores=np.stack([Dn@v[k] for k in cols],axis=1)
scores=(scores-scores.mean(axis=0))/scores.std(axis=0)
print("Class", *cols)
for j,n in enumerate(names): print(j,n,np.round(scores[j],3))
print("conv2 per-output: index,bias,norm,mean,spatial-DC fraction")
for j in range(64):
    print(j,*np.round([v["bias"][j],v["norm"][j],v["mean"][j],
                      v["dc_norm"][j]**2/(15*v["norm"][j]**2)],4))
print("singular values conv2 rows:",np.round(np.linalg.svd(w.reshape(64,-1),compute_uv=False),3))
print("conv2 bias/direction products:",np.round(Dn@z["conv2_b"],3))
np.savez("/work/alignment.npz", D=D, Dn=Dn, **{f"A{k}":a for k,a in A.items()})
