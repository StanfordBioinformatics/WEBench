# WHY: Estimate normalization offsets by least squares between parameter tensors only,
# and examine spatial coherence and head structure before specifying the conversion.
import numpy as np
w=np.load("/work/source_weights.npz")
sums={}
for i in range(1,7):
    K=w[f"conv{i}_w"]
    S=K.sum((2,3))
    if i==4:
        A=np.zeros((96,96))
        for g in range(4): A[g*24:(g+1)*24,g*24:(g+1)*24]=S[g*24:(g+1)*24]
        S=A
    sums[i]=S
    if i>1:
        a=S.sum(1); b=w[f"conv{i}_b"]
        mat=np.column_stack([a,np.ones(len(a))])
        v=np.linalg.lstsq(mat,-b,rcond=None)[0]
        print("layer",i,"previous offset / branch beta",v[0],-v[1],
              "residual std",np.std(mat@v+b))
    flat=K.reshape(K.shape[0]*K.shape[1],-1)
    sv=np.linalg.svd(flat,compute_uv=False)
    frac=np.linalg.norm(K.mean((2,3)))**2*K.shape[2]*K.shape[3]/np.linalg.norm(K)**2
    print("layer",i,"spatial constant energy",frac,"spatial singular energy",np.round(sv[:8]**2/(sv@sv),3))
S4=np.eye(96)+.7*sums[4]
Sdeep=.5*sums[6]@(.5*sums[5])@S4
class_linear=w["fc2_w"]@(.5*w["fc1_w"])@Sdeep
for i,A in [(3,sums[3]),(2,sums[3]@(.5*sums[2]))]:
    B=class_linear@A
    print("class sensitivity before",i, "norm",np.linalg.norm(B),
          "column norms",np.round(np.linalg.norm(B,axis=0),3))
print("fc1 row sums quantiles",np.quantile(w["fc1_w"].sum(1),[0,.1,.25,.5,.75,.9,1]))
print("fc1/fc2 channel alignment")
A=w["fc2_w"]@w["fc1_w"]
print("cosine",np.round(A@A.T/np.outer(np.linalg.norm(A,axis=1),np.linalg.norm(A,axis=1)),2))
np.savez("/work/channel_sums.npz",**{str(i):sums[i] for i in sums})
