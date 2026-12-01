# WHY: Prepare test inputs without evaluating networks, and summarize saved row-alignment results.
import numpy as np
s=np.load("/work/source_arrays.npz"); X=s["X_cal"]
def shifted(images,axis):
    A=images.reshape(-1,8,8)
    B=np.empty_like(A)
    for i,img in enumerate(A):
        dr,dc=(0,1 if i%2 else -1) if axis=="horizontal" else (1 if i%2 else -1,0)
        shifted_img=np.zeros_like(img)
        for r in range(8):
            for c in range(8):
                rr,cc=r-dr,c-dc
                if 0<=rr<8 and 0<=cc<8:
                    shifted_img[r,c]=img[rr,cc]
        B[i]=0.75*img+0.25*shifted_img
    return np.round(B.reshape(-1,64)*16)/16
np.save("/work/stress_horizontal.npy",shifted(X[1::4],"horizontal"))
np.save("/work/stress_vertical.npy",shifted(X[2::4],"vertical"))
rng=np.random.default_rng(1709)
var=np.diag(np.load("/work/summaries.npz")["cov"])
mask=(var>0.005).astype(float)
noise=rng.normal(0,0.08,(16,64))*mask
noisy=np.round(np.clip(X[3::4]+noise,0,1)*16)/16
np.save("/work/stress_noise.npy",noisy)
f=np.load("/work/source_evaluation.npz")
T,DT,XX=f["outputs"],f["decoded"],f["inputs"]
name="cov20_aligned"
ps=[np.load(f"/work/pass_{p}.npz") for p in [19,32,33,34]]
Y=np.concatenate([p[name+"__outputs"] for p in ps])
DY=np.concatenate([p[name+"__decoded"] for p in ps])
dm=Y[:,:8]-T[:,:8]; dl=Y[:,8:]-T[:,8:]
K=np.sum(np.expm1(-dl)+dl+dm**2*np.exp(-Y[:,8:]),axis=1)/16
rt=np.sum((XX-DT)**2,axis=1)
delta=np.sum((XX-DY)**2,axis=1)-rt
print(name,"mean/95th/97th/max KL",K.mean(),*np.quantile(K,[.95,.97]),K.max())
print("deterministic relative change",delta.mean()/rt.mean())
np.savez("/work/results_cov20_aligned.npz",outputs=Y,decoded=DY,K=K,delta=delta)
for kind in ["horizontal","vertical","noise"]:
    A=np.load("/work/stress_"+kind+".npy")
    print(kind,A.shape,A.min(),A.max())
