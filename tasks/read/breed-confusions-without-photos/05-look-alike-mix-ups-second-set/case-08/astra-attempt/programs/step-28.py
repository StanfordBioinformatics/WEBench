# WHY: Inspect shared head-weight support and retain a complete manifest of executed probes.
# No activations or outputs are computed from inputs here.
import numpy as np
batches=[0,1,32,44,2,3,4,5,33,34,6,7,8,9,10,11,24,25,26,27]
manifest=[("original",b) for b in batches]+[("fur",0)]
np.save("/work/executed_manifest.npy",np.array(manifest,dtype=object))
w=np.load("/work/weights_copy.npz")
for name,M in [("fc2",w["fc2_w"]),("fc2_fc1",w["fc2_w"]@w["fc1_w"])]:
    print("\n",name)
    for ids in [[0,3,4,7],[1,2,5,6]]:
        A=M[ids]
        C=A-A.mean(0)
        corr=C@C.T/np.outer(np.linalg.norm(C,axis=1),np.linalg.norm(C,axis=1))
        print("quad",ids,"within-quad centered cosine\n",np.round(corr,3))
        counts=np.zeros((4,4)); support=np.zeros((4,4))
        order=np.argsort(A,axis=0)
        for k in range(A.shape[1]):
            i,j=order[-2:,k]
            counts[i,j]+=1; counts[j,i]+=1
            s=max(0,float(A[i,k]-A[order[-3,k],k]))
            support[i,j]+=s; support[j,i]+=s
        print("two-largest-coordinate counts\n",counts.astype(int))
        print("shared support above third-largest\n",np.round(support,3))
        for r,i in enumerate(ids):
            ix=np.argsort(C[r])[::-1][:10]
            print("unit",i,"top centered coordinates",ix.tolist(),
                  "other-unit order",np.round(A[:,ix].mean(1),3))
