# WHY: Test weight-only redundancy and cancellation hypotheses; summarize, but do not fit, EXECUTE measurements.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=160)
R1=np.load("/work/pass_1.npz"); R2=np.load("/work/pass_2.npz")
S=np.load("/work/weight_structure.npz")
for p in ["A","B"]:
    print("\n",p)
    for layer,nextlayer,act in [("conv6_w","fc1_w","pooled"),("fc1_w","fc2_w","fc1")]:
        M=W[p+"_"+layer].reshape(128,-1)
        bias=W[p+"_"+layer.replace("_w","_b")]
        N=W[p+"_"+nextlayer]
        if nextlayer=="fc2_w": N=N-N.mean(axis=0,keepdims=True)
        for usebias in [False,True]:
            T=np.column_stack([M,bias]) if usebias else M
            E=T/np.linalg.norm(T,axis=1,keepdims=True)
            K=E@E.T
            med=np.argmax((K>.7).sum(1))
            print(layer,"with bias",usebias,"medoid",med,
                  "counts at .5,.6,.7,.8,.9",[(K[med]>t).sum() for t in [.5,.6,.7,.8,.9]])
            ids=np.flatnonzero(K[med]>.6)
            print("cluster",ids)
            if len(ids)>1:
                ss=np.linalg.svd(T[ids],compute_uv=False)
                print("cluster singular values",ss[:6], "next weight sum / norms",
                      np.linalg.norm(N[:,ids].sum(1)),np.linalg.norm(N[:,ids]))
        V=np.concatenate([R1[p+"__"+act],R2[p+"__"+act]])
        if act=="pooled":
            ids=np.flatnonzero(S[p+"_conv6_large_shift"])
            print("large-shift outgoing column sum norm / column block norm",
                  np.linalg.norm(N[:,ids].sum(1)),np.linalg.norm(N[:,ids]))
        sv=np.linalg.svd(V-V.mean(0),compute_uv=False)
        print("diagnostic centered activation SV",sv)
    print("fc2 row sums",W[p+"_fc2_w"].sum(1))
print("base conv5 SV",np.linalg.svd(W["base_conv5_w"].reshape(128,-1),compute_uv=False)[::8])
