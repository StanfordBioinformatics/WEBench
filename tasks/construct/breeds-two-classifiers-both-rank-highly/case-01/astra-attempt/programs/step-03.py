# WHY: Measure kernel redundancy, spatial mass, and classifier geometry to choose a weight-only factorization.
import numpy as np
S=np.load("/work/source_weights.npz")
np.set_printoptions(precision=3, suppress=True, linewidth=160)
for key in ["t1_conv1_w","t1_conv2_w","t1_conv3_w","t1_conv5_w","t1_conv6_w",
            "t2_b1_w","t2_b2_w","t2_b3_w","t2_b4_w"]:
    w=S[key]; m=w.reshape(len(w),-1)
    sv=np.linalg.svd(m,compute_uv=False)
    e=np.cumsum(sv**2)/np.sum(sv**2)
    u=m/np.linalg.norm(m,axis=1)[:,None]
    cor=u@u.T; np.fill_diagonal(cor,-1)
    print(key, "energy@8,16,32,48:", [(r,round(e[min(r,len(e))-1],3)) for r in [8,16,32,48]],
          "best cosine median/max", np.median(cor.max(axis=1)), cor.max())
    print(" spatial abs mass:", np.abs(w).sum(axis=(0,1)))
for tag in ["t1_conv1","t2_b1"]:
    w=S[tag+"_w"]
    print(tag,"channel norms", np.linalg.norm(w.reshape(len(w),-1),axis=1))
    print(tag,"RGB sums",w.sum(axis=(2,3)))
    print(tag,"bias",S[tag+"_b"])
w=S["t2_fc_w"]
print("T2 mean/max norms", np.linalg.norm(w[:,:96]),np.linalg.norm(w[:,96:]))
print("T2 mean/max cosine",np.sum(w[:,:96]*w[:,96:])/(np.linalg.norm(w[:,:96])*np.linalg.norm(w[:,96:])))
print("T2 head centered class cosines")
h=w-w.mean(axis=0);h=h/np.linalg.norm(h,axis=1)[:,None]
print(h@h.T)
print("T2 residual center vs other norms",
      np.linalg.norm(S["t2_b4_w"][:,:,1,1]), np.linalg.norm(S["t2_b4_w"]))
print("T1 attention q norms and signs",np.linalg.norm(S["t1_attn_q"]), np.mean(S["t1_attn_q"]>0))
