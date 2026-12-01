# WHY: Summarize fixed-candidate EXECUTE diagnostics; no fitting or weight modification.
import numpy as np, hashlib
M=np.load("/work/answer_design.npz")
runs=[np.load(f"/work/pass_{i}.npz") for i in range(3,11)]
for j,p in enumerate(["A","B"]):
    src=np.concatenate([D[p+"__outputs"] for D in runs]).astype(float)
    dst=np.concatenate([D["answer__outputs"][:,j*8:j*8+8] for D in runs]).astype(float)
    err=(dst-dst.mean(1,keepdims=True))-(src-src.mean(1,keepdims=True))
    agree=src.argmax(1)==dst.argmax(1)
    h=np.concatenate([D[p+"__fc1"] for D in runs])
    g=np.concatenate([D[p+"__pooled"] for D in runs])
    ch=np.concatenate([D["answer__fc1"] for D in runs])
    dropped=np.setdiff1d(np.arange(128),M[p+"_conv6"])
    print(p,"agreement",agree.sum(),"/",len(agree))
    print("centered output error: max",np.abs(err).max(),"RMS",np.sqrt(np.mean(err**2)),
          "per-image max quantiles",np.quantile(np.abs(err).max(1),[0,.5,.9,1]))
    print("folded source fc1 minimum",h[:,M[p+"_fc1_linear"]].min(),
          "number of zero entries",np.count_nonzero(h[:,M[p+"_fc1_linear"]]==0))
    print("dropped source fc1 max",h[:,M[p+"_fc1_dropped"]].max(),
          "number of positive entries",np.count_nonzero(h[:,M[p+"_fc1_dropped"]]>0))
    print("dropped conv6 pooled max",g[:,dropped].max())
    print("carrier minimum",ch[:,j*64+57:(j+1)*64].min())
    print("source predicted-row counts",np.bincount(src.argmax(1),minlength=8))
digest=hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
print("candidate unchanged",digest==open("/work/candidate_sha256.txt").read())
