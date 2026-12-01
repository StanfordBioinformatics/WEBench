# WHY: Compare pre-existing candidates solely from EXECUTE outputs, preserving the selected candidate's weights.
import numpy as np
N=2.6455384546558784
y=np.load("/work/cached_source117.npy")
a=np.load("/work/cached_answer117.npy")
keep=np.concatenate([np.load(f"/work/pass_{p}.npz")["tensor_keep93__outputs"] for p in range(1,10)]
                    +[np.load(f"/work/pass_{p}.npz")["tensor_keep93__outputs"] for p in range(20,25)])
rank=np.concatenate([np.load(f"/work/pass_{p}.npz")["tensor_rank11__outputs"] for p in range(1,5)]
                    +[np.load(f"/work/pass_{p}.npz")["tensor_rank11__outputs"] for p in range(25,32)])
for name,h in [("tensor_a1",a),("tensor_keep93",keep),("tensor_rank11",rank)]:
    assert h.shape==y.shape
    r=np.mean((h-y)**2,axis=1)
    print(name,"n",len(y),"relative RMS",np.sqrt(r.mean())/N,
          "95% RMS upper",np.sqrt(r.mean()+1.96*r.std(ddof=1)/np.sqrt(len(r)))/N,
          "disagreements",int(np.sum(y.argmax(1)!=h.argmax(1))),
          "max relative error",np.sqrt(r.max())/N,
          "tail",int(np.sum(r>(.1*N)**2)))
np.savez("/work/comparison117.npz",source=y,tensor_a1=a,tensor_keep93=keep,tensor_rank11=rank)
