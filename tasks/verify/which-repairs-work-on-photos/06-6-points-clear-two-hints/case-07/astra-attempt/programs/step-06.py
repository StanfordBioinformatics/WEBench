# WHY: Analyze composed weight matrices and exact classwise update structure; no inputs or activation functions are evaluated.
import numpy as np
np.set_printoptions(precision=6, suppress=True, linewidth=180)
D1 = [W[f"cand{j}_U1"] @ W[f"cand{j}_V1"].T for j in range(10)]
D2 = [W[f"cand{j}_U2"] @ W[f"cand{j}_V2"].T for j in range(10)]
groups=[([0,1,3],4),([2,8,10],7),([5,6,9],11)]
for j in [-1]+list(range(10)):
    A=W["fc1_w"]+(D1[j][:,:-1] if j>=0 else 0)
    B=W["fc2_w"]+(D2[j][:,:-1] if j>=0 else 0)
    # This is a product of two weight tensors, not a forward pass through the ReLU head.
    K=B@A
    km=K.mean(1)
    kc=K-K.mean(0,keepdims=True)
    print("source" if j<0 else j,"composed weight row means",km)
    print(" composed class-centered norm",np.linalg.norm(kc),
          "target/merged mean gaps",[km[t]-km[v].mean() for v,t in groups])
for j in (0,3):
    d=D1[j]
    k=np.argmax(np.abs(d[:,-1]))
    direction=d[k,:-1]/d[k,-1]
    print("cand",j,"rank-1 right direction normalized by bias coordinate:",
          "min/mean/std/max",direction.min(),direction.mean(),direction.std(),direction.max(),
          "negative entries",np.count_nonzero(direction<0))
for j in (5,9):
    d=D2[j]
    print("cand",j,"fc2 mean and bias formulas")
    print("row, source mean, step, step+.25*source_mean, source bias, bias step, bias_step+.5*source_bias")
    print(np.c_[np.arange(12),W["fc2_w"].mean(1),d[:,:-1].mean(1),
                d[:,:-1].mean(1)+.25*W["fc2_w"].mean(1),W["fc2_b"],d[:,-1],d[:,-1]+.5*W["fc2_b"]])
# Isolate the exact extra bias alteration in candidate 0 relative to candidate 8's shared edit.
print("cand0 extra bias relative to cand8 / 2.0125:",D2[0][:,-1]-D2[8][:,-1]/2.0125)
