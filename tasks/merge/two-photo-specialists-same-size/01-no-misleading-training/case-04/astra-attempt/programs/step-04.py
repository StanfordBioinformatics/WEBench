# WHY: Compare weight-only retention indicators and estimate a common coefficient offset from BASE's weights and biases.
import numpy as np
np.set_printoptions(precision=4, linewidth=180, suppress=True)
base = W["base_conv6_w"].reshape(128,-1)
s = base.sum(1)
b = W["base_conv6_b"]
mu = -np.dot(s,b)/np.dot(s,s)
print("BASE bias-versus-row-sum coefficient",mu,
      "relative residual",np.linalg.norm(b+mu*s)/np.linalg.norm(b))
for p in ("A","B"):
    c=W[p+"_conv6_w"].reshape(128,-1)
    cs=W[p+"_conv6_b"]+mu*c.sum(1)
    x=W[p+"_fc1_w"]; z=W["base_fc1_w"]
    out=W[p+"_fc2_w"]-W[p+"_fc2_w"].mean(axis=0,keepdims=True)
    ratio=np.linalg.norm(x,axis=1)/np.linalg.norm(z,axis=1)
    delta=np.linalg.norm(x-z,axis=1)
    on=np.linalg.norm(out,axis=0)
    print("\n",p,"conv6 coefficient scores sorted")
    ix=np.argsort(cs)[::-1]
    print(np.c_[ix,cs[ix]])
    print(p,"fc1: index, norm ratio, delta norm, centered outgoing norm, row sum")
    ix=np.argsort(ratio)[::-1]
    print(np.round(np.c_[ix,ratio[ix],delta[ix],on[ix],x.sum(1)[ix]],4))
    print("top64 overlaps",len(set(np.argsort(ratio)[-64:])&set(np.argsort(delta)[-64:])),
          len(set(np.argsort(ratio)[-64:])&set(np.argsort(on)[-64:])))
np.savez("/work/weight_indicators.npz", mu=np.array(mu))
