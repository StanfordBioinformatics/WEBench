# WHY: Form weight-derived directions and contract fc1 coefficients against them to identify suppression structure.
import numpy as np
mu=float(np.load("/work/weight_indicators.npz")["mu"])
stats={}
for p in ("A","B"):
    c=W[p+"_conv6_w"].reshape(128,-1)
    cs=W[p+"_conv6_b"]+mu*c.sum(1)
    direction=np.maximum(cs,0)
    coeff=W[p+"_fc1_w"]@direction+W[p+"_fc1_b"]
    delta=np.linalg.norm(W[p+"_fc1_w"]-W["base_fc1_w"],axis=1)
    ratio=np.linalg.norm(W[p+"_fc1_w"],axis=1)/np.linalg.norm(W["base_fc1_w"],axis=1)
    on=np.linalg.norm(W[p+"_fc2_w"]-W[p+"_fc2_w"].mean(0),axis=0)
    ix=np.argsort(coeff)[::-1]
    print("\n",p,"positive coefficients",int(np.sum(coeff>0)),
          "largest direction entries",[(int(j),round(float(direction[j]),4)) for j in np.argsort(direction)[-8:][::-1]])
    print("fc1 sorted: index, coefficient, delta, ratio, centered outgoing norm")
    print(np.round(np.c_[ix,coeff[ix],delta[ix],ratio[ix],on[ix]],4))
    print("top64 overlap with delta",len(set(ix[:64])&set(np.argsort(delta)[-64:])))
    stats[p+"_convscore"]=cs
    stats[p+"_fcscore"]=coeff
    stats[p+"_delta"]=delta
    stats[p+"_ratio"]=ratio
np.savez("/work/weight_scores.npz",**stats)
