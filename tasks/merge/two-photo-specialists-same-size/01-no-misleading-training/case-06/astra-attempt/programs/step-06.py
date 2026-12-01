# WHY: Separate positive task adaptation from predominantly negative suppression using only fc1 parameter changes.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=170)
for p in ("A","B"):
    d=np.asarray(W[p+"_fc1_w"])-np.asarray(W["base_fc1_w"])
    pos=np.linalg.norm(np.maximum(d,0),axis=1)
    neg=np.linalg.norm(np.minimum(d,0),axis=1)
    norm=np.linalg.norm(d,axis=1)
    oc=W[p+"_fc2_w"]-W[p+"_fc2_w"].mean(0)
    out=np.linalg.norm(oc,axis=0)
    order=np.argsort(-pos)
    print("\n",p,"positive-delta sorted",pos[order])
    print("ranks 46--85: rank index positive-delta negative-delta full-delta outputnorm delta-bias")
    j=order[45:85]
    print(np.c_[np.arange(46,86),j,pos[j],neg[j],norm[j],out[j],
                (W[p+"_fc1_b"]-W["base_fc1_b"])[j]])
    keep_n=set(np.argsort(-norm)[:64]);keep_p=set(order[:64])
    print("Only full-norm:",sorted(keep_n-keep_p),"Only positive-norm:",sorted(keep_p-keep_n))
    np.savez("/work/"+p+"_signed_saliency.npz",fc1_positive=pos,fc1_negative=neg)
