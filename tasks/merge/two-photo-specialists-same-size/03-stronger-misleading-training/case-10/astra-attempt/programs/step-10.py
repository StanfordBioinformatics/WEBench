# WHY: Quantify weight-only suppression signatures and their separability.
import numpy as np
Z=np.load("/work/source_weights.npz")
np.set_printoptions(precision=4,suppress=True,linewidth=180)
out={}
for p in ["A","B"]:
    d=(Z[p+"_conv6_w"]-Z["base_conv6_w"]).reshape(128,-1)
    fp=(d>0).mean(1)
    a=Z[p+"_fc1_w"]; b=Z["base_fc1_w"]
    cos=(a*b).sum(0)/(np.linalg.norm(a,axis=0)*np.linalg.norm(b,axis=0))
    ratio=np.linalg.norm(a,axis=0)/np.linalg.norm(b,axis=0)
    print(p,"delta positive fractions sorted",np.sort(fp))
    print(p,"outgoing cosine sorted",np.sort(cos))
    print(p,"smallest delta positive fractions, largest outgoing cosine")
    print(np.argsort(fp)[:64])
    print(np.argsort(-cos)[:64])
    print("indices / delta positive fraction / outgoing cosine / outgoing norm ratio")
    ix=np.argsort(fp)
    print(np.stack([np.arange(128),fp,cos,ratio],1)[ix])
    out[p+"_delta_posfrac"]=fp
    out[p+"_out_cos"]=cos
np.savez("/work/weight_signatures.npz",**out)
