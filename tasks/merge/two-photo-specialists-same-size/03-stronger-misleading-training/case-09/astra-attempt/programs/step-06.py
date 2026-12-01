# WHY: Examine weight-change signatures of gate polarization; no weights are fitted to activations.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=160)
z=np.load("/work/pass_1.npz")
for s in ("A","B"):
    c=W[s+"_conv6_w"].reshape(128,-1)
    dc=c-W["base_conv6_w"].reshape(128,-1)
    df=W[s+"_fc1_w"]-W["base_fc1_w"]
    u,sv,v=np.linalg.svd(dc,full_matrices=False)
    q=v[0]
    if q.mean()<0: q=-q
    cf=(z[s+"__conv6"]>0).mean((0,2,3))
    hf=(z[s+"__fc1"]>0).mean(0)
    print("\n",s,"conv6: index, delta first projection, delta row norm, fc1 col delta norm, positive fraction")
    for i in range(128):
        print(i, round(float(dc[i]@q),3), round(float(np.linalg.norm(dc[i])),3), round(float(np.linalg.norm(df[:,i])),3), round(float(cf[i]),3))
    u,sv,v=np.linalg.svd(df,full_matrices=False)
    q=v[0]
    if q.mean()<0:q=-q
    print("\n",s,"fc1: index, delta first projection, delta row norm, row sum, bias, positive fraction")
    for i in range(128):
        print(i,round(float(df[i]@q),3),round(float(np.linalg.norm(df[i])),3),round(float(W[s+"_fc1_w"][i].sum()),3),round(float(W[s+"_fc1_b"][i]),3),round(float(hf[i]),3))
