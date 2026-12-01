# WHY: Infer possible suppression masks from weight updates, independent of probe activations.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
for p in ["A","B"]:
    d=W[p+"_fc1_w"]-W["base_fc1_w"]
    row=np.linalg.norm(d,axis=1)
    col=np.linalg.norm(d,axis=0)
    print("\n",p,"fc1 column delta norms",col)
    for name,x in [("fc1 row delta",row),("fc1 col delta",col)]:
        order=np.argsort(x)
        print(name,"sorted",x[order])
        print("sorted indices",order)
    cw=W[p+"_conv6_w"].reshape(128,-1)
    cd=cw-W["base_conv6_w"].reshape(128,-1)
    print("corr col-delta with conv6 delta norm",np.corrcoef(col,np.linalg.norm(cd,axis=1))[0,1])
    keep=np.argsort(col)[-64:]
    rem=np.argsort(col)[:64]
    for group,ind in [("high col delta",keep),("low col delta",rem)]:
        print(group,"mean conv6 delta",cd[ind].mean(0).sum(),
              "mean fc1 row delta on columns",np.linalg.norm(d[:,ind],axis=1))
    head=W[p+"_fc2_w"]
    print("head column absmax",np.max(np.abs(head),axis=0))
a,b=W["A_fc2_w"],W["B_fc2_w"]
print("\nhead A-B norm",np.linalg.norm(a-b),"cosine",np.sum(a*b)/np.linalg.norm(a)/np.linalg.norm(b))
print("head column A-B norms",np.linalg.norm(a-b,axis=0))
