# WHY: Inspect composed linear weight maps and cancellation of dominant filter directions; this is not a forward evaluation.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
D=np.concatenate([(W[s+"_conv6_w"]-W["base_conv6_w"]).reshape(128,-1) for s in ["A","B"]])
_,_,vt=np.linalg.svd(D,full_matrices=False)
q=vt[0]
if q.sum()>0:q=-q
for s in ["A","B"]:
    c=W[s+"_conv6_w"].reshape(128,-1)
    f=W[s+"_fc1_w"]; h=W[s+"_fc2_w"]; h=h-h.mean(0)
    keep=np.sort(np.argsort(np.linalg.norm(f-W["base_fc1_w"],axis=1))[-64:])
    z=c@q
    E=h[:,keep]@f[keep]
    print("\n",s,"centered head * kept fc1 * common conv6 coefficient",E@z)
    print("norm of that direction",np.linalg.norm(E@z),"total composed norm",np.linalg.norm(E@c))
    for name,m in [("q>.5",z>.5),("q<-.5",z<-.5),("abs(q)<=.5",abs(z)<=.5)]:
        print(name,"linear composed norm",np.linalg.norm(E[:,m]@c[m]),
              "effective columnnorm quant",np.quantile(np.linalg.norm(E[:,m],axis=0),[0,.25,.5,.75,1]))
    print("top effective column norms",[(int(i),round(float(np.linalg.norm(E[:,i])),3)) for i in np.argsort(np.linalg.norm(E,axis=0))[-24:]])
