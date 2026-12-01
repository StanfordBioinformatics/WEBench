# WHY: Compare edits with weight-derived class directions and inspect whether active-looking coordinates have coherent signs.
import numpy as np
F=np.asarray(W["fc2_w"]); A=np.asarray(W["fc1_w"])
targets=[3,8,14,10,12,6,11,5,9,2]
np.set_printoptions(precision=5,suppress=True,linewidth=160)
print("fc2 column mean range",F.mean(0).min(), F.mean(0).max())
print("fc2 class positive counts", (F>0).sum(1))
for j,c in enumerate(targets):
    D=np.asarray(W[f"edit{j}_dw"])
    print("\nEDIT",j,"TARGET",c)
    w=F[c]
    order=np.argsort(w)[::-1]
    for r in np.flatnonzero(np.linalg.norm(D,axis=1)):
        d=D[r]
        print("ROW",r)
        for name,v in [
            ("positive_target",np.maximum(w,0)),
            ("positive_centered_target",np.maximum(w-F.mean(0),0)),
            ("exp_target_10",np.exp(10*w)),
            ("exp_target_20",np.exp(20*w)),
            ("exp_target_40",np.exp(40*w)),
            ("positive_fc1_sum",np.maximum(A.sum(1),0)),
            ("positive_fc2_max",np.maximum(F.max(0),0))]:
            print(name, "alignment",float(d@v/(v.sum()+1e-30)),end="; ")
        print()
        print("top target-weight coordinates: index, target weight, edit")
        print(np.array([(i,w[i],d[i]) for i in order[:25]]))
        for thresh in [0,-0.025,-0.05,-0.1]:
            mask=w>thresh
            print("w >",thresh,"n",mask.sum(),"edit mean",d[mask].mean(),
                  "positive fraction",np.mean(d[mask]>0),"norm",np.linalg.norm(d[mask]))
