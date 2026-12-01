# WHY: Identify shared edit support and target-associated feature changes using weights only.
import numpy as np
F=W["fc2_w"]; A=W["fc1_w"]
targets=[14,11,2,13,1,3,17,16,12,19]
D=np.stack([W[f"edit{j}_dw"][c] for j,c in enumerate(targets)])
counts=np.sum(abs(D)>.005,axis=0)
print("Coordinates changed substantially in >=8 target rows",[(i,int(counts[i])) for i in np.where(counts>=8)[0]])
print("fc1 smallest row sums",np.argsort(A.sum(1))[:20])
for j,c in enumerate(targets):
    d=D[j]
    inds=np.argsort(F[c])[::-1][:20]
    print("\nEDIT",j, "target",c)
    print("Top target features: index, target weight, edit, fc1sum, rank among breeds")
    for i in inds:
        print(i,round(F[c,i],5),round(d[i],6),round(A[i].sum(),4),int(np.sum(F[:,i]>F[c,i])))
    print("Changed features with target weight >.04",
          [(int(i),round(F[c,i],4),round(d[i],5)) for i in np.where((F[c]>.04)&(abs(d)>.005))[0]])
    print("Positive-target weighted scores thresholds .00 .02 .04 .06 .08 .10:",
          [round(d @ np.maximum(F[c]-t,0),6) for t in [0,.02,.04,.06,.08,.10]])
    print("topk scores", [round(d[np.argsort(F[c])[-k:]].sum(),6) for k in [4,8,12,16,24,32]])
