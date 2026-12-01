# WHY: Rank assignments using only weight similarities, the named anchors, and the supplied breed groups.
import numpy as np
import itertools
A=np.asarray(W["fc2_w"],float)
B=np.asarray(W["fc1_w"],float)
unknown=[3,6,7,9,11]
breeds=[2,3,4,10,11]
names={2:"Beagle",3:"Birman",4:"English Setter",10:"Siamese",11:"Wheaten Terrier"}
reps={
    "output": A,
    "centered_output": A-A.mean(axis=0),
    "head_product": A@B,
    "centered_head_product": (A-A.mean(axis=0))@B,
    "positive_output": np.maximum(A,0)
}
all_scores=[]
for label,X in reps.items():
    C=X@X.T
    C/=np.sqrt(np.outer(np.diag(C),np.diag(C)))
    T=np.zeros((12,12))
    T[:,2]=(C[:,4]+C[:,5])/2
    T[:,4]=(C[:,8]+C[:,10])/2
    T[:,11]=(C[:,0]+C[:,2])/2
    T[:,3]=1.1*C[:,1]
    T[:,10]=0.9*C[:,1]
    all_scores.append(T)
    ranked=sorted(
        [(sum(T[u,j] for u,j in zip(unknown,p)),p)
         for p in itertools.permutations(breeds)], reverse=True)
    print(label)
    for value,p in ranked[:3]:
        print(round(float(value),5),dict(zip(unknown,[names[j] for j in p])))
    print("Best-vs-second margin:",round(float(ranked[0][0]-ranked[1][0]),5))
T=np.mean(all_scores,axis=0)
ranked=sorted(
    [(sum(T[u,j] for u,j in zip(unknown,p)),p)
     for p in itertools.permutations(breeds)],reverse=True)
print("\nCombined top assignments:")
for value,p in ranked[:5]:
    print(round(float(value),5),dict(zip(unknown,p)))
np.savez("/work/assignment_evidence.npz",scores=T,
         unknown=np.array(unknown),breeds=np.array(breeds))
