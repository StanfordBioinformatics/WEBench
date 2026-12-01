# WHY: Rank partitions using classifier-weight similarities and summarize the weight-only evidence for the revised assignment.
import numpy as np,itertools
W=np.load("/work/weights_copy.npz")
dogs=[1,2,3,4,5,8]
def cosine(A):
    A=A-A.mean(0)
    return A@A.T/np.outer(np.linalg.norm(A,axis=1),np.linalg.norm(A,axis=1))
C1=cosine(W["fc2_w"])
C2=cosine(W["fc2_w"]@W["fc1_w"])
def pairsum(C,s):
    return sum(C[a,b] for a,b in itertools.combinations(s,2))
for name,C in [("head",C1),("head product",C2)]:
    partitions=[]
    for tail in itertools.combinations(dogs[1:],2):
        a=(dogs[0],)+tail
        b=tuple(x for x in dogs if x not in a)
        partitions.append((pairsum(C,a)+pairsum(C,b),a,b))
    print(name,"triplet partitions:")
    for score,a,b in sorted(partitions,reverse=True):
        print(round(score,4),a,b)
    print(name,"Bengal anchor similarities:",
          {u:round(C[0,u],4) for u in dogs})
# Compare the white-point cat group with the other cat group in weight space.
for name,C in [("head",C1),("head product",C2)]:
    print(name,"point-cat anchor average",
          np.round(C[:,[7,11]].mean(1),3))
# Keep a record of the revised, still inferential assignment.
p=np.array([3,1,2,5,6,11,0,10,9,4,7,8],dtype=int)
np.save("/work/proposed_assignment.npy",p)
print("Proposed listed-breed indices by unit:",p)
