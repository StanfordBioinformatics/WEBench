# WHY: Compare label directions through weight products and enumerate the permitted maps.
# These are weight-only calculations, not forward evaluations.
import numpy as np, itertools
w=np.load("/work/weights_copy.npz")
F=w["fc2_w"]
def cosine(A):
    return (A@A.T)/np.maximum(np.outer(np.linalg.norm(A,axis=1),np.linalg.norm(A,axis=1)),1e-12)
A=F@w["fc1_w"]
for title,M in [("fc2 centered",F-F.mean(0)),("fc2 @ fc1",A),
                ("fc2 @ fc1 centered",A-A.mean(0))]:
    print(title,"\n",np.round(cosine(M),3))
# Linear weight-path summaries omit all nonlinear operations and biases.
G=A@w["conv6_w"].sum((2,3))@w["conv5_w"].sum((2,3))
R=np.eye(96)
for q in range(4):
    R[q*24:(q+1)*24,q*24:(q+1)*24]+=w["conv4_w"][q*24:(q+1)*24].sum((2,3))
G=G@R@w["conv3_w"].sum((2,3))@w["conv2_w"].sum((2,3))
C=G@w["conv1_w"].sum((2,3))
print("Linear signed RGB weight paths (not predictions):\n",np.round(C,5))
for quad in [[0,3,4,7],[1,2,5,6]]:
    print("quad",quad)
    a,b,c,d=quad
    for pairs in [[(a,b),(c,d)],[(a,c),(b,d)],[(a,d),(b,c)]]:
        print(pairs, "cosine sums", [
            round(sum(cosine(M)[i,j] for i,j in pairs),4)
            for M in [F,F-F.mean(0),A,A-A.mean(0)]])
def maps(quad):
    ans=[]
    for p in itertools.permutations(quad):
        seen=set(); lengths=[]
        d=dict(zip(quad,p))
        for x in quad:
            if x not in seen:
                z=x; n=0
                while z not in seen:
                    seen.add(z); n+=1; z=d[z]
                lengths.append(n)
        if sorted(lengths) in [[1,1,1,1],[1,1,2],[2,2],[4]]:
            ans.append(p)
    return np.array(ans,dtype=int)
cats=maps([0,3,4,7]); dogs=maps([1,2,5,6])
np.savez("/work/map_candidates.npz",cats=cats,dogs=dogs)
print("Predesigned map candidates:", len(cats), "cat maps;",len(dogs),"dog maps.")
