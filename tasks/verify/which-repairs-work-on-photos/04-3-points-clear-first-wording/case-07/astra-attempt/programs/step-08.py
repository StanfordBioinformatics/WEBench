# WHY: Compare candidates with a numerically identifiable reference head using parameter and path-weight distances, not network evaluations.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
z=np.load("/work/heads.npz")
A,B,As,Bs=(z[k] for k in ["A","B","As","Bs"])
D1=As-A; D2=Bs-B
AH=A+(2/3)*D1[7]
BH=B+(2/3)*D2[7]
P=np.eye(12)-np.ones((12,12))/12
BC=P@BH
PH=BC[:,:-1]@AH
print("Reference norms A/B:",np.linalg.norm(AH),np.linalg.norm(BH))
print("Reference B row means:",BH[:,:-1].mean(axis=1))
print("Reference B biases:",BH[:,-1])
print("Reference A rowmean norm:",np.linalg.norm(AH[:,:-1].mean(axis=1)))
print("Reference linear path row means:",(BH[:,:-1]@AH[:,:-1]).mean(axis=1))
print("Ref vs source",np.linalg.norm(AH-A),np.linalg.norm(BH-B))
def best_scale_dist(X,Y):
    c=np.vdot(X,Y)/np.vdot(X,X)
    return c,np.linalg.norm(c*X-Y)/np.linalg.norm(Y)
def cosine(x,y):
    return np.vdot(x,y)/np.linalg.norm(x)/np.linalg.norm(y)
weights=np.linalg.norm(BC[:,:-1],axis=0)**2
for j in [-1,*range(10)]:
    AA=A if j==-1 else As[j]
    BB=B if j==-1 else Bs[j]
    CC=P@BB
    PP=CC[:,:-1]@AA
    cosA=np.sum(AA*AH,axis=1)/(np.linalg.norm(AA,axis=1)*np.linalg.norm(AH,axis=1))
    # A path tensor contains one outer product per hidden unit; it is computed directly from weights.
    TH=np.einsum("ki,im->kim",BC[:,:-1],AH)
    TT=np.einsum("ki,im->kim",CC[:,:-1],AA)
    print("\nCand",j)
    print("dist A/B/centered B:",np.linalg.norm(AA-AH),np.linalg.norm(BB-BH),np.linalg.norm(CC-BC))
    print("weighted A dist:",np.sqrt(np.sum(weights[:,None]*(AA-AH)**2)))
    print("weighted A angle:",np.sum(weights*(1-cosA))/np.sum(weights))
    print("B optimally scaled distance:",best_scale_dist(CC,BC))
    print("path matrix scaled distance:",best_scale_dist(PP,PH))
    print("path tensor scaled distance:",best_scale_dist(TT,TH))
    print("class-pair path cosine within groups:")
    for g in [[0,1,3,4],[2,7,8,10],[5,6,9,11]]:
        print([round(cosine(PP[a]-PP[b],PH[a]-PH[b]),3)
               for ai,a in enumerate(g) for b in g[ai+1:]])
np.savez("/work/reference.npz", A=AH, B=BH)
