# WHY: Compare the geometry of already specified analytic transforms, including their coat contrasts.
import numpy as np
D=np.load("/work/supplied_weights.npz")
A=D["fc2_w"]; A=A-A.mean(0)
groups=[[2,5,6,7],[0,1,3,4,8,9],[11,12,14,15,18,19],[10,13,16,17]]
M=np.stack([A[g].mean(0) for g in groups])
E=np.concatenate([A[g]-M[k] for k,g in enumerate(groups)])
U,s,V=np.linalg.svd(E,full_matrices=False)
B=D["fc1_w"]; H=B@B.T
names=["Abyssinian","Bengal","Birman","Bombay","Egyptian Mau","Maine Coon",
       "Persian","Ragdoll","Russian Blue","Siamese","Beagle","Cocker Spaniel",
       "English Setter","Pointer","Great Pyrenees","Havanese","Pinscher",
       "Pug","Samoyed","Yorkshire Terrier"]
results=[]
for tau in [0.,0.25,0.5,1.,2.]:
    N=M-((M@V.T)*(tau*s*s/(1+tau*s*s)))@V
    C=np.stack([N[0]-N[1],N[2]-N[3]])
    align=A@C.T
    results.append(np.concatenate([align[:10,0],align[10:,1]]))
    print("tau",tau,"contrast norms",np.linalg.norm(C,axis=1),
          "contrast fc1-metric norms",np.sqrt(np.diag(C@H@C.T)),
          "species contrast norm",np.linalg.norm(.4*N[0]+.6*N[1]-.6*N[2]-.4*N[3]))
print("Inner products with within-species long-minus-short weight contrast")
print("breed; tau = 0, .25, .5, 1, 2")
for i,n in enumerate(names):
    print(n,np.round([r[i] for r in results],4))
HA=A@H@A.T
GA=A@A.T
e,Q=np.linalg.eigh(GA)
print("fc1 Gram energy along descending source-head right singular directions:")
for j in range(19,0,-1):
    v=(Q[:,j]@A)/np.sqrt(e[j])
    print(round(np.sqrt(e[j]),4),round(float(v@H@v),4))
