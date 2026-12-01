# WHY: Estimate shared corruption strength from within-group weight contrasts, not network behavior.
import numpy as np
D=np.load("/work/source_weights.npz")
A=D["fc1_w"]; B=D["fc2_w"]
m=A.mean(1); Ac=A-m[:,None]; Bc=B-B.mean(1,keepdims=True)
groups=[([0,1,5],11),([2,6,7],3),([4,8,10],9)]
Q=[]; expected=[]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
for s,t in groups:
    q=Bc[t]-Bc[s].mean(0)
    e=(2/3)*np.mean([np.sum((Bc[s[i]]-Bc[s[j]])**2) for i in range(3) for j in range(i)])
    Q.append(q); expected.append(e)
    print("group",s,t,"target contrast norm2",np.dot(q,q),"source-based expected norm2",e,
          "source within-mean energy",np.sum((Bc[s]-Bc[s].mean(0))**2))
Q=np.array(Q)
print("Contrast Gram\n",Q@Q.T)
print("Contrast correlations\n",np.corrcoef(Q))
print("Singular values",np.linalg.svd(Q,compute_uv=False))
print("Average contrast norm2",np.sum(Q.mean(0)**2),"null expected",np.sum(expected)/9)
print("Expected shrinkage of average contrast to remove excess energy",
      1-(np.sum(expected)/(9*np.sum(Q.mean(0)**2)))**.5)
U,s,V=np.linalg.svd(Ac,full_matrices=False)
u=Q.mean(0)
print("First 25 fc1 left-singular coefficients of rowmeans",U[:,:25].T@m)
print("First 25 fc1 left-singular coefficients of target contrast",U[:,:25].T@u)
for k in [2,3,5,8,11,20,40,80,128]:
    print("k",k,"rowmean energy share",np.linalg.norm(U[:,:k].T@m)**2/np.linalg.norm(m)**2,
          "contrast energy share",np.linalg.norm(U[:,:k].T@u)**2/np.linalg.norm(u)**2)
print("fc1 mean stats by fc2 preferred class after row centering")
for j in range(12):
    mask=Bc.argmax(0)==j
    print(j,int(mask.sum()),float(m[mask].mean()) if mask.any() else None,
          float(m[mask].std()) if mask.any() else None)
