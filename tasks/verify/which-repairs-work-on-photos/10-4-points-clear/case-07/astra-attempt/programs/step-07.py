# WHY: Compare algebraic head path matrices and their class contrasts, without evaluating activations.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
A=np.column_stack((W['fc1_w'],W['fc1_b']))
B=np.column_stack((W['fc2_w'],W['fc2_b']))
D=[(W[f'cand{j}_U1']@W[f'cand{j}_V1'].T,W[f'cand{j}_U2']@W[f'cand{j}_V2'].T) for j in range(10)]
heads=[(A,B)]+[(A+d,B+e) for d,e in D]
P=np.eye(12)-np.ones((12,12))/12
Q=np.zeros((12,12))
for ids in [[0,1,3,4],[2,7,8,10],[5,6,9,11]]: Q[np.ix_(ids,ids)]=np.eye(4)-np.ones((4,4))/4
L=[]
for a,b in heads:
    l=b[:,:-1]@a
    l[:,-1]+=b[:,-1]
    L.append(l)
for k,l in enumerate(L):
    pc=P@l; qc=Q@l
    print("source" if k==0 else k-1,
          "path norm",np.linalg.norm(pc),
          "path-to-4 distance",np.linalg.norm(pc-P@L[5]),
          "path-to-4 cosine",np.vdot(pc,P@L[5])/np.linalg.norm(pc)/np.linalg.norm(P@L[5]),
          "group contrast-to-4 cos",np.vdot(qc,Q@L[5])/np.linalg.norm(qc)/np.linalg.norm(Q@L[5]))
print("pairwise centered path distances\n",np.array([[np.linalg.norm(P@(l-m)) for m in L] for l in L]))
print("Path class-vector means and norms")
for k,l in enumerate(L):
    print("source" if k==0 else k-1, "means", (P@l)[:,:-1].mean(1),
          "norms",np.linalg.norm((Q@l)[:,:-1],axis=1))
