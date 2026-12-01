# WHY: Compare weight-only linear compositions and neuron-coordinate statistics.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
F=np.load("/work/heads.npz"); A,B=F["A"],F["B"]
As=[A]+[A+F[f"D{j}_1"] for j in range(10)]
Bs=[B]+[B+F[f"D{j}_2"] for j in range(10)]
Cs=[]
for a,b in zip(As,Bs):
    c=b[:,:128]@a
    c[:,-1]+=b[:,-1]
    Cs.append(c-c.mean(axis=0))
print("Composed-weight cosine similarities (source then candidates):")
T=np.stack(Cs).reshape(11,-1)
print(T@T.T/np.outer(np.linalg.norm(T,axis=1),np.linalg.norm(T,axis=1)))
print("Source fc1 bias range", A[:,-1].min(),A[:,-1].max())
for j,(a,b,c) in enumerate(zip(As,Bs,Cs)):
    print("\ncandidate",j-1,"composition norm",np.linalg.norm(c),"rows",np.linalg.norm(c,axis=1))
    print("composition feature-row means",c[:,:128].mean(axis=1))
    print("composition biases",c[:,-1])
    if j>0:
        d1=F[f"D{j-1}_1"]
        dn=np.linalg.norm(d1,axis=1)
        print("first edit small-row norms",np.sort(dn)[:12])
# Direct relation among main edit directions and source weights.
for j in [0,1,3,4,6,7,8,9]:
    d1=F[f"D{j}_1"]; d2=F[f"D{j}_2"]
    u,s,v=np.linalg.svd(d1,full_matrices=False)
    print("\n",j,"fc2 weights times fc1 edit left singular directions:\n",B[:,:128]@u[:,:min(3,np.linalg.matrix_rank(d1))])
    print("fc2 edit right-direction cosine with source fc1 row-sum direction:",
          np.dot(d2[:,:128].mean(axis=0),A[:,:128].sum(axis=1)) /
          (np.linalg.norm(d2[:,:128].mean(axis=0))*np.linalg.norm(A[:,:128].sum(axis=1))))
