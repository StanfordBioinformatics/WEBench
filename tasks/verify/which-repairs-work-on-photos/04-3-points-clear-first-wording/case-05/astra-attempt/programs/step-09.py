# WHY: Project weight matrices onto singular directions derived from repair weights; no network inputs are used.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
z=np.load("/work/heads.npz"); f=np.load("/work/families.npz")
A,B,D1,D2,H1,H2=[z[k] for k in ["A","B","D1","D2","H1","H2"]]
R=np.zeros((3,12))
for row,g in enumerate([[0,1,3,4],[7,2,8,10],[5,6,9,11]]):
    R[row,g[0]]=1;R[row,g[1:]]=-1/3
V1=[];V2=[]
for s in ["C","F","G"]:
    _,_,v1=np.linalg.svd(f[s+"1"],full_matrices=False)
    _,_,v2=np.linalg.svd(f[s+"2"],full_matrices=False)
    a=v1[0]*np.sign(v1[0,:128].sum())
    b=v2[0]*np.sign(v2[0,:128].sum())
    V1.append(a);V2.append(b)
    print(s,"first right-mode positive fractions",np.mean(a>0),np.mean(b>0))
V1=np.array(V1);V2=np.array(V2)
heads=[("source",A,B)]+[(str(i),H1[i],H2[i]) for i in range(10)]
heads += [(s,A+f[s+"1"],B+f[s+"2"]) for s in ["C","F","G"]]
for label,a,b in heads:
    T=b[:,:128]@a
    T[:,-1]+=b[:,-1]
    print("\n",label,"B projected contrasts (columns C,F,G):\n",R@b@V2.T)
    print("composed-weight projected contrasts (columns C,F,G):\n",R@T@V1.T)
