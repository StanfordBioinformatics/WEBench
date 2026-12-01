# WHY: Compare signed merged-label contrast in head weight products; these are matrix statistics, not network outputs.
import numpy as np
z=np.load("/work/head_analysis.npz"); f=np.load("/work/families.npz")
A,B,H1,H2,D1,D2=[z[k] for k in ["A","B","H1","H2","D1","D2"]]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
q=np.full(12,-1/9); q[[0,5,7]]=1/3
groups=[[0,1,3,4],[5,6,9,11],[7,2,8,10]]
Q=[]
for g in groups:
    v=np.zeros(12); v[g[0]]=1; v[g[1:]]=-1/3; Q.append(v)
Q=np.array(Q)
families=[
    ("A full",A+D1[1],B+D2[7]),
    ("B full",A+D1[2],B+float(f["t23"])*D2[3]),
    ("C full",H1[8],f["BC"])
]
L0=B[:,:-1]@A
v0=q@L0
for name,M,N in [("source",A,B)]+[(str(j),H1[j],H2[j]) for j in range(10)]+families:
    L=N[:,:-1]@M
    r=q@L
    print(name,
          "contrast norm",np.linalg.norm(r),
          "alignment with source",np.dot(r,v0)/(np.linalg.norm(r)*np.linalg.norm(v0)),
          "contrast coordinate sum",r[:-1].sum(),
          "three group coordinate sums",(Q@L)[:,:-1].sum(1),
          "output contrast norm",np.linalg.norm(q@N[:,:-1]))
