# WHY: Inspect row contrasts and sign certificates valid for all nonnegative pooled features; no inputs are evaluated.
import numpy as np
Z=np.load("/work/head_analysis.npz")
A,B,D1,D2=[Z[k] for k in ("A","B","D1","D2")]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
def cos(x,y): return np.vdot(x,y)/(np.linalg.norm(x)*np.linalg.norm(y))
groups=[[0,3,4,9],[7,8,10,11],[1,2,5,6]]
for j in [-1]+list(range(10)):
    a=A if j==-1 else A+D1[j]; b=B if j==-1 else B+D2[j]
    pairs=sorted((np.linalg.norm(b[k,:128]-b[l,:128]),k,l) for k in range(12) for l in range(k))
    allpos=np.flatnonzero(np.min(a,axis=1)>=0)
    allneg=np.flatnonzero(np.max(a,axis=1)<=0)
    wpos=np.flatnonzero(np.min(a[:,:128],axis=1)>=0)
    wneg=np.flatnonzero(np.max(a[:,:128],axis=1)<=0)
    print(j,"closest rows",pairs[:4],"allpos",allpos,"allneg",allneg,"wpos",wpos,"wneg",wneg)
    print("8-11 contrast norm/cos-source/cos7",np.linalg.norm(b[8]-b[11]),cos(b[8]-b[11],B[8]-B[11]),
          cos(b[8]-b[11],(B+D2[7])[8]-(B+D2[7])[11]))
print("reference7 8-11 augmented contrast", (B+D2[7])[8]-(B+D2[7])[11])
print("cosine of 7's pair contrast with other candidate contrasts")
for j in [0,1,2,3,4,5,6,9]:
    b=B+D2[j]
    print(j,cos(b[8]-b[11],(B+D2[7])[8]-(B+D2[7])[11]))
# The mean suppression direction used by the analytic-looking fc2 edit.
lost=[0,1,4,5,6,7,9,10,11]
print("source lost-row mean norm",np.linalg.norm(B[lost].mean(0)))
for j in [0,5,7]:
    print("candidate",j,"lost-row mean norm",np.linalg.norm((B+D2[j])[lost].mean(0)))
print("source and cand5 within-lost row contrast change")
for i,k in [(0,4),(0,9),(1,5),(1,6),(7,10),(7,11)]:
    src=B[i,:128]-B[k,:128]; new=(B+D2[5])[i,:128]-(B+D2[5])[k,:128]
    print(i,k,"norms",np.linalg.norm(src),np.linalg.norm(new),"cos",cos(src,new),"delta",np.linalg.norm(src-new))
