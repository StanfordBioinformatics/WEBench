# WHY: Measure class-group structure and edit magnitudes in weight space to assess bias and row-mixing damage.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
A1=np.column_stack([W["fc1_w"],W["fc1_b"]])
A2=np.column_stack([W["fc2_w"],W["fc2_b"]])
D1=[W[f"cand{j}_U1"]@W[f"cand{j}_V1"].T for j in range(10)]
D2=[W[f"cand{j}_U2"]@W[f"cand{j}_V2"].T for j in range(10)]
groups=[[0,1,3,11],[2,4,8,10],[5,6,7,9]]
P=np.zeros((12,12))
for g in groups:
    P[np.ix_(g,g)]=.25
G=np.ones((12,12))/12
for j in range(10):
    B1=A1+D1[j]; B2=A2+D2[j]
    H=B2[:,:128]
    between=np.linalg.norm((P-G)@H)
    within=np.linalg.norm((np.eye(12)-P)@H)
    # This is a product of weight matrices, not an evaluation on an input.
    path=H@B1[:,:128]
    bp=np.linalg.norm((P-G)@path)
    wp=np.linalg.norm((np.eye(12)-P)@path)
    print(j,"fc2 between/within",between,within,"linear weight-product between/within",bp,wp)
    print("fc2 row-centered norm",np.linalg.norm((np.eye(12)-G)@H,axis=1))
B=A2+D2[6]/2.7
print("\nUndamaged candidate-7-related fc2 row Gram")
H=B[:,:128]
H-=H.mean(axis=0)
print(H@H.T)
print("Row-mixing edit norm divided by within-group row norm")
for r in [0,1,2,4,5,6]:
    group=next(g for g in groups if r in g)
    within=B[r,:128]-B[group,:128].mean(0)
    delta=A2[r,:128]+D2[7][r,:128]-B[r,:128]
    print(r,np.linalg.norm(delta)/np.linalg.norm(within))
print("\nCandidate 9 fc1 mean-step details")
m=A1[:,:128].mean(1)
dm9=D1[9][:,:128].mean(1)
for j in [0,2,3,5,8,9]:
    dm=D1[j][:,:128].mean(1)
    print(j,"mean-step anti-sign fraction",np.mean(m*dm<0),"positive-alignment energy",np.linalg.norm(dm[m*dm>0]))
idx=np.argsort(np.abs(dm9))[-16:][::-1]
print("row, source mean, candidate mean steps 2,3,5,8,9")
for r in idx:
    print(r,m[r],*[D1[j][r,:128].mean() for j in [2,3,5,8,9]])
