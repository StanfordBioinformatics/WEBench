# WHY: Cross-check fault-direction cancellation by projections onto directions derived solely from supplied weights.
import numpy as np
W=np.load('/work/weights_copy.npz')
A=np.column_stack([W['fc1_w'],W['fc1_b']]); B=np.column_stack([W['fc2_w'],W['fc2_b']])
D=[(W[f'cand{j}_U1']@W[f'cand{j}_V1'].T,W[f'cand{j}_U2']@W[f'cand{j}_V2'].T) for j in range(10)]
dH=D[1][1].copy(); dH[3,-1]-=1.5
v=np.linalg.svd(dH,full_matrices=False)[2][0]
if v[:128].sum()<0: v=-v
L=np.zeros((3,12))
for r,(others,c) in enumerate([([0,3,11],1),([2,8,10],4),([5,6,9],7)]):
    L[r,c]=1; L[r,others]=-1/3
np.set_printoptions(precision=5,suppress=True,linewidth=160)
print('Source output contrast projection',L@B@v)
print('Reference output contrast projection',L@(B+dH)@v)
for j in range(10):
    b=D[j][1].copy()
    clean=b.copy()
    if j==1: clean[3,-1]-=1.5
    if j==2: clean[[2,6,10],-1]+=1.2
    if j==3: clean[10,-1]-=4.875
    if j==6: clean[[0,2,3,9],-1]+=1.35
    print(j,'contrast projection',L@(B+b)@v,
          'without isolated bias damage',L@(B+clean)@v,
          'clean edit/ref cosine',np.vdot(clean,dH)/(np.linalg.norm(clean)*np.linalg.norm(dH)))
    print('  weight contrast projection without bias',L@(B+b)[:,:128]@v[:128])
# Compare layer-specific changes in the pure matrix product along the first-layer edit direction.
g=np.linalg.svd(D[6][0],full_matrices=False)[2][0,:128]
if g.sum()<0:g=-g
for j in [0,4,6,8,9]:
    a,b=D[j]
    t1=L@B[:,:128]@a[:,:128]@g
    t2=L@b[:,:128]@A[:,:128]@g
    tc=L@b[:,:128]@a[:,:128]@g
    print('Path change decomposition',j,'first',t1,'second',t2,'cross',tc)
