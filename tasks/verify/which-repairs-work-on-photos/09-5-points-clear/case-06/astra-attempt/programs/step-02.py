# WHY: Compare candidate weight matrices, including scalar relationships and class geometry; no inputs or activations are used.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=200)
A=np.column_stack([W['fc1_w'],W['fc1_b']])
B=np.column_stack([W['fc2_w'],W['fc2_b']])
D=[(W[f'cand{j}_U1']@W[f'cand{j}_V1'].T,W[f'cand{j}_U2']@W[f'cand{j}_V2'].T) for j in range(10)]
for a,b in [(1,3),(5,3),(2,9),(6,8),(4,0),(7,0)]:
    print('pair',a,b)
    for k in range(2):
        c=np.vdot(D[b][k],D[a][k])/np.vdot(D[b][k],D[b][k])
        e=D[a][k]-c*D[b][k]
        print('layer',k+1,'scale',c,'resid',np.linalg.norm(e),'weight-resid',np.linalg.norm(e[:,:-1]),'bias-resid',e[:,-1] if k==1 else np.linalg.norm(e[:,-1]))
groups=[[0,1,3,10],[2,4,7,9],[5,6,8,11]]
for j in [-1]+list(range(10)):
    a,b=(A,B) if j==-1 else (A+D[j][0], B+D[j][1])
    print('\nHEAD',j)
    print('L1 bias norm and weight sv', np.linalg.norm(a[:,-1]),np.linalg.svd(a[:,:-1],compute_uv=False)[:8])
    print('L2 bias',b[:,-1])
    print('L2 row norms',np.linalg.norm(b[:,:-1],axis=1))
    print('L2 row means',b[:,:-1].mean(axis=1))
    print('within-group contrasts',[np.linalg.norm(b[g]-b[g].mean(axis=0)) for g in groups])
    if j>=0:
        print('edit singulars',np.linalg.svd(D[j][0],compute_uv=False)[:13],np.linalg.svd(D[j][1],compute_uv=False))
np.savez('/work/heads.npz',A=A,B=B,D1=np.array([x[0] for x in D]),D2=np.array([x[1] for x in D]))
