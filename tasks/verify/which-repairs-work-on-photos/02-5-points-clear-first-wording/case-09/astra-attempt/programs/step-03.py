# WHY: Recover algebraic relationships among candidate weight edits; this uses no inputs or network behavior.
import numpy as np
W=np.load('/work/weights_copy.npz')
A=np.column_stack([W['fc1_w'],W['fc1_b']]); B=np.column_stack([W['fc2_w'],W['fc2_b']])
D=[(W[f'cand{j}_U1']@W[f'cand{j}_V1'].T,W[f'cand{j}_U2']@W[f'cand{j}_V2'].T) for j in range(10)]
np.set_printoptions(precision=5,suppress=True,linewidth=200)
for i,j in [(0,8),(4,5),(1,7),(4,9),(2,3),(0,5),(5,9)]:
    for k in [0,1]:
        x,y=D[i][k],D[j][k]
        t=np.vdot(x,y)/np.vdot(x,x)
        s=np.linalg.svd(y-t*x,compute_uv=False)
        print('Pair',i,j,'layer',k+1,'scale',t,'resid',np.linalg.norm(y-t*x),'singular',s[:14])
print('\nDifferences in B2/B3',np.linalg.norm(D[2][1][:,:128]-D[3][1][:,:128]),D[3][1][:,-1]-D[2][1][:,-1])
print('\nRow edit norms')
for j in range(10):
    print(j, np.linalg.norm(D[j][1],axis=1))
print('\nB4,B9 row matches: row in B9, closest row in B4, distance')
for j in range(12):
    dist=np.linalg.norm((B+D[4][1])-(B+D[9][1])[j],axis=1)
    print(j,dist.argmin(),dist.min(),'same-row',dist[j])
print('\nB4 versus B9 same row delta scale, residual')
for j in range(12):
    x,y=D[4][1][j],D[9][1][j]
    t=np.vdot(x,y)/np.vdot(x,x)
    print(j,t,np.linalg.norm(y-t*x))
print('\nB5 versus B9 best row matches allowing scaled edits')
for j in range(12):
    vals=[]
    for r in range(12):
        x,y=(B+D[5][1])[r],(B+D[9][1])[j]
        vals.append(np.linalg.norm(y-x))
    print(j,np.argmin(vals),min(vals))
# Distances to candidate 1 with its conspicuous bias shift removed.
H1=A+D[1][0]; H2=B+D[1][1]; H2[3,-1]-=1.5
for j,(a,b) in enumerate(D):
    print('Distance from debiased1',j,np.linalg.norm(A+a-H1),np.linalg.norm(B+b-H2))
