# WHY: Identify exact weight-space transformations and compare candidate head statistics.
import numpy as np
W=np.load('/work/weights_copy.npz')
A=np.column_stack([W['fc1_w'],W['fc1_b']]); B=np.column_stack([W['fc2_w'],W['fc2_b']])
D=[(W[f'cand{j}_U1']@W[f'cand{j}_V1'].T,W[f'cand{j}_U2']@W[f'cand{j}_V2'].T) for j in range(10)]
np.set_printoptions(precision=5,suppress=True,linewidth=200)
print('Source A singular',np.linalg.svd(A,compute_uv=False)[:20])
print('Source B singular',np.linalg.svd(B,compute_uv=False))
a=D[2][0][:,:128]
m=A[:,:128].mean(1)
t=np.dot(a.mean(1),m)/np.dot(m,m)
print('A2 removal of row means: scale',t,'residual',np.linalg.norm(a-t*m[:,None]))
print('A source row means range/std',m.min(),m.max(),m.std())
print('B2 constant-row residual',np.linalg.norm(D[2][1][:,:128]-D[2][1][:,:128].mean(1)[:,None]))
print('B2 rowmean edit',D[2][1][:,:128].mean(1))
# Shared base inferred from exact edit scale ratios.
R2=B+(1.6/3.8)*D[5][1]
B9=B+D[9][1]
T=B9@np.linalg.pinv(R2)
print('B9 class-row mixing residual',np.linalg.norm(B9-T@R2))
print('Mixing matrix\n',T)
print('R2 biases',R2[:,-1])
# Candidate7 as a scaled version of debiased candidate1 plus other edits.
a1,b1=D[1][0].copy(),D[1][1].copy(); b1[3,-1]-=1.5
for k,(x,y) in enumerate([(a1,D[7][0]),(b1,D[7][1])]):
    t=np.vdot(x,y)/np.vdot(x,x)
    e=y-t*x
    print('7 versus debiased1 layer',k+1,'scale',t,'residual norm',np.linalg.norm(e))
    print('Residual entry mean/std',e.mean(),e.std(),'bias norm',np.linalg.norm(e[:,-1]))
for j,(a,b) in enumerate(D):
    P=A+a; Q=B+b
    print('Candidate',j,'A mean norm',np.linalg.norm(P[:,:128].mean(1)),
          'A rowmean cos source',np.dot(P[:,:128].mean(1),m)/(np.linalg.norm(P[:,:128].mean(1))*np.linalg.norm(m)),
          'B weight centered norm',np.linalg.norm(Q[:,:128]-Q[:,:128].mean(1)[:,None]),
          'B biases',np.round(Q[:,-1],3))
# Alignment of dominant edit directions with source head principal directions.
u,s,v=np.linalg.svd(A,full_matrices=False)
for j in [0,1,2,4,5,6,7]:
    uj,sj,vj=np.linalg.svd(D[j][0],full_matrices=False)
    print('Candidate',j,'leading edit alignment with source A',
          'left',np.round(u[:,:8].T@uj[:,0],3),
          'right',np.round(v[:8]@vj[0],3))
