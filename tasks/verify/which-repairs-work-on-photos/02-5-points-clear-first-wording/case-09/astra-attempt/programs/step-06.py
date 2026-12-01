# WHY: Compare class-contrast weight directions and exact damage sizes, without evaluating any head on inputs.
import numpy as np
W=np.load('/work/weights_copy.npz')
A=np.column_stack([W['fc1_w'],W['fc1_b']]); B=np.column_stack([W['fc2_w'],W['fc2_b']])
D=[(W[f'cand{j}_U1']@W[f'cand{j}_V1'].T,W[f'cand{j}_U2']@W[f'cand{j}_V2'].T) for j in range(10)]
H1=A+D[1][0]; H2=B+D[1][1]; H2[3,-1]-=1.5
groups=[([0,3,11],1),([2,8,10],4),([5,6,9],7)]
L=np.zeros((3,12))
for r,(others,c) in enumerate(groups):
    L[r,c]=1
    L[r,others]=-1/3
np.set_printoptions(precision=4,suppress=True,linewidth=200)
print('Candidate1 missing-class edit entry ranges (excluding bias)')
for r in [0,2,3,5,6,8,9,10,11]:
    print(r,D[1][1][r,:128].min(),D[1][1][r,:128].max())
# Matrix-only path contrasts and projections onto supplied edit singular directions.
v=np.linalg.svd(D[6][0],full_matrices=False)[2][0,:128]
if v.sum()<0: v=-v
v=v/np.linalg.norm(v)
HV=L@H2[:,:128]@H1[:,:128]
print('Reference contrast norms',np.linalg.norm(HV,axis=1))
print('Reference directional coefficients',HV@v)
for j in [-1]+list(range(10)):
    P,Q=(A,B) if j==-1 else (A+D[j][0], B+D[j][1])
    F=L@Q[:,:128]@P[:,:128]
    residual=F-HV
    print(j,'contrast norms',np.linalg.norm(F,axis=1),
          'directional coefficients',F@v,
          'reference cosines',np.sum(F*HV,1)/(np.linalg.norm(F,axis=1)*np.linalg.norm(HV,axis=1)))
    print('   contrast B means', (L@Q[:,:128]).mean(1),
          'contrast bias weights',L@Q[:,-1])
# Quantify bias-only damage relative to the corresponding output-row contrasts.
for j,affected,amount in [(1,[3],1.5),(2,[2,6,10],-1.2),(3,[10],4.875),(6,[0,2,3,9],-1.35)]:
    Q=B+D[j][1]
    centered=Q[:,:128]-Q[:,:128].mean(0)
    print('Bias damage',j,affected,amount,'row contrast norms',np.linalg.norm(centered[affected],axis=1))
