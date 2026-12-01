# WHY: Compare repair directions against an inferred rollback-like reference using only matrix geometry and weight-derived directions.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
z=np.load('/work/heads.npz'); A=z['A']; B=z['B']; D1=z['D1']; D2=z['D2']
R1=D1[9]; R2=D2[2]/.85
Ar=A+R1; Br=B+R2
_,_,vv=np.linalg.svd(D1[3],full_matrices=False); v=vv[0]
C=np.eye(12)-np.ones((12,12))/12
print('Reference reconstructed norms',np.linalg.norm(Ar),np.linalg.norm(Br))
print('Reference output row means',Br[:,:-1].mean(axis=1))
print('Reference output bias',Br[:,-1])
print('j D1_distance D2_distance D1_mean_direction_error centered_D2_distance path_matrix_error')
P=Br[:,:-1]@Ar
for j in range(10):
    e1=D1[j]-R1; e2=D2[j]-R2
    aj=A+D1[j]; bj=B+D2[j]
    p=bj[:,:-1]@aj
    print(j,*(round(x,5) for x in [np.linalg.norm(e1),np.linalg.norm(e2),np.linalg.norm(e1@v),np.linalg.norm(C@e2),np.linalg.norm(C@(p-P))]))
contrast=np.ones(12); contrast[[0,2,6]]=-3
print('\nMechanism correlations, fc1 leading left direction vs contrast and rowspaces')
for j in [0,1,2,4,6]:
    u,s,vv=np.linalg.svd(D1[j],full_matrices=False); u=u[:,0]
    for tag,b in [('source',B),('reference',Br)]:
        q=b[:,:-1].T@contrast
        fit=np.linalg.lstsq(b[:,:-1].T,u,rcond=None)[0]
        err=np.linalg.norm(u-b[:,:-1].T@fit)
        print(j,tag,'contrast cos',u@q/np.linalg.norm(q),'rowspace err',err,'coef',fit)
print('\nD2 directional overlap with source and reference row spaces')
for j in [0,1,2,4,6,8]:
    for tag,b in [('source',B),('reference',Br)]:
        coef=np.linalg.lstsq(b.T,D2[j].T,rcond=None)[0].T
        err=np.linalg.norm(D2[j]-coef@b)/np.linalg.norm(D2[j])
        print(j,tag,err)
