# WHY: Recover algebraic output-weight transformations and compare repaired class contrasts, entirely in weight space.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
z=np.load('/work/heads.npz'); A=z['A']; B=z['B']; D1=z['D1']; D2=z['D2']
X=np.column_stack([B[:,:-1].T,np.ones(128)])
for j in [1,3,6,8]:
    coeff=np.linalg.lstsq(X,D2[j,:,:-1].T,rcond=None)[0].T
    residual=np.linalg.norm(D2[j,:,:-1]-coeff@X.T)
    print('\nCandidate',j,'decomposition residual',residual)
    print('Source-row coefficient matrix:\n',coeff[:,:12])
    print('Uniform-column coefficient:',coeff[:,-1])
print('\nCandidate8 transformation plus identity')
co=np.linalg.lstsq(X,D2[8,:,:-1].T,rcond=None)[0].T
print(np.eye(12)+co[:,:12])
print('eigvals',np.linalg.eigvals(np.eye(12)+co[:,:12]))
groups=[[0,1,3,10],[2,4,7,9],[5,6,8,11]]
Ref=B+D2[2]/.85
for j in [-1]+list(range(10)):
    b=B if j==-1 else B+D2[j]
    print('\nCandidate',j,'group-contrast similarities to reference')
    for g in groups:
        x=b[g]-b[g].mean(axis=0)
        y=Ref[g]-Ref[g].mean(axis=0)
        cos=np.vdot(x,y)/(np.linalg.norm(x)*np.linalg.norm(y))
        scale=np.vdot(x,y)/np.vdot(y,y)
        print(round(cos,5),round(scale,5),end='; ')
    print()
