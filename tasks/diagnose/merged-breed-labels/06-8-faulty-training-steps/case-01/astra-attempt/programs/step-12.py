# WHY: Compute output-weight alignments with weight-derived energy directions; no input or activation is evaluated.
import numpy as np
D=np.load('/work/head.npz'); A,b,F,fb=[D[k] for k in ['A','b','F','fb']]
C=np.asarray(W['conv6_w']).reshape(128,-1)
U,S,V=np.linalg.svd(C,full_matrices=False)
Uf,Sf,Vf=np.linalg.svd(F-F.mean(1,keepdims=True))
np.set_printoptions(precision=5,suppress=True,linewidth=180)
directions={
 'constant': np.ones(128),
 'F_norm':np.linalg.norm(F,axis=1),
 'F_signal7':np.linalg.norm(F@U[:,:7],axis=1),
 'F_signal10':np.linalg.norm(F@U[:,:10],axis=1),
 'F_Cnorm':np.linalg.norm(F@C,axis=1),
 'A_norm':np.linalg.norm(A-A.mean(0),axis=0),
 'F_shrunk':np.linalg.norm(Uf*np.sqrt(np.maximum(Sf*Sf-4/3,0)),axis=1)
}
for key,w in directions.items():
    for power in [1,2]:
        v=w**power; v/=v.sum()
        means=A@v
        var=((A-means[:,None])**2)@v
        X=np.column_stack([np.ones(12),var])
        res=means-X@np.linalg.lstsq(X,means,rcond=None)[0]
        print(key,power,'means',means)
        print('variance adjusted',res)
print("Output offset relative to low-energy subset")
for key in ['F_signal7','F_Cnorm','A_norm','F_shrunk']:
    v=directions[key]
    low=v<np.quantile(v,.25); high=v>np.quantile(v,.5)
    print(key,A[:,high].mean(1)-A[:,low].mean(1))
np.savez('/work/energy_directions.npz',**directions)
