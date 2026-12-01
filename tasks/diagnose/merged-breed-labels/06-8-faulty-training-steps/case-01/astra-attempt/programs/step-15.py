# WHY: Separate strength-dependent fc2 weight structure from coherent offsets, using head-weight features only.
import numpy as np
D=np.load('/work/head.npz'); A,b,F,fb=[D[k] for k in ['A','b','F','fb']]
U=np.load('/work/fc1_modes.npz')['U']
E=np.load('/work/energy_directions.npz')
r=F.mean(1); n=np.linalg.norm(F,axis=1)
np.set_printoptions(precision=5,suppress=True,linewidth=180)
for basis in [4,7,8]:
    for energykey in ['F_signal7','F_Cnorm','A_norm']:
        energy=E[energykey]
        for offset in ['constant','active']:
            act=np.ones(128) if offset=='constant' else np.clip((r+.02)/.01,0,1)
            X=np.column_stack([act,U[:,:basis],energy,energy**2])
            coef=np.linalg.lstsq(X,A.T,rcond=None)[0]
            res=A.T-X@coef
            sd=np.sqrt((res*res).sum(0)/(128-X.shape[1])*np.linalg.pinv(X.T@X)[0,0])
            print(basis,energykey,offset,'offset',coef[0])
            print('centered z',(coef[0]-coef[0].mean())/sd)
print("Weights of low-norm / negative-mean hidden units:")
for cutoff in [-.025,-.02,-.015,-.01,0]:
    sel=r<cutoff
    print('cutoff',cutoff,'count',sum(sel),'mean',A[:,sel].mean(1),'midrange',(A[:,sel].min(1)+A[:,sel].max(1))/2)
