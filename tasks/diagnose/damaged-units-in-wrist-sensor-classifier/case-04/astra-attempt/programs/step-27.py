# WHY: Assess stability of weight-derived bias estimates and limited scalar-summary refinements, without behavioral tests.
import numpy as np
from itertools import product
S=np.load('/work/source.npz');I=np.load('/work/init.npz')
BF=np.load('/work/bias_features.npz');BR=np.load('/work/bias_records.npy',allow_pickle=True)
names=np.load('/work/bias_names.npy').tolist()
g=np.array([0,1,3,4,5,7,8,9,11]);bad=np.array([2,6,10]);X=BF['X']
out=[]
for ix in np.argsort([r[0] for r in BR])[:15]:
    r=BR[ix];cols=list(r[2]);XX=np.column_stack([np.ones(12),X[:,cols]])
    yy=BF['y'] if r[1]=='final' else BF['dy']
    co=np.linalg.solve(XX[g].T@XX[g]+np.diag([0]+[float(r[3])]*len(cols)),XX[g].T@yy[g])
    p=XX@co+(I['b1'] if r[1]=='change' else 0)
    out.append(p)
    print('bias model',r[0],r[1],[names[k] for k in cols], 'missing',p[bad])
print('bias ensemble missing mean/std',np.mean(out,axis=0)[bad],np.std(out,axis=0)[bad])
np.save('/work/bias_candidate_estimates.npy',np.array(out))

PD=np.load('/work/path_kernel_data.npz');WK=np.load('/work/weighted_path_kernels.npz');NL=np.load('/work/nonlinear_kernels.npz')
Y=PD['Y'];base=WK['kernels'][16]+PD['Ki']
extra={
 'Bnorm':X[:,[names.index('Bnorm')]],
 'B_db2':X[:,[names.index('B_db2')]],
 'B0_C0_db3':X[:,[names.index('B0_C0_db3')]],
 'B0dB':X[:,[names.index('B0dB')]],
 'dBnorm':X[:,[names.index('dBnorm')]],
 'b10':X[:,[names.index('b10')]],
 'bias_group':X[:,[names.index(n) for n in ['Bnorm','B_db2','B0_C0_db3']]]
}
records=[];kernels=[]
for en,feat in extra.items():
    E=feat@feat.T;E/=np.trace(E)/12
    for mix,nl in product([.001,.01,.1,1,10],[0,.05]):
        K=base+mix*E+nl*NL['STsquare']
        P=np.zeros((12,3))
        for j in g:
            gg=g[g!=j];n=len(gg)
            mat=np.block([[K[np.ix_(gg,gg)]+.01*np.eye(n),np.ones((n,1))],[np.ones((1,n)),np.zeros((1,1))]])
            co=np.linalg.solve(mat,np.vstack([Y[gg],np.zeros((1,3))]))
            P[j]=np.r_[K[j,gg],1]@co
        e=P[g]-Y[g]
        records.append((np.mean(e[:,:2]**2),en,mix,nl));kernels.append(K)
print('scalar-summary DC refinements')
for ix in np.argsort([r[0] for r in records])[:15]:print(records[ix])
np.savez('/work/scalar_dc_kernels.npz',kernels=np.array(kernels))
np.save('/work/scalar_dc_records.npy',np.array(records,dtype=object),allow_pickle=True)
