# WHY: Identify local image moments using only supplied weight arrays.
# This solves the BN1 moment equations; it uses no images, activations, or EXECUTE results.
import numpy as np
Z = np.load('/work/source_weights.npz')
A = Z['conv1_w'].reshape(96,12)
v = Z['bn1_var']
m = Z['bn1_mean']
U = np.array([[1,1,1,1],[1,-1,1,-1],[1,1,-1,-1],[1,-1,-1,1]], dtype=float)/2
bases = []
labels = []
for mode in range(4):
    S = np.outer(U[mode], U[mode])
    for c in range(3):
        for d in range(c,3):
            K = np.zeros((3,3)); K[c,d] = 1; K[d,c] = 1
            bases.append(np.kron(K,S))
            labels.append((mode,c,d))
bases = np.array(bases)
D = np.einsum('oi,kij,oj->ok', A, bases, A)
out = {'spatial_modes': U}
np.set_printoptions(precision=6,suppress=True,linewidth=140)
for power in [0, 0.5, 1]:
    wt = v**(-power)
    co, _, _, sv = np.linalg.lstsq(D*wt[:,None], v*wt, rcond=None)
    C = np.einsum('k,kij->ij',co,bases)
    pred = D@co
    print("\nstationary covariance, inverse-variance power",power)
    print("design condition",sv[0]/sv[-1])
    print("relative variance residual RMS/max",np.sqrt(np.mean(((pred-v)/v)**2)),np.max(np.abs((pred-v)/v)))
    print("covariance eigenvalues",np.linalg.eigvalsh(C))
    for mode in range(4):
        V = np.kron(np.eye(3), U[mode][None,:])
        K = V@C@V.T
        print("mode",mode, "colour covariance\n",K,"eigenvalues",np.linalg.eigvalsh(K))
    out['cov_'+str(power)] = C
# Full symmetric moment inversion, for comparison of identifiability.
full_bases=[]
for i in range(12):
    for j in range(i,12):
        B=np.zeros((12,12));B[i,j]=1;B[j,i]=1
        full_bases.append(B)
full_bases=np.array(full_bases)
Df=np.einsum('oi,kij,oj->ok',A,full_bases,A)
cf,_,_,sv=np.linalg.lstsq(Df/v[:,None],np.ones(96),rcond=None)
Cf=np.einsum('k,kij->ij',cf,full_bases)
print("\nfull covariance design condition",sv[0]/sv[-1])
print("full covariance eigenvalues",np.linalg.eigvalsh(Cf))
print("full relative residual",np.sqrt(np.mean(((Df@cf-v)/v)**2)))
out['cov_full']=Cf
# Mean constrained to be translation invariant.
P=np.kron(np.eye(3),np.ones((4,1)))
for weighted in [False, True]:
    wt = 1/np.sqrt(v) if weighted else np.ones(96)
    mu,_,_,_=np.linalg.lstsq((A@P)*wt[:,None],m*wt,rcond=None)
    print("mean, weighted",weighted,"standardised",mu,"RGB",(mu+2)/4)
    print("mean residual RMS",np.sqrt(np.mean((A@P@mu-m)**2)))
    out['mean_'+str(weighted)]=P@mu
np.savez('/work/moment_analysis.npz',**out)
