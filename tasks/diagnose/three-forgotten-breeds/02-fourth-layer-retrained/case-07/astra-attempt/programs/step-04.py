# WHY: Analyze the class-space geometry of conv4 using weight-derived directions only.
import numpy as np
w=np.load('/work/weights.npz'); z=np.load('/work/contractions.npz')
np.set_printoptions(precision=3,suppress=True,linewidth=200)
D=z['signed']; D-=D.mean(0); D/=np.linalg.norm(D,axis=1,keepdims=True)
M=z['M']
G=D@D.T; R=D@M@D.T
print('row norms',np.linalg.norm(R,axis=1))
print('column norms',np.linalg.norm(R,axis=0))
print('row/column',np.linalg.norm(R,axis=1)/np.linalg.norm(R,axis=0))
print('skew aligned to gram',np.sum((R-R.T)*G,axis=1)/np.sum(G*G,axis=1))
print('diag / row norm',np.diag(R)/np.linalg.norm(R,axis=1))
print('Gram eigenvalues',np.linalg.eigvalsh(G))
print('gram norms',np.linalg.norm(G,axis=1))
for reg in [0.01,0.03,0.1,0.3,1]:
    ev,U=np.linalg.eigh(G)
    inv=(U*(1/np.sqrt(np.maximum(ev,0)+reg)))@U.T
    Q=inv@R@inv
    print('reg',reg,'whitened diag',np.diag(Q),'lowest',np.argsort(np.diag(Q))[:6])
    P=D.T@np.linalg.solve(G+reg*np.eye(16),D)
    vals=np.linalg.norm(D@M@P,axis=1)/np.linalg.norm(D@M.T@P,axis=1)
    print('row/col in span',vals,'lowest',np.argsort(vals)[:6])
# Compare output-class directions against singular subspaces of each residual block.
for mode in ['sym','full']:
    vals=[]
    for j in range(16):
        v=0
        for g in range(4):
            ix=slice(24*g,24*(g+1)); B=M[ix,ix]
            B=(B+B.T)/2 if mode=='sym' else B
            U,s,V=np.linalg.svd(B)
            v+=np.sum((D[j,ix]@U[:,:6])**2)
        vals.append(v)
    print('Top6 subspace mass',mode,np.array(vals))
