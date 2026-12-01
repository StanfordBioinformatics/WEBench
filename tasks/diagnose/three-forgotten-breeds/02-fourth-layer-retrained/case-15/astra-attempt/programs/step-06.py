# WHY: Examine weight-only directional gains and spatial components of conv4 in class and dual-class bases.
import numpy as np
z=np.load('/work/weights.npz'); ds=np.load('/work/directions.npz')
C=np.zeros((3,3,96,96))
for g in range(4):
    C[:,:,24*g:24*g+24,24*g:24*g+24]=z['conv4_w'][24*g:24*g+24].transpose(2,3,0,1)
Cs=C.sum((0,1)); Ccen=C[1,1]; Cother=(Cs-Ccen)/8
for name in ['signed','Fcpositive','positive_paths_0.5']:
    D=ds[name]; D-=D.mean(0); D/=np.linalg.norm(D,axis=1,keepdims=True)
    print('\n',name)
    print("class [center gain, sum gain, center-minus-other, group energies]")
    for j in range(16):
        v=D[j]
        print(j,np.round([v@Ccen@v,v@Cs@v,v@(Ccen-Cother)@v,*np.sum(v.reshape(4,24)**2,1)],3))
    for lam in [.01,.1,1]:
        R=D.T@np.linalg.inv(D@D.T+lam*np.eye(16))
        gain=np.diag(D@Cs@R)/np.diag(D@R)
        print("dual gain",lam,np.round(gain,3),"lowest",np.argsort(gain)[:6])
print("signed direction correlations")
D=ds['signed']; D/=np.linalg.norm(D,axis=1,keepdims=True)
for j in [3,6,9,12,13,14]:
    print(j,[(int(k),round(float(D[j]@D[k]),3)) for k in np.argsort(-D@D[j])[:6]])
