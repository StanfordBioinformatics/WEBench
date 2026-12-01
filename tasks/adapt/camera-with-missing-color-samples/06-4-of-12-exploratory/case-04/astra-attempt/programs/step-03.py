# WHY: Recover patch covariance from supplied weight tensors and BN statistics only;
# no images, network evaluations, or behavioral targets are used.
import numpy as np
from scipy.linalg import hadamard
D=np.load('/work/source_arrays.npz')
F=D['conv1_w'].reshape(96,12)
v=D['bn1_var']
m=D['bn1_mean']
Amean=D['conv1_w'].sum(axis=(2,3))
mu=np.linalg.lstsq(Amean,m,rcond=None)[0]
print("Estimated standardized RGB mean:",mu, "RGB mean:",.25*mu+.5)
print("Mean relative residual:", np.linalg.norm(Amean@mu-m)/np.linalg.norm(m))

U=hadamard(4)/2
# Site order is 00,01,10,11; Haar modes are DC,H,V,diagonal.
def covariance_fit(groups, relative=False):
    bases=[]; names=[]
    for name,modes in groups:
        spatial=U[:,modes]@U[:,modes].T
        for c in range(3):
            for d in range(c,3):
                col=np.zeros((3,3)); col[c,d]=col[d,c]=1
                bases.append(np.kron(col,spatial))
                names.append((name,c,d))
    B=np.array(bases)
    A=np.einsum('oi,kij,oj->ok',F,B,F)
    wt=1/np.maximum(v, .02) if relative else np.ones(96)
    coef=np.linalg.lstsq(A*wt[:,None],v*wt,rcond=None)[0]
    C=np.einsum('k,kij->ij',coef,B)
    pred=np.einsum('oi,ij,oj->o',F,C,F)
    print("Model",groups,"relative",relative)
    print("cov eig:",np.linalg.eigvalsh(C))
    print("abs rel fit",np.linalg.norm(pred-v)/np.linalg.norm(v),
          "median relative error",np.median(np.abs(pred-v)/v))
    print("Color covariance at one pixel:\n",C.reshape(3,4,3,4)[:,0,:,0])
    for name,modes in groups:
        inds=[k for k,n in enumerate(names) if n[0]==name]
        vals=coef[inds]; S=np.zeros((3,3))
        for k,val in zip(inds,vals):
            _,c,d=names[k]; S[c,d]=S[d,c]=val
        print(name, "\n",S)
    return C
for relative in [False,True]:
    C=covariance_fit([('DC',[0]),('HV',[1,2]),('D',[3])],relative)
    np.save('/work/cov_iso_'+str(relative)+'.npy',C)
    C=covariance_fit([('DC',[0]),('H',[1]),('V',[2]),('D',[3])],relative)
    np.save('/work/cov_aniso_'+str(relative)+'.npy',C)

pairs=[(i,j) for i in range(12) for j in range(i,12)]
Af=np.array([F[:,i]*F[:,j]*(1 if i==j else 2) for i,j in pairs]).T
coef=np.linalg.lstsq(Af,v,rcond=None)[0]
C=np.zeros((12,12))
for (i,j),z in zip(pairs,coef): C[i,j]=C[j,i]=z
print("Full covariance LS eigenvalues:",np.linalg.eigvalsh(C))
print("Full fit relative error:",np.linalg.norm(Af@coef-v)/np.linalg.norm(v))
np.save('/work/cov_full.npy',C)
np.save('/work/input_mean.npy',np.repeat(mu,4))
