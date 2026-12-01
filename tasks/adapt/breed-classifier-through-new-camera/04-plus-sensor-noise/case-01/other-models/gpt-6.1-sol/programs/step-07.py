# WHY: Compute photometric response moments from the camera formula and the weight-derived prior.
import numpy as np
from scipy.special import roots_jacobi, roots_hermitenorm
D=np.load('/work/source_arrays.npz')
O=np.load('/work/operator_analysis.npz')
mu=O['mu']; A=D['cam_gain'][0]*D['cam_mix']
Cbb=O['Cbb']; At=np.kron(A,np.eye(15))
Ct=At@Cbb@At.T
mt=A@mu
vt=np.array([Ct[c*15+7,c*15+7] for c in range(3)])
sums=A.sum(1)
nodes_n,weights_n=roots_hermitenorm(80)
weights_n=weights_n/np.sqrt(2*np.pi)
mom=[]
for c in range(3):
    lower=.5-.5*sums[c]; upper=.5+.5*sums[c]
    mean_u=.5+.25*mt[c]; var_u=vt[c]/16
    mean01=(mean_u-lower)/(upper-lower)
    var01=var_u/(upper-lower)**2
    concentration=mean01*(1-mean01)/var01-1
    aa=mean01*concentration; bb=(1-mean01)*concentration
    xx,ww=roots_jacobi(192,bb-1,aa-1)
    ww=ww/ww.sum()
    u=lower+(upper-lower)*(xx+1)/2
    tn=4*(u-.5)
    std=np.sqrt(D['cam_noise'][0]**2+D['cam_noise'][1]**2*u)
    v=np.clip(u[:,None]+std[:,None]*nodes_n[None,:],0,1)
    zz=2*((2*v)**D['cam_gamma'][c]-1)
    conditional=zz@weights_n
    conditional2=(zz**2)@weights_n
    mz=ww@conditional
    gain=ww@((tn-mt[c])*(conditional-mz))/vt[c]
    varsignal=ww@((conditional-mz)**2)
    varnoise=ww@(conditional2-conditional**2)
    residual=max(0,varsignal-gain**2*vt[c])
    mom.append([mz,gain,residual,varnoise,aa,bb])
mom=np.array(mom)
print("Rows: camera channels; columns: response mean, effective gain, nonlinear residual variance, noise variance, beta parameters")
print(mom)
B=np.diag(mom[:,1])@A
BT=np.kron(B,np.eye(15))
corr=Ct/np.sqrt(np.diag(Ct)[:,None]*np.diag(Ct)[None,:])
sig=np.repeat(np.sqrt(mom[:,2]),15)
Cnl=np.outer(sig,sig)*(corr**2)
Cyy=BT@Cbb@BT.T+Cnl+np.diag(np.repeat(mom[:,3],15))
Cxy=O['Cxb']@BT.T
w=D['conv1_w'].reshape(32,45)
new=np.linalg.solve(Cyy,Cxy.T).T
new=w@new
expl=np.einsum('ij,jk,ik->i',new,Cyy,new)
target=O['target_energy']
r=np.sqrt(expl/target)
print("Nonlinear-aware filter correlations:",np.round(r,3))
print("Mean correlation",r.mean())
print("Response mean compared with tangent:",mom[:,0],O['tangent_mu'])
np.savez('/work/photometric_analysis.npz',moments=mom,Cyy=Cyy,Cxy=Cxy,Cnl=Cnl,
         wiener_filters=new,correlation=r)
