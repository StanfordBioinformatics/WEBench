# WHY: Compute weight projections of allowed feature summaries and covariance-weighted singular values, not individual activations.
import numpy as np
s=np.load('/work/source_arrays.npz'); t=np.load('/work/feature_summary.npz')
w,b,a,c=[s[k] for k in ['src_W','src_b','src_A','src_c']]
mu,cov=t['mean'],t['cov']
means=w@mu+b
stds=np.sqrt(np.maximum(np.einsum('ij,jk,ik->i',w,cov,w),0))
ratios=means/stds
print('units ordered by standardized summary mean:')
for i in np.argsort(ratios):
    print(int(i),'mean',round(float(means[i]),5),'std',round(float(stds[i]),5),
          'ratio',round(float(ratios[i]),4),'A norm',round(float(np.linalg.norm(a[:,i])),5))
eig,vec=np.linalg.eigh(cov)
root=(vec*np.sqrt(np.maximum(eig,0)))@vec.T
print('cov eigenvalues',eig[::-1])
# Algebraic affine term in ReLU(t)=(|t|+t)/2.
L=.5*a@w
sv=np.linalg.svd(L@root,compute_uv=False)
print('raw affine weighted singulars',sv)
print('raw affine RMS rank8,9,10,11', [np.sqrt(np.sum(sv[r:]**2)/12) for r in [8,9,10,11]])
# Remove three nearly cancelling duplicate pairs; linearize seven unusual added units and five high-bias units using sign of summary mean.
cancel=np.array([24,30,52,111,59,63])
unusual=np.array([16,23,33,39,62,72,77,100,102,104,105,116])
normal=np.setdiff1d(np.arange(128),np.r_[cancel,unusual])
active=unusual[means[unusual]>0]
L2=.5*a[:,normal]@w[normal]+a[:,active]@w[active]
sv2=np.linalg.svd(L2@root,compute_uv=False)
print('summary-fixed-sign affine weighted singulars',sv2)
print('RMS rank8,9,10,11',[np.sqrt(np.sum(sv2[r:]**2)/12) for r in [8,9,10,11]])
print('special summary ratios',list(zip(unusual.tolist(),ratios[unusual].tolist())))
np.savez('/work/weight_summaries.npz',means=means,stds=stds,root=root)
