# WHY: Derive compression candidates entirely from weight factorizations and feature moments; quantify weight-space residuals.
import numpy as np
D=np.load('/work/source_arrays.npz'); S=np.load('/work/moments.npz'); G=np.load('/work/geometry.npz')
B,b,A,c=[D[k] for k in ['src_W','src_b','src_A','src_c']]
mu,cov=S['mean'],S['cov']
labels,scale,means,sd=[G[k] for k in ['labels','scale','means','sd']]
P=np.column_stack([B,b]); Pc=np.column_stack([B,means])
R=np.linalg.cholesky(cov)
def moment_norm(p):
    return np.sqrt(np.sum((p[...,:128]@R)**2,axis=-1)+(p[...,:128]@mu+p[...,128])**2)
cancel=[]; stable=[]; core=[]
for k in range(labels.max()+1):
    g=np.flatnonzero(labels==k)
    aa=A[:,g]*scale[g]
    cancellation=np.linalg.norm(aa.sum(axis=1))/np.linalg.norm(aa,axis=0).sum()
    if len(g)>1 and cancellation<0.02: cancel.append(g)
    elif len(g)==1 and abs(means[g[0]]/sd[g[0]])>2: stable.append(g[0])
    else: core.append(g)
stable=np.array(stable,dtype=int)
print('cancel:',[g.tolist() for g in cancel])
print('stable:',stable.tolist())
print('nonlinear count:',len(core))
L=0.5*A@B
k0=c+0.5*A@b
for i in stable:
    s=np.sign(means[i])
    L+=0.5*s*np.outer(A[:,i],B[i])
    k0+=0.5*s*A[:,i]*b[i]
sv=np.linalg.svd(L@R,compute_uv=False)
print('moment-weighted affine singular values:',sv)
for rank in [8,9,10,11,12]:
    print('rank',rank,'linear RMS weight residual',np.linalg.norm(sv[rank:])/np.sqrt(12))
# Rank-one merge of the signed affine tensors within each abs group.
vv=[]; dd=[]; cc=[]; residuals=[]
for g in core:
    if len(g)==1:
        i=g[0]; vv.append(B[i]); dd.append(b[i]); cc.append(0.5*A[:,i]); residuals.append(0.)
        continue
    signs=np.sign(P[g]@P[g[0]])
    M=0.5*(A[:,g]*signs)@P[g]
    Mc=np.column_stack([M[:,:128]@R,M[:,:128]@mu+M[:,128]])
    U,s,_=np.linalg.svd(Mc,full_matrices=False)
    out=U[:,0]; pin=out@M
    if pin@P[g[0]]<0: out=-out; pin=-pin
    vv.append(pin[:128]); dd.append(pin[128]); cc.append(out)
    residuals.append(np.linalg.norm(s[1:])/np.sqrt(12))
print('merge linearized RMS residual sum:',sum(residuals),'RSS:',np.linalg.norm(residuals))
for g in cancel:
    pp=P[g]/scale[g,None]
    signs=np.sign(pp@pp[0]); pp=pp*signs[:,None]
    aa=0.5*A[:,g]*scale[g]
    pbar=pp.mean(axis=0)
    bound=np.linalg.norm(aa.sum(axis=1))*moment_norm(pbar)
    bound+=sum(np.linalg.norm(aa[:,t])*moment_norm(pp[t]-pbar) for t in range(len(g)))
    print('cancellation',g.tolist(),'L2 error bound /sqrt(12):',bound/np.sqrt(12))
np.savez('/work/design.npz',nonlin_V=np.array(vv),nonlin_d=np.array(dd),
         nonlin_C=np.array(cc).T,L=L,k=k0,stable=stable,
         cancel=np.concatenate(cancel),core_labels=np.array([labels[g[0]] for g in core]))
