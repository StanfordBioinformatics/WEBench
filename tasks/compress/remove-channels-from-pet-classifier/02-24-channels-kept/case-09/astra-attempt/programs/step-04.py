# WHY: Compare weight-derived filter geometries and spatial structure; no network is evaluated.
import numpy as np
S=np.load('/work/source_weights.npz')
D=np.load('/work/analysis_arrays.npz')
A=D['A'].reshape(128,128,7); F=D['F']
def corrgram(M):
    G=M@M.T
    return G/np.sqrt(np.diag(G)[:,None]*np.diag(G)[None,:])
CF=corrgram(F.T)
R=corrgram(A.reshape(128,-1))
ix=np.triu_indices(128,1)
print("kernel-offset energy",np.sum(A*A,axis=(0,1))/np.sum(A*A))
print("fraction in vertical constant component",np.sum(A.sum(axis=2)**2/7)/np.sum(A*A))
q=np.linspace(-3,3,7)
for rho in [0.,0.3,0.6,0.9]:
    V=rho**np.abs(np.arange(7)[:,None]-np.arange(7)[None,:]) if rho else np.eye(7)
    G=np.einsum('ict,tu,jcu->ij',A,V,A,optimize=True)
    Rv=G/np.sqrt(np.diag(G)[:,None]*np.diag(G)[None,:])
    print("vertical metric",rho,"alignment with fc",np.corrcoef(Rv[ix],CF[ix])[0,1],"nearest",np.median(np.sort(Rv,axis=1)[:,-2]))
A5=(S['conv5_w']*(S['bn5_gamma']/np.sqrt(S['bn5_var']+1e-5))[:,None,None,None]).reshape(128,-1)
R5=corrgram(A5)
for mix in [0.25,0.5,1.0]:
    C=(1-mix)*np.eye(128)+mix*R5
    G=np.einsum('ict,cd,jdt->ij',A,C,A,optimize=True)
    Rc=G/np.sqrt(np.diag(G)[:,None]*np.diag(G)[None,:])
    print("preceding-filter metric",mix,"alignment with fc",np.corrcoef(Rc[ix],CF[ix])[0,1],"nearest",np.median(np.sort(Rc,axis=1)[:,-2]))
print("fc2 column norms",np.percentile(np.linalg.norm(S['fc2_w'],axis=0),[0,10,25,50,75,90,100]))
print("bn6 delta",np.percentile(S['bn6_beta']/S['bn6_gamma'],[0,10,25,50,75,90,100]))
print("normalized kernel lengths",np.percentile(np.linalg.norm(D['A'],axis=1)/S['bn6_gamma'],[0,10,25,50,75,90,100]))
