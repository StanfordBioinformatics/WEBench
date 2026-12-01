# WHY: Analyze cross-layer weight products and singular subspaces, not activations.
import numpy as np
z=np.load('/work/head_stats.npz')
A=z['A']; a=z['a']; B=z['B']; b=z['b']; S=z['S']; T=z['T']; K=z['K']
np.set_printoptions(precision=3,suppress=True,linewidth=180)
u,s,v=np.linalg.svd(A,full_matrices=False)
print('A singular values first 20:', s[:20])
print('B projected on first 12 A left singular vectors:\n', B@u[:,:12])
for name,C in [('original',B),('removed-center', B-np.isin(np.arange(12),S)[:,None]*B[S].mean(0)),
                ('zero-class-sum',B-2*np.isin(np.arange(12),S)[:,None]*B.mean(0))]:
    L=C@A
    print('\n',name)
    print('C norms',np.linalg.norm(C,axis=1))
    print('CA norms',np.linalg.norm(L,axis=1))
    print('C residual after top 12 A modes', np.linalg.norm(C-C@u[:,:12]@u[:,:12].T,axis=1))
    print('CA cosines:\n', L@L.T/np.outer(np.linalg.norm(L,axis=1),np.linalg.norm(L,axis=1)))
print('\nfc2 summed columns quantiles:',np.quantile(B.sum(0),[0,.1,.25,.5,.75,.9,1]))
print('B row projection on ones:', B.mean(1)*np.sqrt(128))
print('A row sum projected on B vs residual')
print(np.linalg.lstsq(B.T,A.mean(1),rcond=None)[0])
print('regression relative residual',np.linalg.norm(A.mean(1)-B.T@np.linalg.lstsq(B.T,A.mean(1),rcond=None)[0])/np.linalg.norm(A.mean(1)))
# Trunk filter Gram is a weight-derived channel geometry, without input evaluation.
C6=z if False else np.load('/work/source_weights.npz')['conv6_w'].reshape(128,-1)
G=C6@C6.T
L=B@A
print('fc6 Gram eigenvalues:',np.linalg.eigvalsh(G)[-15:])
print('head-composition fc6 norm:',np.sqrt(np.diag(L@G@L.T)))
