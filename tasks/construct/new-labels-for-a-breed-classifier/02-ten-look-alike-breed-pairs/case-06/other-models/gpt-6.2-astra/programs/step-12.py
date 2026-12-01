# WHY: Compute a weight-only pooled-covariance alternative and measure the size of its slope and bias corrections.
exec(open('/work/geom.py').read())
exec(open('/work/even.py').read())
np.set_printoptions(precision=2,suppress=True,linewidth=160)
code="""def pooled(C,D,g,T):
    # Feature-length and normal metric, restricted to the 20 fine readout directions.
    N=g['N']; co=g['cos']; P=g['P']; f=g['f']; s=g['s']
    L=s*P; Q=s*f; Ac=A-A.mean(0)
    H=np.outer(L,L)*co+.5*np.outer(Q,Q)*co**2+.016*np.diag(s*s)
    G=Ac@H@Ac.T
    lam,V=np.linalg.eigh(G)
    # Separate within- and between-fine-direction parts of the metric.
    e=2*lam/(1+np.sqrt(1+4*np.maximum(lam,0)/(20*T**2)))
    K=(V*e)@V.T
    I=np.eye(20); J=I[p].mean(1); F=(I[p[:,0]]-I[p[:,1]])/2
    CC=J@K@F.T; B=F@K@F.T
    coef=np.linalg.solve((10*T**2)*np.eye(10)+B,CC.T).T
    dc=-coef@D
    biaslift=.5*(B.diagonal()+(CC*coef).sum(1))/T
    dbias=biaslift-dc@(s*g['k'])
    return dc,dbias,biaslift,G,K
"""
open('/work/pooled.py','w').write(code)
exec(code)
U,beta,g=make(R)
for T in [.65,1.]:
    dc,dbc,lift,G,K=pooled(C,D,g,T)
    print('T',T,'dc norms',np.linalg.norm(dc,axis=1),'mean lift',lift,'bias corrections',dbc)
    print('fine metric eigenvalues',np.linalg.eigvalsh(G)[::-1][:8])
    print('within-part eigenvalues',np.linalg.eigvalsh(K)[::-1][:8])
print('angular mean-cue diffs',g['T0']+beta*g['anchor']-(g['T0']+beta*g['anchor']).mean())
