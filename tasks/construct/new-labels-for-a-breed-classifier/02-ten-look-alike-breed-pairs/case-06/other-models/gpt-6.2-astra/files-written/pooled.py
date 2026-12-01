def pooled(C,D,g,T):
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
