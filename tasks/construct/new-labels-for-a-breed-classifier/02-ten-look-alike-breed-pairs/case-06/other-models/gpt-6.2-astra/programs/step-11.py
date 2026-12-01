# WHY: Compare independent weight-space metrics and measure sensitivity of the tensor construction to its assumed scales.
exec(open('/work/geom.py').read())
exec(open('/work/even.py').read())
np.set_printoptions(precision=2,suppress=True)
Rf=corr(M.T@M); Rq=rect(Rf)
ix=np.triu_indices(128,1)
for k,G in [('fc1 col',Rf),('rect fc1 col',Rq)]:
    print(k,'corr off-diag with conv',np.corrcoef(R[ix],G[ix])[0,1])
    K=M@G@M.T; H=M@R@M.T
    print('signed fc1 normal Gram correlations',np.corrcoef(corr(H)[ix],corr(K)[ix])[0,1])
U,bt,g=make(R)
for nm,Rx,opts in [('partly fc1 geometry',.67*R+.33*Rq,{}),
                     ('weaker correlations',.6*R+.4*np.eye(128),{}),
                     ('flatter tilts',R,{'mean':.4,'attn':.1,'scale':1.}),
                     ('stronger tilts',R,{'mean':.85,'scale':.6,'attn':.32}),
                     ('more damping',R,{'reg':.1})]:
    V,bv,_=make(Rx,**opts)
    B=U+bt[:,None]*D; Y=V+bv[:,None]*D
    print(nm,'cosines',np.sum(B*Y,1)/np.linalg.norm(B,axis=1)/np.linalg.norm(Y,axis=1),
          'norm ratios',np.linalg.norm(Y,axis=1)/np.linalg.norm(B,axis=1))
