# WHY: Examine common residual structure of the missing fc2 rows after removing the main cross-layer weight modes.
exec(open('/work/an.py').read()); exec(open('/work/model.py').read()); exec(open('/work/oedit.py').read())
for PP in [0,ps,uc0[:,:8]@uc0[:,:8].T]:
 R=B0@(Z-PP)
 print("resid corr")
 print(np.corrcoef(R).round(2))
 print("mean cross-cat/bul missing corr",np.corrcoef(R)[cat[1:]][:,bul[1:]].mean())
 print("resid all missing vs rest and opposite groups")
 x=R[src].mean(0); corr=lambda u,v:np.corrcoef(u,v)[0,1]
 print(x.std(),R[una].mean(0).std(),corr(x,R[una].mean(0)),corr(R[src[:3]].mean(0),R[src[3:]].mean(0)))
 V=np.stack([B[0],B[11],B[src].mean(0),A.mean(1),A0.mean(1),la.norm(A0@Z@Ks,axis=1),d.mean(1),d.std(1),B.std(0), B.max(0),B.min(0)])
 print("relation to other weights",np.round(np.corrcoef(np.r_[x[None],V])[0,1:],2))
