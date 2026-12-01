# WHY: Inspect group contrast geometry, trunk-mode energy and final affected/unaffected weight imbalances after the combined edit.
exec(open('/work/an.py').read());exec(open('/work/model.py').read());exec(open('/work/oedit.py').read());exec(open('/work/refine.py').read())
print("Cov energy in C modes for input matrix before vs after")
print(np.c_[sc[:14]**2,la.norm(A@uc[:,:14],axis=0)**2,la.norm(Ac@uc[:,:14],axis=0)**2])
print('final FC1 sd & tails',Ac.std(),np.quantile(Ac,[0,.01,.5,.99,1]))
for g in groups:
 print('g',g)
 for M,c in [(Bout,Bout[g].mean(0)-Bout.mean(0)),(Bout@Z@Ac@Z@Ks,(Bout[g].mean(0)-Bout.mean(0))@Z@Ac@Z@Ks)]:
  mm=M[g]-M[g].mean(0); cc=c-c.mean()
  print("cor of contrasts to group",np.round((rn(mm-mm.mean(1,keepdims=True))@cc)/la.norm(cc),2))
T=calmat(Bout)
print('vs unaffected (row stats x1000):',np.round(T[:,una]*1000,1))
# Output weights relative to merged parent in unaffected-aligned weight directions: row statistics, not logits.
for gr in [cat,bul]:
 print('group',gr)
 for j in una:
  pu=z((Bout[j]-Bout.mean(0))@pcs)
  pw=expit(1.4*(pu-.4)); pw/=pw.sum()
  M=Bout[gr]-B[gr[0]]
  print('unaff',j,'diff stats against merged-destination row',np.round([*(M@pw),np.mean(.06*(logsumexp(M/.06,axis=0)-np.log(4))*pw)*128],3))
