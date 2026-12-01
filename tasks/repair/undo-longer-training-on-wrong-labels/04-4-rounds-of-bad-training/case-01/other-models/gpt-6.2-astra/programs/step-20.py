# WHY: Quantify remaining source-specific weight-drift signatures and compare restored fc2 profiles by structural weight-affinity quantile.
exec(open('/work/an.py').read());exec(open('/work/model.py').read());exec(open('/work/oedit.py').read());exec(open('/work/refine.py').read())
fp=.5*(P+P2); Xs=fp@Dlt.T/128
X0=Xs-Xs.mean(0)
print("relative and total growth signature sd; corr with pre-restoration missing, parent, common residual",np.c_[Xs.std(1),X0.std(1),(z(X0)*z(B[src])).mean(1),(z(X0)*z(B[dst])).mean(1),(z(X0)*z(rm2)).mean(1)])
rr=Bout@(Z-pcs)
# Within-source-specific projection on destination preference AFTER removing shared residual variation and ordinary weight modes
for i,s in enumerate(src):
 r=dst[i]
 print(s,'corr own residual to excess weight growth & independent same-group omitted residuals',np.round([np.corrcoef(rr[s],X0[i])[0,1],np.corrcoef(rr[s],np.delete(rr[src[(np.arange(6)//3)==(i//3)]],i%3,axis=0).mean(0))[0,1]],3))
# affine unit weight prediction and residual dispersion per structural-alignment quartile, healthy-reference vs repaired missing
for g in [src,targets,una]:
 X=[]; Y=[]
 for s in g:
  v=(Bout[s]-Bout.mean(0))@pcs
  ix=np.array_split(v.argsort(),4)
  X.append([Bout[s,k].mean() for k in ix])
  Y.append([rr[s,k].std() for k in ix])
 print('group',g,'quartile row means',np.array(X).round(3),'avg residual SD by quartile',np.mean(Y,0).round(3))
