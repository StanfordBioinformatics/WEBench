# WHY: Measure residual within-group geometry, at the readout and in the frozen-filter-aligned input paths.
exec(open('/work/repair.py').read())
np.set_printoptions(precision=3,suppress=True,linewidth=170)
for title,M,P in [('damaged',np.c_[A0,b10],np.c_[B0,b20]),('provisional',*build())]:
 A=M[:,:128]; B=P[:,:128]
 X=centered(B)
 print(title)
 for g in [np.r_[t,ss] for t,ss in zip(targets,Gs)]:
  for nm,F in [('B',X),('BA',X@A),('BA_proj',X@A@uc[:,:16])]:
   F=F[g]; F=F-F.mean(1,keepdims=True) if nm!='BA_proj' else F
   F=F-F.mean(0)
   print(g,nm,'norms',np.linalg.norm(F,axis=1),'height w.r.t. others and interpolation coeffs')
   for j,f in enumerate(F):
    rest=np.delete(F,j,0); K=rest-rest.mean(0)
    co=np.linalg.lstsq(K.T,f-rest.mean(0),rcond=1e-9)[0]; co-=co.mean();co+=1/3
    print(round(np.linalg.norm(f-co@rest),2),np.round(co,2),end='; ')
   print()
