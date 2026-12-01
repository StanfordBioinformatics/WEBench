# WHY: Build a refined analytic inverse with shrunk group/source scales, readout calibration, and a selective demerging term.
exec(open('/work/repair.py').read())
more=r'''
def shifttarget(A,B,amt=.17):
 # Amplify the recipient-specific component visible in the frozen-filter-aligned
 # part of the head, keeping shared group connections centered.
 G=np.c_[centered(A)@(uc[:,:20]*np.sqrt(regc[:20])),st(A.mean(1))*.20]
 uh,sh,_=np.linalg.svd(G,full_matrices=False)
 Sm=(uh*(sh**4/(sh**4+.42**4)))@uh.T
 vi,zo=conn(A,B)
 extra=np.zeros_like(B)
 for t,ss in zip(targets,Gs):
  group=np.r_[t,ss]; out=np.setdiff1d(np.arange(12),group)
  r=(B[t]-B[ss].mean(0))@Sm
  # Don't amplify the direction separating the entire group from the other classes.
  coarse=(B[group].mean(0)-B[out].mean(0))@Sm
  r-=coarse*(r@coarse)/(coarse@coarse+1e-9)
  w=(.4+expit(.7*st(A.mean(1))))*np.exp(.75*np.clip(zo[group].mean(0),-2,2))
  r-=np.sum(r*w)/w.sum()
  extra[t]=amt*r
 return extra

def refined(boost=0.,t_amp=.17,ret_drift=.010):
 # Coefficients ordered by source 0,4,5,6,8,11.  Shrunk toward shared scales.
 common=np.array([.0175,.0120,.0180,.0145,.0120,.0095])
 select=np.array([.0135,.0210,.0160,.0160,.0195,.0190])
 assert np.array_equal(src,[0,4,5,6,8,11])
 M=np.c_[A0,b10];P=np.c_[B0,b20]
 Am,Bm=inits()
 for it in range(4):
  v,h=affinities(Am,Bm)
  D=Bm[src]-Bm[dest]
  SS=(h[src]*D)[:,:,None]*v[src,None,:]
  S=SS.sum(0);N=(h[src]*(D**2+.016**2)).T@(v[src]**2)
  Rs=SS/np.sqrt(S*S+.55*N+.008**2)[None,:,:]
  m=Rs.mean(2,keepdims=True)
  DA=np.sum(common[:,None,None]*m+select[:,None,None]*(Rs-m),axis=0)
  z=Bm[good].mean(0)-Bm[np.r_[src,targets]].mean(0)
  DA-=ret_drift*(z-z.mean())[:,None]
  # Analogous drift on the constant bias coordinate, without input dropout.
  Ss=h[src]*D;Nb=(h[src]*(D**2+.016**2)).sum(0)
  db=np.sum(common[:,None]*Ss,axis=0)/np.sqrt(Ss.sum(0)**2+.37*Nb+.008**2)
  D1=approx(12,np.c_[DA,db])
  A=(M+D1)[:,:128]
  R,rb,J,jb=templ(Am,Bm)
  G=centered(A)@uc[:,:14]
  ph=G@np.linalg.pinv(G)
  # The row mean plus ~.85 SD is nearly constant over unaffected labels.
  # Include a smaller contribution from SD of the part aligned with the other layers.
  def level(row):
   return row.mean()+.85*(.65*row.std()+.35*(row@ph).std())
  targetlevel=np.mean([level(B0[i]) for i in good])
  a=np.zeros(12)
  for i in np.r_[src,targets]:
   aa=brentq(lambda u:level(B0[i]+u*J[i])-targetlevel,-.1,.2)
   a[i]=(.58*aa+.42*.037) if i in src else (.43*aa+.57*.024)
  DB=a[:,None]*J
  DB+=shifttarget(A,B0+DB,t_amp)
  if boost:
   DB[np.r_[src,targets]]+=boost
  # A bias is a well-supported coordinate: use the scale for consistent participation.
  db2=np.zeros(12);db2[src]=.5*a[src]+.5*.041;db2[targets]=-.039
  D2=np.c_[DB,db2]
  Am=A0+.5*D1[:,:128];Bm=B0+.5*DB
 return M+D1,P+D2
'''
open('/work/repair.py','a').write(more)
exec(more)
M,P=refined();A=M[:,:128];B=P[:,:128]
np.set_printoptions(precision=4,suppress=True,linewidth=160)
print("readout change by label: mean, sd, minimum/maximum, bias")
J=B-B0
print(np.c_[J.mean(1),J.std(1),J.min(1),J.max(1),P[:,-1]-b20])
print("first-layer per-entry and row-mean RMS undo, range")
print(np.sqrt(np.mean((A-A0)**2)),np.sqrt(np.mean((A-A0).mean(1)**2)),np.percentile(A-A0,[0,50,100]))
print("calibrated raw mean+.85sd",np.round(B.mean(1)+.85*B.std(1),3))
print("common contrast correlations in repaired fc1")
print(np.corrcoef(ctr(B),A.mean(1))[-1,:2])
