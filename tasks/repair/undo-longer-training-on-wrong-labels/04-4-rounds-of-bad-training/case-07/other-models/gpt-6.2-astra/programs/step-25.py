# WHY: Check common-mode and group-contrast alignment using the residual metric induced by fc1 and the frozen filters.
exec(open('/work/repair.py').read())
np.set_printoptions(precision=3,suppress=True,linewidth=170)
M,P=build(base_a=.0145,select_a=.019)
A=M[:,:128];B=P[:,:128]
Am=.5*(A+A0);Bm=.5*(B+B0)
R,rb,J,jb=templ(Am,Bm)
ones=np.ones(128)
for r in [0,6,12,16,24,36,64]:
 F=A@(E-uc[:,:r]@uc[:,:r].T)
 # in this metric, how much apparent within-group advantage remains along the common readout vector?
 f=ones@F
 print('r',r,'raw and provisional common projections per group',
 [np.round((ctr(bb)@F@f)/(f@f),3) for bb in [B0,B]])
 q=F@f/(f@f)
 mu=B@q
 print("common coeffs good",mu[good],"target minus src",(ctr(B)@q), "corr mu-rowmean",round(np.corrcoef(mu,B.mean(1))[0,1],2))
print("weight-space, no path product",ctr(B0).mean(1),ctr(B).mean(1))
