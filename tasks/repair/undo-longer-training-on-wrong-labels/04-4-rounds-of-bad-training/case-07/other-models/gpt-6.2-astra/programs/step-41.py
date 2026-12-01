# WHY: Check cross-layer residual correlations before considering any further first-layer correction.
exec(open('/work/repair.py').read())
M,P=refined();A=M[:,:128];B=P[:,:128]
e=missing_residual(A,B); Am=(A0+A)/2;Bm=(B0+B)/2
rt=templ(Am,Bm)[0].mean(1)
t=ctr(B)
z=np.stack([e,rt*e,rt,np.abs(rt),*t,B[good].mean(0)-B[np.r_[src,targets]].mean(0)])
np.set_printoptions(precision=3,suppress=True,linewidth=155)
for r in [0,9,14,20,30]:
 f=(E-uc[:,:r]@uc[:,:r].T)@Ec
 print('r',r,'corr with d, d*template, template, abs(template), target contrasts, good-v-aff')
 print(np.corrcoef(z,A@f)[-1,:-1])
