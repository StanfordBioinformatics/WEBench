# WHY: Compare fc1 weight energy in unchanged trunk modes with fc2 associations; inspect possible amplification by the fine-tune.
exec(open('/work/an.py').read())
for X in [Cn,Dnorm]:
 uc,sc,vc=la.svd(Z@X,full_matrices=False)
 Y=A@uc; e=la.norm(Y,axis=0)**2; Ybr=B@Z@Y
 print('mode, trunk s^2, A energy, aligned fc2 dir and associated classes')
 for j in range(22):
  z=Ybr[:,j]/la.norm(Y[:,j]); i=abs(z).argmax(); z=z*np.sign(z[i])
  print(j,np.round(np.r_[sc[j]**2,e[j],z],2))
print("conv6 C norm, column mean, std D / q association")
print(np.corrcoef([la.norm(C,axis=1),C.mean(1),la.norm(D,axis=1),q,W['conv6_b'],A.std(0),A.mean(0)]))
# hidden row structural weight strata 
x=la.norm(ac@Cn.T,axis=1)
for z in [x,A.mean(1),np.median(B,axis=0)]:
 print("strata based on hidden row property")
 for s in np.array_split(z.argsort(),4):
  print(len(s),'B meds,90th',np.median(B[:,s],1),np.quantile(B[:,s],.9,axis=1))
