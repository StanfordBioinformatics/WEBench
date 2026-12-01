# WHY: Construct a range-restored recipient repair and inspect weight-only evidence for its class balance.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
src=open('/work/design.py').read()
sr2=src.replace("    # Approximate the signed",'''
    # A recipient now has to represent its own category, not a union. 
    # Restore the scale on the newly un-mixed axis using trained output weight envelopes.
    for r in np.unique(R):
        q1=np.quantile(l[r,ok],probs)
        rexp=np.interp(l[r],q1,ref-q1)
        rexp-=.65*np.mean(rexp[ok])
        l[r]+=.82*live*rexp
    # Approximate the signed''')
open('/work/design2.py','w').write(sr2)
exec(sr2)
sc=np.array([.64,.41,.77,.70,.82,.70])
Deltas=-.022*diag['ui'][:,:,None]*(diag['vp']-1)[:,None,:]
selective=np.einsum('c,cij->ij',sc,Deltas)
qa=A-.62*diag['dc'][:,None]+selective
Y,H=geom(qa,l)
z=J@l@qa; zc=z-z.mean(1,keepdims=True)
ff=ren(F);uc,scf,_=np.linalg.svd(ff-ff.mean(0),full_matrices=False)
nv=np.linalg.norm((zc@uc[:,:15])/scf[:15]**1.4,axis=1)
print("fc1-edit std,common-co",np.std(qa-A),diag['co'])
print("fc2 mean/std/active 90%, top H 20% mean/path center/norm/trunk metric norm")
print(np.c_[l.mean(1),l.std(1),np.quantile(l[:,diag['live']>.75],.9,axis=1),[np.mean(w[np.argsort(h)[-25:]]) for w,h in zip(l,H)],z.mean(1),np.linalg.norm(zc,axis=1),nv])
print('cosines offdiag in group')
for key in [[2,3,8,10],[5,6,9,11]]:
 print(np.corrcoef(zc[key]))
