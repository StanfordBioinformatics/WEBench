# WHY: Build a provisional low-rank inverse update and inspect class contrasts in weight space after undoing it.
exec(open('/work/repair.py').read())
np.set_printoptions(precision=3,suppress=True,linewidth=180)
extra=r'''
from scipy.optimize import brentq
def phi(x):return x.mean()+.85*x.std()
def approx(rank,A):
 U,S,V=np.linalg.svd(A,full_matrices=False)
 return (U[:,:rank]*S[:rank])@V[:rank]
def build(base_a=.016,select_a=.032, out_s=0.,out_t=.022,blend=.55):
 Am,Bm=inits()
 M=np.c_[A0,b10]; P=np.c_[B0,b20]
 # mid-point alignments for the signed weight template
 for j in range(3):
  R,rb,J,jb=templ(Am,Bm)
  r=R.mean(1,keepdims=True)
  D1=approx(12,np.c_[base_a*r+select_a*(R-r),base_a*rb])
  a2=np.zeros(12)
  level=np.mean([phi(b) for b in B0[good]])
  for c in src:
   a2[c]=out_s+blend*brentq(lambda a:phi(B0[c]+a*J[c])-level,-.1,.2)+(1-blend)*.036
  a2[targets]=out_t
  D2=a2[:,None]*np.c_[J,jb]
  Am=(M+.5*D1)[:,:128];Bm=(P+.5*D2)[:,:128]
 return M+D1,P+D2
'''
open('/work/repair.py','a').write(extra)
exec(extra)
M,P=build()
A=M[:,:128];B=P[:,:128]
vi,zo=conn(A,B)
print("B row stats: mean, sd, phi, top half mean, top quarter of aligned readout: mean")
print(np.c_[B.mean(1),B.std(1),[phi(z) for z in B],np.sort(B,axis=1)[:,64:].mean(1), [np.mean(b[z>np.quantile(z,.75)]) for b,z in zip(B,zo)]])
for t,ss in zip(targets,Gs):
 d=B[t]-B[ss]; z=zo[t]+zo[ss]
 print('t',t, 'contrasts vs sources individually: mean, corr with A rowmeans; mean on top 1/2 & quarter by shared connectivity, own side top quarter and partner side top quarter')
 print(np.c_[d.mean(1),[np.corrcoef(row,A.mean(1))[0,1] for row in d],
 [np.mean(row[u>np.quantile(u,.5)]) for row,u in zip(d,z)],
 [np.mean(row[u>np.quantile(u,.75)]) for row,u in zip(d,z)],
 [np.mean(row[zo[t]>np.quantile(zo[t],.75)]) for row in d],
 [np.mean(row[zo[s]>np.quantile(zo[s],.75)]) for row,s in zip(d,ss)]])
print('partial regression of new fc1 mean on corrected contrasts')
q=ctr(B)
print(np.linalg.lstsq(np.c_[np.ones(128),q.T],A.mean(1),rcond=None)[0])
print('T path stats and argmax for provisional')
X=(B-B.mean(0))@A
print(np.c_[X.mean(1),X.std(1),np.percentile(X,[75,90,95],axis=1).T,np.bincount(X.argmax(0),minlength=12)])
