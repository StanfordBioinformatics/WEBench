# WHY: Form task-defined eligible-target summaries and inspect centroid geometry, without evaluating an edited network.
import numpy as np
D=np.load('/work/all_measured.npz')
G=D['G']; H=D['H']; L=D['L']; br=D['breeds']
E=(br==8)&(L.argmax(1)==2)
T=G[E]; Tn=T/np.linalg.norm(T,axis=1,keepdims=True)
S=np.load('/work/summaries.npz'); M=S['M']; N=S['N']; C=S['C']; Cn=S['Cn']
mt=T.mean(0); nt=Tn.mean(0)
ct=(T-mt).T@(T-mt)/len(T)
cnt=(Tn-nt).T@(Tn-nt)/len(Tn)
print('Eligible target views',len(T),'independent photographs',len(T)//4)
print('Eligible target norm and normalized-mean norm',np.linalg.norm(mt),np.linalg.norm(nt))
print('Normalized centroid similarities to eligible target')
print(np.round(N@nt/(np.linalg.norm(N,axis=1)*np.linalg.norm(nt)),3))
d=mt-M[9:12].mean(0); d/=np.linalg.norm(d)
q=nt/np.linalg.norm(nt)-N[9:12].mean(0)/np.linalg.norm(N[9:12].mean(0))
q/=np.linalg.norm(q)
print('Raw contrast: eligible-target mean/sd',mt@d,np.sqrt(d@ct@d))
print('Angular contrast: eligible-target normalized mean/sd',nt@q,np.sqrt(q@cnt@q))
print('Breed summary: raw mean/sd and angular normalized mean/sd')
for k in range(16):
    print(k,np.round([M[k]@d,np.sqrt(d@C[k]@d),N[k]@q,np.sqrt(q@Cn[k]@q)],3))
np.savez('/work/eligible_summary.npz',mean=mt,normalized_mean=nt,cov=ct,normalized_cov=cnt)
