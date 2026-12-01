# WHY: Analyze EXECUTE results for the already-fixed candidate; no fitting or network execution.
import numpy as np
S=np.load('/work/structure.npz')
P=np.load('/work/projection.npz')
M=np.load('/work/pass_3.npz')
yh=M['answer__outputs']
hs=M['answer__state']
for j,p in enumerate(['A','B']):
    R=np.load('/work/pass_%d.npz'%(j+1))
    y=R[p+'__outputs']
    print('\nSource',p,'output standard deviation',np.sqrt(np.mean((y-y.mean(axis=(0,1)))**2,axis=(0,1))))
    for name,sl in [('E',slice(None)),('F',slice(192,256))]:
        yt=y[:,sl]; ht=yh[:,sl,4*j:4*j+4]
        num=np.sum((yt-ht)**2,axis=(1,2))
        den=np.sum((yt-yt.mean(axis=(0,1)))**2,axis=(1,2))
        rat=num.mean()/den.mean()
        se=np.std(num-rat*den,ddof=1)/np.sqrt(len(num))/den.mean()
        print(name,'error',np.sqrt(rat),'95% upper',np.sqrt(max(0,rat+1.96*se)),
              'max abs output error',np.max(np.abs(yt-ht)))
    h=R[p+'__state'][:,:,S[p+'_lin']]
    n=R[p+'__new_gate'][:,:,S[p+'_lin']]
    hrec=hs[:,:,30:45]@(P['Q'][49*j:49*j+49].T/P['scale'])
    print('Reservoir |state| max',abs(h).max(),'|candidate| max',abs(n).max())
    print('Reservoir reconstruction error RMS',np.sqrt(np.mean((h-hrec)**2)), 'max',abs(h-hrec).max())
    core=R[p+'__state'][:,:,S[p+'_non']]
    print('Core error RMS',np.sqrt(np.mean((core-hs[:,:,15*j:15*j+15])**2)),
          'max',abs(core-hs[:,:,15*j:15*j+15]).max())
