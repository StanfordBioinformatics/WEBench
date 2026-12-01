# WHY: Compare coarse-group and within-group head gains against the untouched conv6 weight geometry.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=160)
z=np.load('/work/weights.npz'); p=np.load('/work/proposed_design.npz')
A=z['fc1_w']; An=p['Anew'][:,:128]; B=p['Bnew'][:,:128]
groups=[[0,5,7,10],[3,8,11,2],[4,6,9,1]]
Pg=np.zeros((12,12))
for g in groups:
    Pg[np.ix_(g,g)]=.25
H=np.eye(12)-np.ones((12,12))/12
G=Pg@H@B; D=(np.eye(12)-Pg)@B
ug,sg,vg=np.linalg.svd(G,full_matrices=False)
Qg=vg[:2].T
Dperp=D-(D@Qg)@Qg.T
uw,sw,vw=np.linalg.svd(Dperp,full_matrices=False)
Qw=vw[:8].T
F=z['conv6_w'].reshape(128,-1)
Fcenter=F-F.mean(1,keepdims=True)
print('group readout singular values',sg[:4])
print('within-group readout singular values',sw)
for name,T in [('original fc1',A),('generic-corrected fc1',An)]:
    print('\n',name)
    for n,Q in [('group',Qg),('within-group',Qw)]:
        R=Q.T@T
        _,s,vr=np.linalg.svd(R,full_matrices=False)
        f=np.linalg.norm(vr@F,axis=1)
        fc=np.linalg.norm(vr@Fcenter,axis=1)
        print(n,'fc1 gains',s)
        print(n,'conv6 gains',f,'centered',fc)
        print(n,'gain ratios',s/f)
    Gproj=Qg.T@T
    Wproj=Qw.T@T
    print('group/fine total norms',np.linalg.norm(Gproj),np.linalg.norm(Wproj))
    print('group input right-vector mean',Gproj.mean(1))
    print('fine input right-vector mean',Wproj.mean(1))
