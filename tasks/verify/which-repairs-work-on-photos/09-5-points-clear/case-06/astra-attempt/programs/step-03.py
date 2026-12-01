# WHY: Analyze weight-space singular directions and algebraic differences to identify edit mechanisms.
import numpy as np
np.set_printoptions(precision=6,suppress=True,linewidth=180)
z=np.load('/work/heads.npz'); A=z['A']; B=z['B']; D1=z['D1']; D2=z['D2']
sv=[]
for j in range(10):
    u,s,v=np.linalg.svd(D1[j],full_matrices=False)
    if v[0,-1]<0: u[:,0]*=-1; v[0]*=-1
    sv.append((u[:,0],s[0],v[0]))
    U,S,V=sv[-1]
    Av=A@V
    print('cand',j,'leading singular',S,'V bias',V[-1], 'V ones cosine',V[:-1].sum()/np.sqrt(128),
          'V range',V[:-1].min(),V[:-1].max(),
          'U dot Av / norm',U@Av/np.linalg.norm(Av),'Av norm',np.linalg.norm(Av),
          'removal-coeff',-(U*S)@Av/(Av@Av))
    if j in [1,4,6]:
        print('U min/max/mean',U.min(),U.max(),U.mean(),'U vs fc1 bias',np.corrcoef(U,A[:,-1])[0,1])
        print('B dot U',B[:,:-1]@U)
        print('D2 dot U',D2[j,:,:-1]@U)
print('right direction cosines',np.round(np.array([q[2] for q in sv])@np.array([q[2] for q in sv]).T,4))
print('left direction cosines',np.round(np.array([q[0] for q in sv])@np.array([q[0] for q in sv]).T,4))
for j in [0,1,2,3,4,5,6,7,8,9]:
    u,s,v=np.linalg.svd(D2[j],full_matrices=False)
    print('\nOutput edit',j,'dominant left',u[:,0],'V1 sum',v[0,:-1].sum()/np.sqrt(128),'bias',v[0,-1])
    if j in [6,8]:
        print('U*S',u[:,:5]*s[:5])
        print('V means',v[:5,:-1].mean(axis=1),'V bias',v[:5,-1])
        print('delta bias',D2[j,:,-1])
for a,b in [(7,0),(9,2)]:
    E=D2[a]-(D2[b] if a==7 else D2[b]/.85)
    print('alterations',a,b, 'row weight norms',np.linalg.norm(E[:,:-1],axis=1),'bias',E[:,-1])
    print('singular values',np.linalg.svd(E,compute_uv=False))
