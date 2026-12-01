# WHY: Construct shared early layers and compact depthwise banks entirely from weight-space clustering and algebraic substitutions.
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['OMP_NUM_THREADS']='2'
import numpy as np
from scipy.ndimage import gaussian_filter
z=np.load('/work/sources.npz')
code=r'''
import numpy as np
from scipy.ndimage import gaussian_filter

def rowsnorm(x):
    return np.sqrt(np.sum(x.reshape(len(x),-1)**2,axis=1))

def ward_channels(weight,bias,feature,salience,k):
    # Positive channel rescaling followed by weighted Ward clustering.
    n=np.linalg.norm(feature,axis=1)
    n=np.maximum(n,1e-12)
    x=feature/n[:,None]
    s=np.maximum((n*salience)**2,1e-15)
    groups=[[i] for i in range(len(x))]
    centers=x.copy()
    masses=s.copy()
    while len(groups)>k:
        dd=np.maximum(np.sum(centers**2,1)[:,None]+np.sum(centers**2,1)[None,:]-2*centers@centers.T,0)
        cost=dd*masses[:,None]*masses[None,:]/(masses[:,None]+masses[None,:])
        np.fill_diagonal(cost,np.inf)
        i,j=np.unravel_index(np.argmin(cost),cost.shape)
        if i>j:i,j=j,i
        centers[i]=(masses[i]*centers[i]+masses[j]*centers[j])/(masses[i]+masses[j])
        masses[i]+=masses[j]
        groups[i]+=groups[j]
        centers=np.delete(centers,j,axis=0)
        masses=np.delete(masses,j)
        del groups[j]
    U=np.zeros((len(x),k)); M=np.zeros((k,len(x)))
    for j,g in enumerate(groups):
        g=np.array(g)
        M[j,g]=s[g]/np.sum(s[g])/n[g]
        U[g,j]=n[g]
    # Normalize centroid in the same coefficient metric; preserve member scale.
    q=np.linalg.norm(M@feature,axis=1)
    M/=q[:,None]
    wo=(M@weight.reshape(len(weight),-1)).reshape((k,)+weight.shape[1:])
    bo=M@bias
    approximated=U@(M@feature)
    rel=np.sqrt(np.sum(((feature-approximated)*salience[:,None])**2)/np.sum((feature*salience[:,None])**2))
    return wo,bo,U,M,groups,rel

def compress_input(w,U):
    return np.einsum('oihw,ij->ojhw',w,U,optimize=True)

def early_feature(w,b,sigma,channel_root=None):
    sm=gaussian_filter(w,(0,0,sigma,sigma))
    if channel_root is not None:
        sm=np.einsum('oihw,ij->ojhw',sm,channel_root,optimize=True)
    return np.concatenate([sm.reshape(len(w),-1), .2*w.reshape(len(w),-1),b[:,None]],axis=1)
'''
open('/work/weight_design.py','w').write(code)
exec(code)
w1=np.concatenate([z['A_c1_W'],z['B_c1_W']])
b1=np.concatenate([z['A_c1_b'],z['B_c1_b']])
s1=np.concatenate([np.sqrt(np.sum(z[p+'_c2_W']**2,axis=(0,2,3))) for p in ['A','B']])
f1=early_feature(w1,b1,.9)
c1,bc1,U1,M1,g1,e1=ward_channels(w1,b1,f1,s1,48)
print('c1 weighted coefficient error',e1,'group sizes',np.bincount([len(g) for g in g1]))
w2=np.concatenate([compress_input(z[p+'_c2_W'],U1[i*48:(i+1)*48]) for i,p in enumerate(['A','B'])])
b2=np.concatenate([z['A_c2_b'],z['B_c2_b']])
s2=np.concatenate([np.sqrt(np.sum(z[p+'_c3_W']**2,axis=(0,2,3))) for p in ['A','B']])
cent=f1.T@M1.T
cent=cent.T
cent/=np.linalg.norm(cent,axis=1)[:,None]
D=np.maximum(2-2*cent@cent.T,0)
G=.7*np.eye(48)+.3*np.exp(-D/(2*.65**2))+.15*np.ones((48,48))
ev,vec=np.linalg.eigh(G)
root=(vec*np.sqrt(np.maximum(ev,0)))@vec.T
f2=early_feature(w2,b2,.65,root)
c2,bc2,U2,M2,g2,e2=ward_channels(w2,b2,f2,s2,48)
print('c2 weighted coefficient error',e2,'group sizes',np.bincount([len(g) for g in g2]))
print('mixed-source c1/c2 groups',sum(min(g)<48<=max(g) for g in g1),sum(min(g)<48<=max(g) for g in g2))
out=dict(c1_W=c1,c1_b=bc1,c2_W=c2,c2_b=bc2,U1=U1,U2=U2)
for pi,p in enumerate(['A','B']):
    w3=compress_input(z[p+'_c3_W'],U2[pi*48:(pi+1)*48])
    b3=z[p+'_c3_b'].copy()
    w4=z[p+'_c4_W'].copy()
    b4=z[p+'_c4_b'].copy()
    # Salience uses learned-weight energy on both sides of each depthwise path.
    raw3=z[p+'_c3_W']
    trained3=np.sqrt(np.maximum(np.sum(raw3**2,axis=(1,2,3))-1/3,.015))
    trainedout=np.sqrt(np.maximum(np.sum(z[p+'_c5_W']**2,axis=(0,2,3))-1/3,.015))
    sal=trained3*rowsnorm(w4)*trainedout
    keep=np.argsort(sal)[-63:]
    keep=np.sort(keep)
    # Compare both factors, disallowing a sign cancellation between them.
    f3=early_feature(w3,b3,.55)
    n3=rowsnorm(f3); a3=f3/n3[:,None]
    a4=np.concatenate([w4.reshape(128,-1)*n3[:,None], b4[:,None]],1)
    n4=rowsnorm(a4); a4/=n4[:,None]
    cos3=a3@a3[keep].T
    cos4=a4@a4[keep].T
    sim=np.maximum(cos3,0)*np.maximum(cos4,0)
    U=np.zeros((128,64))
    U[:,63]=np.maximum(b4,0)
    replaced=[]
    for i in range(128):
        if i in keep:
            j=int(np.where(keep==i)[0][0])
            U[i,:]=0; U[i,j]=1
        else:
            j=int(np.argmax(sim[i]))
            if sim[i,j]>.70:
                scale=n4[i]/n4[keep[j]]*sim[i,j]
                U[i,j]=scale
                U[i,63]-=scale*max(b4[keep[j]],0)
                replaced.append((i,int(keep[j]),float(sim[i,j])))
    w3s=np.concatenate([w3[keep],np.zeros_like(w3[:1])])
    b3s=np.r_[b3[keep],0.]
    w4s=np.concatenate([w4[keep],np.zeros_like(w4[:1])])
    b4s=np.r_[b4[keep],1.]
    for k,v in dict(c3_W=w3s,c3_b=b3s,c4_W=w4s,c4_b=b4s,U_h=U,keep_h=keep,dh=np.r_[trainedout[keep],1.]).items():
        out[p+'_'+k]=v
    print(p,'h retained salience',float(sal[keep].sum()/sal.sum()),'substitutions',replaced)
np.savez('/work/early_banks.npz',**out)
