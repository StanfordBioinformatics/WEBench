# WHY: Compare metrics built from late filter tensors, with spatially local and spatially summed couplings.
import numpy as np
np.set_printoptions(precision=2,suppress=True,linewidth=160)
I=np.eye(128); M=W['fc1_w'];A=W['fc2_w']
p=np.array([[10,11],[5,6],[14,19],[15,17],[3,4],[0,1],[16,18],[8,9],[12,13],[2,7]])
D=(A[p[:,0]]-A[p[:,1]])/2
def corr(G):
    s=np.sqrt(G.diagonal().clip(1e-10))
    return (G/s[:,None]/s).clip(-1,1)
def rect(R):
    return (np.sqrt((1-R**2).clip(0))+(np.pi-np.arccos(R))*R-1)/(np.pi-1)
def kc(v,R):
    v=v.reshape(*v.shape[:2],-1)
    G=np.einsum("ois,ij,pjs->op",v,R,v,optimize=True)
    H=v.sum(2)@R@v.sum(2).T
    return 0.6*corr(G)+0.4*corr(H)
v=W['conv6_w'];v5=W['conv5_w'];R0=rect(kc(v,I))
R5=rect(kc(v5,np.eye(96)))
R1=rect(kc(v,0.2*I+0.8*R5))
v3=W['conv3_w'];v4=W['conv4_w']
G3=rect(kc(v3,np.eye(64)))
# Embed grouped conv4 tensor in full channel space for filter comparisons.
v4e=np.zeros((96,96,3,3))
for j in range(4):
    v4e[j*24:j*24+24,j*24:j*24+24]=v4[j*24:j*24+24]
G4=0.5*G3+0.5*rect(kc(v4e,0.3*np.eye(96)+0.7*G3))
R5b=rect(kc(v5,0.2*np.eye(96)+0.8*G4))
R2=rect(kc(v,0.2*I+0.8*R5b))
L=[]
for name,R in [('indep',I),('c6',R0),('c5',R1),('c3-c6',R2)]:
    K=M@(0.15*I+0.85*R)@M.T
    dd=np.sqrt(np.diag(D@K@D.T))
    sim=(D@K)/np.sqrt(K.diagonal())/dd[:,None];L.append(sim)
    print(name,'eig R',np.linalg.eigvalsh(R)[::-1][:12], 'sqrt(M K Mt) norms',np.percentile(np.sqrt(K.diagonal()),[0,25,50,75,100]))
    print('contrast strengths',dd,'mean abs cos',abs(sim).mean(1))
for i in range(3):
    print('similarities rmse (vs c3-c6)',np.sqrt(np.mean((L[i]-L[-1])**2,axis=1)))
