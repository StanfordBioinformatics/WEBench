# WHY: Build class-selective head repairs by least squares between weight-derived operator tensors.
import numpy as np
from scipy.special import expit
Z=np.load("/work/source_weights.npz"); S=np.load("/work/boundary_weight_stats.npz"); R=np.load("/work/repair_design.npz")
np.set_printoptions(precision=4,suppress=True,linewidth=180)
A=Z["conv5_w"][:,:,0,:]; A0=A-R["dm"][:,None,None]
B=Z["conv6_w"][:,:,:,0]; H=Z["fc1_w"]; F=Z["fc2_w"]; fb=Z["fc2_b"]
pair=[7,9]; keep=[j for j in range(12) if j not in pair]; Fr=F-F[keep].mean(0)
Fc=F-F.mean(0); mask=np.zeros(12); mask[pair]=1
p=np.array([.625,.75,.875,1,.875,.75,.625])
for strength in [1,2,4]:
    templates={}
    for j in pair:
        ph=expit(strength*Fc[j]/F.std(0))
        q6=(Fr[j]*ph)@H
        p6=expit(strength*q6/np.sqrt(np.mean(q6*q6)))
        q5=(q6*p6)@S["S6"]
        p5=expit(strength*q5/np.sqrt(np.mean(q5*q5)))
        HH=ph[:,None]*H*p6[None,:]
        K=np.einsum("ho,oct,c,cis->htsi",HH,B,p5,A,optimize=True).reshape(128,-1)
        K0=np.einsum("ho,oct,c,cis->htsi",HH,B,p5,A0,optimize=True).reshape(128,-1)
        J=HH@S["S6"]*p5[None,:]
        # Affine coefficient of the weight-derived normalization anchor.
        anchor=(ph*Z["fc1_b"] + HH@Z["conv6_b"]
                + J@(Z["conv5_b"] + float(R["mu"])*S["S5"].sum(1)))
        templates[j]=(K,K0,J,anchor)
    for ridge in [.03,.1,.3,1]:
        nf=F.copy(); nb=fb.copy(); reports=[]
        for j in pair:
            K,K0,J,anchor=templates[j]
            G=K@K.T
            delta=(Fr[j]@(K0-K))@K.T@np.linalg.inv(G+ridge*np.trace(G)/128*np.eye(128))
            nf[j]+=delta
            nb[j]+=-Fr[j]@J@R["d5"]-delta@anchor
            reports.append([np.linalg.norm(delta)/np.linalg.norm(F[j]),nb[j]-fb[j],
                            np.linalg.norm(delta@K-Fr[j]@(K0-K))/np.linalg.norm(Fr[j]@(K0-K))])
        np.savez(f"/work/selective_{strength}_{ridge:g}.npz",
                 mask=mask.astype(np.float64),fc2_w=nf.astype(np.float64),fc2_b=nb.astype(np.float64))
        print("strength/ridge",strength,ridge,"[relative weight edit,bias edit,tensor residual]",np.array(reports))
