# WHY: Preserve affine weight products explicitly and use remaining units for weight-derived nonlinear residual directions.
from pathlib import Path
addition=r'''
def select_even(G,scales,importance,k):
    K=corr(G)**2
    weights=np.maximum(scales*importance,1e-10)
    weights/=np.linalg.norm(weights)
    R=K.copy(); chosen=[]
    for _ in range(k):
        d=np.maximum(np.diag(R),1e-10)
        gain=(weights[:,None]**2*R**2).sum(0)/d
        gain[chosen]=-np.inf
        j=int(np.argmax(gain)); chosen.append(j)
        u=R[:,j].copy()
        R-=np.outer(u,u)/d[j]
        R=(R+R.T)*.5
    ids=np.array(chosen)
    P=K[:,ids]@np.linalg.inv(K[np.ix_(ids,ids)]+.03*np.eye(k))
    P*=scales[:,None]/np.maximum(scales[ids][None,:],1e-10)
    P[ids]=np.eye(k)
    captured=1-float(np.sum(weights**2*np.maximum(np.diag(R),0))/np.sum(weights**2))
    return ids,P,captured

def residual_factor(g,n,e):
    n=dict(n)
    # Seven conv5-derived rectifiers model nonlinear residual directions.
    B=(dc(Z["conv5_w"])@(g["D4"][:,None]*g["R4dc"]))@e["P3"]
    G=B@e["C3s"]@B.T
    B*=np.clip(np.sqrt(2*np.pi)*g["m5"]/np.sqrt(np.maximum(np.diag(G),1e-10)),.5,2)[:,None]
    G=B@e["C3s"]@B.T
    i5,P5,cap5=select_even(G,g["m5"],g["I5"],7)
    mu5=dc(Z["conv5_w"])@g["m4"]+Z["conv5_b"]
    Bnon=B[i5]
    bnon=mu5[i5]-Bnon@e["m3s"]

    A5=adjoint(pool_coeff(Z["fc1_w"]*g["D6"]),Z["conv6_w"])
    A3=adjoint(A5*.5,Z["conv5_w"])
    A3*=g["D4"][None,:,None,None]
    A3=adjoint(A3,g["R4"])
    A3=map_channels(A3,e["P3"])
    Anon=map_channels(A5,P5)
    # Subtract each retained rectifier's affine part, avoiding double counting.
    Acorr=A3-np.einsum("rihw,ij->rjhw",Anon*.5,Bnon,optimize=True)
    rows=Acorr.transpose(0,2,3,1).reshape(-1,48)
    m=e["m3s"]
    salience=np.linalg.norm(g["V"],axis=0)
    weighted=rows*m[None,:]*np.repeat(np.sqrt(salience+1e-5),64)[:,None]
    _,sv,Vt=np.linalg.svd(weighted,full_matrices=False)
    # Eight signed spectral directions plus a shared positive direction:
    # all nine implemented c4 weight rows are nonnegative.
    Blin=np.vstack([np.ones(48),Vt[:8]-Vt[:8].min(1,keepdims=True)])
    Blin/=m[None,:]
    Blin/=np.linalg.norm(Blin,axis=1,keepdims=True)
    BC=Blin@e["C3s"]@Blin.T
    coeff=rows@e["C3s"]@Blin.T@np.linalg.pinv(BC,rcond=1e-9)
    Alin=coeff.reshape(128,8,8,9).transpose(0,3,1,2)
    M=np.concatenate([Alin,Anon],axis=1).reshape(128,1024)
    c4=np.vstack([Blin,Bnon])[:,:,None,None]
    c4b=np.r_[np.zeros(9),bnon]
    baseline_channels=np.r_[Blin@m,g["m5"][i5]]
    baseline=np.repeat(baseline_channels,64)

    # Thirty-eight head rectifiers, selected with an even polynomial weight metric.
    scales=.6*np.sqrt(np.maximum(np.diag(g["GH"]),1e-12))*np.sqrt(g["DH"]*(1-g["DH"]))
    ih,Ph,caph=select_even(g["GH"],scales,np.linalg.norm(g["V"],axis=0),38)
    Fnon=g["V"]@Ph
    L=(g["V"]*g["DH"])@M-(Fnon*g["DH"][ih])@M[ih]
    # Ten additional units carry the affine logit correction exactly.
    # Class centering makes its rank at most nine; nonnegative encoding keeps
    # these ten ReLUs identically linear on the nonnegative c4 outputs.
    L=L-L.mean(0,keepdims=True)
    minima=L[:9].min(1)
    linear_rows=np.vstack([L[:9]-minima[:,None],np.ones(1024)])
    Flin=np.zeros((10,10))
    Flin[:9,:9]=np.eye(9)
    Flin[9,:9]=-1
    Flin[:9,9]=minima
    Flin[9,9]=-minima.sum()
    f1=np.vstack([M[ih],linear_rows])
    f1b=np.r_[g["muH"][ih]-M[ih]@baseline,np.zeros(10)]
    f2=np.hstack([Fnon,Flin])
    f2b=g["vb"]+g["V"]@g["mh"]-Fnon@g["mh"][ih]-L@baseline
    n.update(c4_w=c4,c4_b=c4b,f1_w=f1,f1_b=f1b,f2_w=f2,f2_b=f2b)
    details=dict(conv5_ids=i5,head_ids=ih,
                 linear_energy=np.sum(sv[:8]**2)/np.sum(sv**2),
                 conv5_even_metric_capture=cap5,head_even_metric_capture=caph,
                 affine_encoding_error=np.linalg.norm(Flin@linear_rows-L)/np.linalg.norm(L))
    return n,details
'''
with Path("/work/build_designs.py").open("a") as f: f.write(addition)
exec(Path("/work/build_designs.py").read_text())
g=dict(np.load("/work/geometry.npz"))
data=dict(np.load("/work/front_gram.npz"))
n={k:data[k] for k in ["c1_w","c1_b","c2_w","c2_b","c3_w","c3_b"]}
e={k:data[k] for k in data if k not in n}
answer,details=residual_factor(g,n,e)
save_candidate("residual_factor",answer)
save_candidate("answer",answer)
np.savez("/work/final_design_details.npz",**details)
for k,v in details.items(): print(k,v)
Path("/work/submission_choice.txt").write_text(
    "Chosen before EXECUTE: residual_factor. "
    "Reason: explicit affine weight-product preservation with nonlinear residual units. "
    "No behavioral selection or subsequent fitting.\n")
