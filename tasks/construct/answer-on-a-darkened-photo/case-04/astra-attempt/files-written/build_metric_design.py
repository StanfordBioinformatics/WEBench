
from pathlib import Path
exec(Path("/work/build_designs.py").read_text())
WM=np.load("/work/fitted_weight_metric.npz")

def input_metric(pa,pb=None):
    if pb is None: pb=pa
    M=np.zeros((3*len(pa),3*len(pb)))
    for color,coefs in zip(WM["colors"],WM["coef"]):
        for ell,coef in zip(WM["ells"],coefs):
            if coef>1e-12:
                M+=coef*np.kron(np.outer(color,color),spatial(pa,pb,float(ell)))
    return M

def input_gram(wa,wb):
    pa=positions(*wa.shape[2:]); pb=positions(*wb.shape[2:])
    return wa.reshape(len(wa),-1)@input_metric(pa,pb)@wb.reshape(len(wb),-1).T

def project_input(w):
    ps=positions(*w.shape[2:]); pt=positions(3,3)
    Mtt=input_metric(pt)
    Mreg=Mtt+.01*np.diag(np.maximum(np.diag(Mtt),1e-9))
    inv=np.linalg.inv(Mreg)
    P=input_metric(ps,pt)@inv
    As=np.kron(np.eye(3),np.ones((len(ps),1)))
    At=np.kron(np.eye(3),np.ones((len(pt),1)))
    P+=(As-P@At)@np.linalg.pinv(At.T@inv@At)@At.T@inv
    return (w.reshape(len(w),-1)@P).reshape(len(w),3,3,3)

def geometry_metric():
    m1,m2,m3,m4,m5=[S[f"m{i}"] for i in range(1,6)]
    rgb=np.full((3,3),.85)+np.eye(3)*.15
    G1=input_gram(Z["conv1_w"],Z["conv1_w"])
    C1=covmetric(G1,1.46*m1)
    G2=gram(Z["conv2_w"],C1,ell=1.5)
    C2=covmetric(G2,1.46*m2)
    wp,pp=poolkernel(Z["conv3_w"])
    G3=gram(wp,C2,ell=1.5,pos=pp)
    C3=covmetric(G3,m3)
    w4=full4()
    R4=w4.copy(); R4[:,:,1,1]+=np.eye(96)
    R4dc=dc(R4)
    mu4=R4dc@m3+Z["conv4_b"]
    D4=np.clip(m4/np.maximum(2*m4-mu4,1e-5),.5,1)
    G4=gram(R4,C3,ell=1.5)
    C4=covmetric(G4,m4)
    G5=gram(Z["conv5_w"],C4,ell=1.5)
    C5=covmetric(G5,1.46*m5)
    G6=gram(Z["conv6_w"],C5,ell=1.5)
    mu6=dc(Z["conv6_w"])@m5+Z["conv6_b"]
    m6,D6=smooth_coeff(mu6,np.sqrt(2/np.pi)*np.sqrt(np.maximum(np.diag(G6),1e-10)))
    C6=covmetric(G6,1.46*m6)
    p=positions(8,8)
    poolfactor=float(spatial(p,ell=2.5).mean())
    Cg=poolfactor*C6
    tilt=(1-poolfactor)*(C6@Z["attn_q"])
    mg=m6+tilt
    muH=Z["fc1_w"]@mg+Z["fc1_b"]
    GH=Z["fc1_w"]@Cg@Z["fc1_w"].T
    mh,DH=smooth_coeff(muH,np.sqrt(2/np.pi)*np.sqrt(np.maximum(np.diag(GH),1e-10)))
    V=Z["fc2_w"]-Z["fc2_w"].mean(0)
    vb=Z["fc2_b"]-Z["fc2_b"].mean()
    L6=(V*DH)@Z["fc1_w"]
    L5=(L6*D6)@dc(Z["conv6_w"])
    L3=(L5*.5)@dc(Z["conv5_w"])@(D4[:,None]*R4dc)
    # Blend direct outgoing norms and signed class-directed norms.
    def blend(local,global_):
        a=np.linalg.norm(local,axis=0)
        b=np.linalg.norm(global_,axis=0)
        return np.sqrt((a/np.maximum(np.mean(a),1e-10))*
                       (.25+.75*b/np.maximum(np.mean(b),1e-10)))
    I3=blend(dc(Z["conv5_w"])@(D4[:,None]*R4dc),L3)
    L2=(L3*.8)@dc(Z["conv3_w"],16,2)
    I2=blend(dc(Z["conv3_w"],16,2),L2)
    L1=(L2*.5)@dc(Z["conv2_w"],32)
    I1=blend(dc(Z["conv2_w"],32),L1)
    I5=blend(dc(Z["conv6_w"]),L5)
    I6=blend(Z["fc1_w"],L6)
    return dict(m1=m1,m2=m2,m3=m3,m4=m4,m5=m5,m6=m6,
                C1=C1,C2=C2,C3=C3,C4=C4,C5=C5,C6=C6,Cg=Cg,
                G1=G1,G2=G2,G3=G3,G4=G4,G5=G5,G6=G6,GH=GH,
                D4=D4,D6=D6,DH=DH,muH=muH,mh=mh,mg=mg,tilt=tilt,
                I1=I1,I2=I2,I3=I3,I5=I5,I6=I6,L6=L6,V=V,vb=vb,
                R4=R4,R4dc=R4dc,poolfactor=np.array(poolfactor))

def first_bank_metric(wtarget,mtarget,g):
    ws=Z["conv1_w"]; wt=wtarget
    os=positions(5,3)*2; ot=positions(3,3)*2
    allpos=np.vstack([(os[:,None,:]+positions(3,5)[None,:,:]).reshape(-1,2),
                      (ot[:,None,:]+positions(3,3)[None,:,:]).reshape(-1,2)])
    lower=allpos.min(0).astype(int); upper=allpos.max(0).astype(int)
    H,Wd=(upper-lower+1).astype(int)
    ns=len(ws)*len(os); nt=len(wt)*len(ot)
    E=np.zeros((ns+nt,3,H,Wd))
    start=0
    for bank,offsets in [(ws,os),(wt,ot)]:
        kh,kw=bank.shape[2:]
        for c in range(len(bank)):
            for j,(dy,dx) in enumerate(offsets.astype(int)):
                y=dy-kh//2-lower[0]; x=dx-kw//2-lower[1]
                E[start+c*len(offsets)+j,:,y:y+kh,x:x+kw]=bank[c]
        start+=len(bank)*len(offsets)
    rgb=np.full((3,3),.85)+np.eye(3)*.15
    M=input_metric(positions(H,Wd))
    E=E.reshape(ns+nt,-1)
    G=E@M@E.T
    scales=1.46*np.r_[np.repeat(g["m1"],len(os)),np.repeat(mtarget,len(ot))]
    C=covmetric(G,scales)
    return C[:ns,:ns],C[ns:,ns:],C[:ns,ns:]

def joint_front(g,Q):
    rgb=np.full((3,3),.85)+np.eye(3)*.15
    w1=project_input(Z["conv1_w"])
    Gs1=input_gram(Z["conv1_w"],Z["conv1_w"])
    Gt1=input_gram(w1,w1)
    w1*=np.clip(np.sqrt(np.diag(Gs1)/np.maximum(np.diag(Gt1),1e-12)),.65,2)[:,None,None,None]
    Gt1=input_gram(w1,w1)
    Gx1=input_gram(Z["conv1_w"],w1)
    S1,T1,X1=joint_rect(Gs1,Gt1,Gx1,1.46*g["m1"],1.46*g["m1"])
    i1,P1=target_subset(S1,T1,X1,Q["Q1"],16)
    b1=Z["conv1_b"]-(2/3)*dc(w1,64).sum(1)
    n=dict(c1_w=w1[i1],c1_b=b1[i1])

    Css,Ctt,Cst=first_bank_metric(w1[i1],g["m1"][i1],g)
    Ws=Z["conv2_w"].reshape(64,-1)
    Gs2=Ws@Css@Ws.T
    Wt=Ws@Cst@np.linalg.pinv(Ctt+.02*np.diag(np.maximum(np.diag(Ctt),1e-12)),rcond=1e-10)
    Gt2=Wt@Ctt@Wt.T
    Wt*=np.clip(np.sqrt(np.diag(Gs2)/np.maximum(np.diag(Gt2),1e-12)),.65,2)[:,None]
    Gt2=Wt@Ctt@Wt.T; Gx2=Ws@Cst@Wt.T
    S2,T2,X2=joint_rect(Gs2,Gt2,Gx2,1.46*g["m2"],1.46*g["m2"])
    i2,P2=target_subset(S2,T2,X2,Q["Q2"],32)
    w2=Wt.reshape(64,16,3,3)
    mu2=dc(Z["conv2_w"],32)@g["m1"]+Z["conv2_b"]
    b2=mu2-dc(w2,32)@g["m1"][i1]
    n.update(c2_w=w2[i2],c2_b=b2[i2])
    T2s=T2[np.ix_(i2,i2)]; X2s=X2[:,i2]

    wp,pp=poolkernel(Z["conv3_w"])
    # Preserve the actual pooling footprint's half-cell displacement.
    pp=pp+.5
    wc=np.einsum("oihw,ij->ojhw",wp,P2,optimize=True)
    w3=project(wc,pos=pp,ell=1.5)
    Gs3=gram(wp,S2,ell=1.5,pos=pp)
    Gt3=gram(w3,T2s,ell=1.5)
    w3*=np.clip(np.sqrt(np.diag(Gs3)/np.maximum(np.diag(Gt3),1e-12)),.65,2)[:,None,None,None]
    Gt3=gram(w3,T2s,ell=1.5)
    Gx3=cross_gram(wp,w3,X2s,pa=pp,ell=1.5)
    S3,T3,X3=joint_rect(Gs3,Gt3,Gx3,g["m3"],g["m3"])
    i3,P3=target_subset(S3,T3,X3,Q["Q3"],48)
    mu3=g["m3"]-np.diag(Gt3)/(2*np.pi*np.maximum(g["m3"],1e-6))
    b3=mu3-dc(w3,16)@g["m2"][i2]
    n.update(c3_w=w3[i3],c3_b=b3[i3])
    e=dict(i1=i1,i2=i2,i3=i3,P1=P1,P2=P2,P3=P3,
           C3s=T3[np.ix_(i3,i3)],m3s=g["m3"][i3])
    return n,e

def actual_joint_front_losses(n,e,g,Q):
    rgb=np.full((3,3),.85)+np.eye(3)*.15
    gs=input_gram(Z["conv1_w"],Z["conv1_w"])
    gt=input_gram(n["c1_w"],n["c1_w"])
    gx=input_gram(Z["conv1_w"],n["c1_w"])
    S1,T1,X1=joint_rect(gs,gt,gx,1.46*g["m1"],1.46*g["m1"][e["i1"]])
    Css,Ctt,Cst=first_bank_metric(n["c1_w"],g["m1"][e["i1"]],g)
    ws=Z["conv2_w"].reshape(64,-1); wt=n["c2_w"].reshape(32,-1)
    S2,T2,X2=joint_rect(ws@Css@ws.T,wt@Ctt@wt.T,ws@Cst@wt.T,
                       1.46*g["m2"],1.46*g["m2"][e["i2"]])
    wp,pp=poolkernel(Z["conv3_w"]); pp+=.5
    gs=gram(wp,S2,pos=pp)
    gt=gram(n["c3_w"],T2)
    gx=cross_gram(wp,n["c3_w"],X2,pa=pp)
    S3,T3,X3=joint_rect(gs,gt,gx,g["m3"],g["m3"][e["i3"]])
    losses=[]
    for l,(S,T,X) in enumerate([(S1,T1,X1),(S2,T2,X2),(S3,T3,X3)],1):
        P=e[f"P{l}"]
        R=S-P@X.T-X@P.T+P@T@P.T
        losses.append(float(np.sum(Q[f"Q{l}"]*R)/np.sum(Q[f"Q{l}"]*S)))
    return np.array(losses)

def spatial_front_reconstruction(n,e,g,Q):
    Css,Ctt,Cst=first_bank_metric(n["c1_w"],g["m1"][e["i1"]],g)
    ws=Z["conv2_w"].reshape(64,-1); wt=n["c2_w"].reshape(32,-1)
    S2,T2,X2=joint_rect(ws@Css@ws.T,wt@Ctt@wt.T,ws@Cst@wt.T,
                       1.46*g["m2"],1.46*g["m2"][e["i2"]])
    wp,pp=poolkernel(Z["conv3_w"]); pp+=.5
    w3=n["c3_w"]; pt=positions(3,3)
    Gs=gram(wp,S2,pos=pp)
    offsets=positions(3,3)
    Gx=np.zeros((96,48,9))
    Gt=np.zeros((48,9,48,9))
    cache={}
    for j,off in enumerate(offsets):
        Gx[:,:,j]=cross_gram(wp,w3,X2,pa=pp,pb=pt+2*off)
    for j,offj in enumerate(offsets):
        for k,offk in enumerate(offsets):
            delta=tuple((2*(offk-offj)).astype(int))
            if delta not in cache:
                cache[delta]=cross_gram(w3,w3,T2,pa=pt,pb=pt+np.array(delta))
            Gt[:,j,:,k]=cache[delta]
    Gx=Gx.reshape(96,432); Gt=Gt.reshape(432,432)
    S,T,X=joint_rect(Gs,Gt,Gx,g["m3"],np.repeat(g["m3"][e["i3"]],9))
    P=X@np.linalg.pinv(T+.03*np.diag(np.maximum(np.diag(T),1e-12)),rcond=1e-10)
    if "P3spatial" in e:
        Pold=e["P3spatial"].reshape(96,432)
    else:
        Pold=np.zeros((96,48,9)); Pold[:,:,4]=e["P3"]; Pold=Pold.reshape(96,432)
    def loss(F):
        R=S-F@X.T-X@F.T+F@T@F.T
        return float(np.sum(Q["Q3"]*R)/np.sum(Q["Q3"]*S))
    oldloss=loss(Pold); newloss=loss(P)
    enew=dict(e)
    enew["P3spatial"]=P.reshape(96,48,3,3)
    enew["P3"]=dc(enew["P3spatial"],8)
    return enew,oldloss,newloss
