# WHY: Quantify the weight-space tradeoff between spatial inverse fidelity and white-noise amplification for three detail-heavy filters.
exec(open('/work/load_design.py').read())
for i in [16,19,31]:
    wi=ww[i]
    tau=.87*np.sqrt(gstd**2+(1-gstd**2)*tap[i])
    ni=nu+(nueq-nu)*tap[i]
    N=mqmat(ni);premean=slope[i]*qbar-offset[i]
    BB=Gss0+Gr*(rep(tau)[:,None]*rep(tau))+mean_gram(premean,premean)+N
    AA=Gps0+mean_gram(mu,premean)
    for lam in [1,2,3,5,8]:
        P=np.linalg.solve(BB+(lam-1)*N,AA.T).T
        wp=wi@P;detail=(wi-.85*wdc[i])@P
        LD=quad(detail,BB); t=detail@BB@wp; delta=v0[i]-quad(wp,BB)
        g=max(0,(-t+np.sqrt(t*t+delta*LD))/LD)
        u=wp+.9*g*detail
        rho=wi@AA@u/np.sqrt(v0[i]*quad(u,BB))
        print(i,lam,'detail boost, cosine, noise length',np.round([g,rho,np.sqrt(quad(u,N)/v0[i])],3))
