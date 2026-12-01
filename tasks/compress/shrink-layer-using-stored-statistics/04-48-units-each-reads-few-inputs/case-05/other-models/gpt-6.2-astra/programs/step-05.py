# WHY: Build the rank-12 factors and check their population moments and theoretical error using weights only.
exec(open('/work/law.py').read())
t=np.load('/work/law_parameters.npy')
eq=LawEquations(W,order=180)
C=eq.hidden_cov(t)
a=eq.shift
mean_h=np.abs(W["g1"])*(np.exp(-0.5*a*a)/np.sqrt(2.*np.pi)+a*ndtr(a))
D=W["g2"]/np.sqrt(W["v2"])
A=D[:,None]*W["W2"]
Cy=A@C@A.T
Cy=(Cy+Cy.T)*0.5
lam,Q=np.linalg.eigh(Cy)
r=int(W["rank"][0])
Q=Q[:,-r:][:,::-1]
U=Q/D[:,None]
V=Q.T@A
b=W["b2"]+(W["W2"]-U@V)@mean_h
print("max absolute m2 residual",np.max(np.abs(W["b2"]+W["W2"]@mean_h-W["m2"])))
print("max relative v2 residual with finer quadrature",np.max(np.abs(np.diag(Cy)/W["g2"]**2-1.)))
print("largest covariance eigenvalues",lam[::-1][:20])
print("population discarded variance fraction",np.sum(lam[:-r])/np.sum(lam))
R=A-D[:,None]*(U@V)
print("population error ratio from factors",np.trace(R@C@R.T)/np.trace(Cy))
print("gate",W["gate"][0])
print("factor maxima",*[np.abs(x).max() for x in (U,V,b)])
np.savez('/work/answer.npz', U=U, V=V, b=b)
