# WHY: Run the saved weight-only order reduction and inspect its poles and matrix truncation residuals.
exec(open('/work/m.py').read())
proj=reduced(W,iters=900)
A,U,d,H,c,s,T,_=proj
np.savez('/work/proj.npz',A=A,U=U,d=d,H=H,c=c,T=T)
ss,F,G,K,M,B,e,C=joint(W)
np.set_printoptions(precision=5,suppress=True)
print('poles',la.eigvals(A))
report(M,B,e,C,lawcov(),proj)
