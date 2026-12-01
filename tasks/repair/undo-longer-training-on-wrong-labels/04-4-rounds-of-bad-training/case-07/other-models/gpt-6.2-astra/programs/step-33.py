# WHY: Compare the repaired fc1 input metric against the frozen conv6 metric for coarse and fine classifier contrasts.
exec(open('/work/repair.py').read())
M,P=refined();A=M[:,:128]; B=P[:,:128]
np.set_printoptions(precision=3,suppress=True,linewidth=160)
# project between-unit mean-free column Gram onto frozen filter modes, subtract the rough initialization floor
r=12
Z=centered(A)@uc[:,:r]
H=Z.T@Z
print("conv6 singular values",sc[:r])
print("fc1 energy on these modes, pre/post")
print(np.sum((centered(A0)@uc[:,:r])**2,0))
print(np.diag(H))
print("corr of fc1 mode coupling")
print(np.round(H/np.sqrt(np.diag(H)[:,None]*np.diag(H)[None,:]),2))
# compare class-path direction strength on nearby vs distant pairs in the frozen mode chart
T=centered(B)@A@uc[:,:r]
for i,j in [(2,7),(1,10),(0,6),(9,0),(9,6),(9,5),(3,8),(4,11),(3,4),(5,2)]:
 p=T[i]-T[j];p=p/np.linalg.norm(p)
 print(i,j,'ratio relative to diagonal fc1 metric',round((p@H@p)/np.sum(p**2*np.diag(H)),3),'fraction in first 6',round(np.linalg.norm(p[:6])**2,3))
