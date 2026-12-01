# WHY: Resolve DC discrepancies of the camera-compensated kernels into intensity and chroma directions using only tensor sums.
exec(open('/work/load2.py').read())
st=U.reshape(32,3,15).sum(-1)@M
pri=np.sqrt(np.diag(coldir@Cband.sum(0)@coldir.T))
for i in [0,2,3,7,10,11,16,19,23,24,29,31]:
    print(i,'source',np.round((s[i]@coldir.T)*pri,2),'diff',np.round(((st[i]-s[i])@coldir.T)*pri,2))
