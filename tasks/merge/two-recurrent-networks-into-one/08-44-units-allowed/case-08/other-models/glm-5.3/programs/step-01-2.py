print('W keys/type:', type(W) if 'W' in globals() else 'MISSING')
try:
    print(W.keys())
except Exception as e:
    print('keys error', e)
