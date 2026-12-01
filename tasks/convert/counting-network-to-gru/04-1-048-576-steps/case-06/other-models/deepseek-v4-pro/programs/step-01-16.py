# WHY: Check quote characters
s = '{"file":"/work/dummy.npz"}'
for c in s:
    print(c, ord(c))
