# WHY: List the /work directory with sizes and mtimes to diagnose why EXECUTE
# cannot see the files my Python blocks write.
import os, time
for f in sorted(os.listdir('/work')):
    p = os.path.join('/work', f)
    st = os.stat(p)
    print(f, st.st_size, time.strftime('%H:%M:%S', time.localtime(st.st_mtime)))
print("cwd", os.getcwd())
print("realpath /work", os.path.realpath('/work'))
