"""Trusted Harbor-controller bridge. Not a native model tool."""
import json
import sys
import urllib.error
import urllib.request

def main():
    a=json.loads(sys.argv[1]);body=json.dumps({k:v for k,v in a.items() if k!='action'}).encode()
    r=urllib.request.Request('http://oracle:8000/forward',data=body,headers={'Content-Type':'application/json'})
    try:
        with urllib.request.urlopen(r,timeout=180) as f:print(f.read().decode())
    except urllib.error.HTTPError as e:print(e.read().decode())

if __name__=='__main__':main()
