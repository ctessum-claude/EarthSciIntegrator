# sites.py <run dir>: allocations per column and step by caller (the innermost runtime function that is not a container's) and by life
import sys,subprocess,collections,re,json
O=sys.argv[1]; T=open(O+'/trace.txt').read().split('====\n'); maps=[]
for l in T[0].splitlines():
    f=l.split(); a,b=(int(x,16) for x in f[0].split('-'))
    if len(f)>5 and f[5].endswith('/run_plan'): maps.append((a,b,int(f[2],16)))
base=min(a-o for a,b,o in maps if o==0)
lines=T[1].splitlines(); head=lines[0].split(); cols=int(head[1]); print(lines[0])
S=[]
for l in lines[1:]:
    f=l.split(); v=list(map(int,f[:26])); S.append((v,[int(x,16)-1-base for x in f[26:]]))
pcs=sorted({p for _,s in S for p in s if 0<=p<1<<30})
r=subprocess.run(['addr2line','-Cfi','-a','-e',O+'/run_plan'],input='\n'.join(hex(p) for p in pcs),capture_output=True,text=True).stdout.splitlines()
F={};k=None
for l in r:
    if l.startswith('0x') and re.fullmatch('0x[0-9a-f]+',l): k=int(l,16); F[k]=[]
    else: F[k].append(l)
F={k:list(zip(v[::2],v[1::2])) for k,v in F.items()}
def short(fn): 
    fn=re.sub(r'::h[0-9a-f]{16}$','',fn); return re.sub(r'<(\w+::)+','<',fn)
def frames(s): return [(short(a),b) for p in s for a,b in F.get(p,[])]
json.dump([(v,frames(s)) for v,s in S],open(O+'/sites.json','w'))
