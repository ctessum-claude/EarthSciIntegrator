# lasting.py <run dir>: pieces made between the first request's arrival and its 6th column and alive at the second request, by owner
import json,sys,collections,re
T=open(__file__.rsplit('/',1)[0]+'/table.py' if '/' in __file__ else 'table.py').read(); exec(T[T.index('def ours'):T.index('A=collections')])
S=json.load(open(sys.argv[1]+'/sites.json')); c=collections.defaultdict(lambda:[0,0]); R=collections.defaultdict(lambda:[0,0]); own=collections.defaultdict(lambda:[0,0]); al=[0,0]
def repo(x): return 'EarthSciAST' if 'EarthSciAST' in x[1] or 'earthsciast' in x[1] else 'integrator'
for v,f in S:
    al[0]+=sum(v[2::2]); al[1]+=sum(v[3::2])
    n=v[12]+v[24]; b=v[13]+v[25]
    if not n: continue
    f=[x for x in f if 'Blocks' not in x[0] and 'run_plan.rs' not in x[1]]
    o=[x for x in f if ours(x)]; r=repo(o[0]) if o else 'rest'
    R[r][0]+=n;R[r][1]+=b
    k=(r,nm(o[0][0]) if o else '?',':'.join(o[0][1].split('/')[-1].split(' ')[0].split(':')) if o else '')
    c[k][0]+=n;c[k][1]+=b
    w=next((x for x in o if repo(x)=='integrator'),None)
    k2=(r,nm(w[0]),w[1].split('/')[-1].split(' ')[0]) if w else (r,'?','')
    own[k2][0]+=n;own[k2][1]+=b
print('made',al,'stay',dict(R))
for d,t in ((c,'innermost'),(own,'the integrator line that asked')):
    print(t)
    for k,a in sorted(d.items(),key=lambda x:-x[1][1])[:16]: print('%8d %6.2f MB %s'%(a[0],a[1]/1e6,' '.join(k)))
