# table.py <run dir> [rows] [lines|functions] [step|outside]: allocations per column by caller and by life
import json,sys,collections,re
O=sys.argv[1]; D=int(sys.argv[2]) if len(sys.argv)>2 else 45
S=json.load(open(O+'/sites.json')); cols=max(1,int(open(O+'/trace.txt').read().split('====\n')[1].split()[1]))
PART=12 if sys.argv[4:]!=['outside'] else 0
LIFE=['call','pass','node','column','request','run']
def ours(f): return ('earthsci' in f[1] or 'EarthSci' in f[1]) and '/rustlib/' not in f[1]
def nm(n):
    n=re.sub(r'\.llvm\.\d+$','',n)
    if re.search(r'Cs[0-9A-Za-z]+_|^_R|\d+[A-Za-z_]+',n) and '<' not in n and '::' not in n and not n.isidentifier() or n.startswith('_R') or 'NtB' in n or 'NtN' in n:
        ids=[]; k=0
        while k<len(n):
            m=re.match(r'(\d+)_?',n[k:])
            if m:
                L=int(m[1]); q=k+m.end(); w=n[q:q+L]
                if len(w)==L and L>2 and re.fullmatch(r'[A-Za-z_]\w*',w): ids.append(w); k=q+L; continue
                k+=1
            else: k+=1
        ids=[w for w in ids if w not in('run_plan','earthsci_integrator','earthsci_ast','core','alloc') ]
        return '::'.join(ids[-2:]) or n
    return n
A=collections.OrderedDict(); nos=0
for v,fr in S:
    lo,hi=v[:2]; n=v[2+PART::2][:6]; b=v[3+PART::2][:6]
    if not sum(n): continue
    fr=[f for f in fr if 'L12' not in f[0] and 'Blocks' not in f[0] and 'run_plan.rs' not in f[1]]
    k=next((f for f in fr if ours(f)),None)
    if k is None: nos+=sum(b); k=(fr[0][0] if fr else '?','none')
    name=next((nm(f[0]) for f in (fr[fr.index(k):] if k in fr else []) if f[1].split(':')[0]==k[1].split(':')[0] and '{closure' not in f[0]),nm(k[0])); fl=k[1].split('/')[-1]; file=fl.split(':')[0]
    key=(name.split('<')[0] or name,file,fl.split(':')[1].split(' ')[0] if ':' in fl else '')
    a=A.setdefault(key,[0,0,1<<60,0,[0]*6,[0]*6]); a[0]+=sum(n); a[1]+=sum(b); a[2]=min(a[2],lo); a[3]=max(a[3],hi)
    for i in range(6): a[4][i]+=n[i]; a[5][i]+=b[i]
if sys.argv[3:4]==['functions']:
    B={}
    for (n,f,l),a in A.items():
        c=B.setdefault((n,f),[0,0,1<<60,0,[0]*6,[0]*6]); c[0]+=a[0];c[1]+=a[1];c[2]=min(c[2],a[2]);c[3]=max(c[3],a[3])
        for i in range(6): c[4][i]+=a[4][i]; c[5][i]+=a[5][i]
    A={(*k,''):v for k,v in B.items()}
tn=sum(a[0] for a in A.values());tb=sum(a[1] for a in A.values()); print('calls per column %.0f, MB %.2f, unattributed MB %.2f'%(tn/cols,tb/cols/1e6,nos/cols/1e6))
print('life by calls',{l:round(sum(a[4][i] for a in A.values())/cols) for i,l in enumerate(LIFE)},'by MB',{l:round(sum(a[5][i] for a in A.values())/cols/1e6,2) for i,l in enumerate(LIFE)})
for (n,f,l),a in sorted(A.items(),key=lambda x:-x[1][1])[:D]:
    print('%-46s %-22s %7.0f %6.2f MB %6d..%-8d %s'%(n[-46:],f+(':'+l if l else ''),a[0]/cols,a[1]/cols/1e6,a[2],a[3],' '.join('%s %.0f%%'%(LIFE[i],100*a[5][i]/a[1]) for i in range(6) if a[1] and a[5][i]>.01*a[1])))
