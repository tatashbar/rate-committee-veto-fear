"""Summarise multistart output files. Usage: python3 mssum.py file..."""
import sys, re
for fn in sys.argv[1:]:
    L=open(fn).read().splitlines(); starts=[l for l in L if l.startswith('start')]; ends=[l for l in L if '->' in l]
    multi=sum(1 for s in starts if len(re.findall(r'\[',s))>2)
    fin={}
    for e in ends:
        st=e.split(':')[0].strip('- >').split(' after')[0]; sets=e.split(': ',1)[1]
        n=len(re.findall(r'\[',sets)); key=(st, re.sub(r'\s+',' ',sets), n); fin[key]=fin.get(key,0)+1
    print(fn, 'starts',len(starts),'multi-interval starts',multi,'ended',len(ends))
    for k,v in fin.items(): print('  ',v,'x',k)
