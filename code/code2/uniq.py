from closed import *
from collections import Counter
random.seed(7); M=(0,1,1,0); F=(0,0,0,0)
cnt=Counter(); viol=Counter(); ex={}
for trial in range(600):
    d=Fr(random.randint(80,99),100)
    k1=Fr(random.randint(1,30),100); k0=k1+Fr(random.randint(1,30),100)
    if k0>=Fr(79,100): continue
    m1=Fr(random.randint(int(k0*100)+1,80),100)
    m0=m1+Fr(random.randint(1,max(1,int(99-m1*100))),100)
    if not (m0<1 and m0-k0>=m1-k1): continue
    AM,BM,AF,BF=thresholds(d,k0,k1,m0,m1)
    for _ in range(4):
        thD=Fr(random.randint(1,300),50); thH=thD+Fr(random.randint(1,800),50)
        eq=set(equilibria_exact([thH,thD],Fr(1),d,(k0,k1),(m0,m1)))
        if thH>AM and thD<=BF:
            cnt['above fold']+=1
            if eq!={F}: viol['above fold']+=1; ex['above fold']=(eq,float(thH),float(thD),[float(x) for x in (AM,BM,AF,BF)])
        if thH<AF and thD>=BM:
            cnt['below band']+=1
            if eq!={M}: viol['below band']+=1; ex['below band']=(eq,)
        if AF<=thH<=AM and BM<=thD<=BF:
            cnt['band']+=1
            if eq!={M,F}: viol['band']+=1; ex['band']=(eq,)
        cnt['any']+=1
        if len(eq)==0: viol['no equilibrium']+=1; ex['none']=(float(thH),float(thD),[float(x) for x in (AM,BM,AF,BF)])
print(dict(cnt)); print(dict(viol)); print(ex)
