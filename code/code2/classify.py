"""Check the closed-form classification of all equilibria of the two-state core (unanimity), exact arithmetic."""
from closed import *
def T(d,k0,k1,m0,m1):
    E0=1-d*(m0-k0); E1=1-d*(m1-k1); F0=1-d*m0; F1=1-d*m1
    negN=(1-d)*(m0-m1)+d*(k0*(1-m1)-k1*(1-m0))
    return dict(AM=E1/(d*(k0-k1)),AL=E0/(d*(k0-k1)),AF=E0*E1/(d*(k0*F1-k1*F0)),
                BM=E0/(d*(m0-m1)),BH=E1/(d*(m0-m1)),BF=E0*E1/(d*negN))
def predicted(x,y,t):
    out=set()
    if x<=t['BM']: out.add((0,1,0,1))           # always L
    if y>=t['AM']: out.add((1,0,1,0))           # always H
    if y>=t['BM'] and x<=t['AM']: out.add((0,1,1,0))   # M
    if y>=t['AL'] and x<=t['BH']: out.add((1,0,0,1))   # anti
    if y<t['BF'] and x>t['AF']: out.add((0,0,0,0))     # F
    if y<t['AM']<x and y>=t['BF']: out.add((0,0,1,0))  # K
    if y<t['BM']<x and x<=t['AF']: out.add((0,1,0,0))  # G
    if y>=t['AF'] and y<t['BH']<x: out.add((1,0,0,0))  # (H,S)
    return out
if __name__=='__main__':
    random.seed(11); bad=0; n=0; empty=0; multi={}
    for trial in range(800):
        d=Fr(random.randint(70,99),100); k1=Fr(random.randint(1,40),100); k0=k1+Fr(random.randint(1,40),100)
        m1=Fr(random.randint(1,90),100); m0=m1+Fr(random.randint(1,max(1,int(99-m1*100))),100)
        if not (k0<1 and m0<1 and (m0-m1)>(k0-k1)): continue
        t=T(d,k0,k1,m0,m1)
        assert t['BF']<=t['AF']<=t['AL']<=t['AM'] and t['BM']<=t['BH']<=t['AM'] and t['BM']<=t['AL']
        for _ in range(4):
            y=Fr(random.randint(1,400),40); x=y+Fr(random.randint(1,800),40)
            eq=set(equilibria_exact([x,y],Fr(1),d,(k0,k1),(m0,m1))); n+=1
            if eq!=predicted(x,y,t): bad+=1; print('MISMATCH',eq,predicted(x,y,t),{k:float(v) for k,v in t.items()},float(x),float(y))
            if not eq: empty+=1
    print('draws',n,'mismatches',bad,'no equilibrium',empty)
