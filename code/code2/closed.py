"""Closed-form thresholds for the two-state core (phi=0), checked against exhaustive enumeration in exact arithmetic."""
from fractions import Fraction as Fr
import itertools, random
S=[(0,0),(0,1),(1,0),(1,1)]
def thresholds(d,k0,k1,m0,m1):
    AM=(1-d*(m1-k0))/(d*(k0-k1))-1
    BM=(1-d*(m1-k0))/(d*(m0-m1))-1
    AF=1/(d*(k0/(1-d*(m0-k0))-k1/(1-d*(m1-k1))))
    BF=1/((1-d+d*k0)/(1-d*(m0-k0))-(1-d+d*k1)/(1-d*(m1-k1)))
    return AM,BM,AF,BF
def solve_exact(A,u):
    n=len(u); M=[row[:]+[u[i]] for i,row in enumerate(A)]
    for col in range(n):
        piv=next(r for r in range(col,n) if M[r][col]!=0); M[col],M[piv]=M[piv],M[col]
        for r in range(n):
            if r!=col and M[r][col]!=0:
                f=M[r][col]/M[col][col]; M[r]=[a-f*b for a,b in zip(M[r],M[col])]
    return [M[i][n]/M[i][i] for i in range(n)]
def equilibria_exact(ths,c,d,k,m,need=None):
    need=need or len(ths)
    P=lambda p,i:(k[i] if p==0 else m[i])
    out=[]
    for O in itertools.product((0,1),repeat=4):
        Vs=[]
        for th in ths:
            A=[[Fr(0)]*4 for _ in range(4)]; u=[Fr(0)]*4
            for s,(p,q) in enumerate(S):
                i=q^O[s]; u[s]=-th*p-c*i
                A[s][s]+=1
                A[s][S.index((1,i))]-=d*P(p,i); A[s][S.index((0,i))]-=d*(1-P(p,i))
            Vs.append(solve_exact(A,u))
        ok=True
        for s,(p,q) in enumerate(S):
            def W(V,th,i): return -th*p-c*i+d*(P(p,i)*V[S.index((1,i))]+(1-P(p,i))*V[S.index((0,i))])
            yes=sum(W(V,th,1-q)>=W(V,th,q) for V,th in zip(Vs,ths))
            if (yes>=need)!=bool(O[s]): ok=False;break
        if ok: out.append(O)
    return out
if __name__=='__main__':
    random.seed(1); bad=0; tested=0
    M=(0,1,1,0); F=(0,0,0,0)
    for trial in range(400):
        d=Fr(random.randint(80,99),100)
        k1=Fr(random.randint(1,30),100); k0=k1+Fr(random.randint(1,30),100)
        m1=Fr(random.randint(int(k0*100)+1,80),100) if k0<Fr(80,100) else Fr(81,100)
        m0=m1+Fr(random.randint(1,int(99-m1*100) or 1),100)
        if not (m0<1 and m0-k0>=m1-k1): continue
        AM,BM,AF,BF=thresholds(d,k0,k1,m0,m1)
        for _ in range(5):
            thD=Fr(random.randint(1,300),50); thH=thD+Fr(random.randint(1,600),50)
            eq=equilibria_exact([thH,thD],Fr(1),d,(k0,k1),(m0,m1)); tested+=1
            predM=(thD>=BM and thH<=AM); predF=(thD<=BF and thH>=AF)
            if (M in eq)!=predM or (F in eq)!=predF: bad+=1
    print('tested',tested,'mismatches',bad)
    print('example thresholds (d=.95,k=.3,.15,m=.9,.3):',[float(x) for x in thresholds(Fr(95,100),Fr(3,10),Fr(15,100),Fr(9,10),Fr(3,10))])
