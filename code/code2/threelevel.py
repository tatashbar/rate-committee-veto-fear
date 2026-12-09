"""Three rate levels {0,1,2}, two inflation states, unanimity, enumerate all Markov outcome maps exactly-in-floats.
Protocols:
  'step'  : each period the committee may move one notch (q->q+1 or q->q-1); a move passes iff both weakly prefer it to q;
            if both moves pass (non-generic), the hawk's preferred one is taken.
  'jump'  : any level; a move to i passes iff both weakly prefer i to q; among passing levels the agenda-setter (chair) picks her favourite.
Payoff: -theta*1{h} - c*i/2 ; transitions linear in i: P(h'|l,i)=k0+(k1-k0)*i/2, P(h'|h,i)=m0+(m1-m0)*i/2 (rate 2 = old H)."""
import numpy as np, itertools, sys
S=[(p,q) for p in (0,1) for q in (0,1,2)]
def model(d,k,m,c,conv=1.0):
    P=lambda p,i:(k[0]+(k[1]-k[0])*i/2) if p==0 else (m[0]+(m[1]-m[0])*i/2)
    cost=lambda i: c*(i/2)**conv
    return P,cost
def enum(ths,d,k,m,c,protocol='step',chair=0,conv=1.0):
    P,cost=model(d,k,m,c,conv); n=len(S); eqs=[]
    choices=[]
    for (p,q) in S:
        choices.append([q-1,q,q+1] if protocol=='step' else [0,1,2])
    for O in itertools.product(*choices):
        if any(i<0 or i>2 for i in O): continue
        A=np.zeros((n,n))
        for s,(p,q) in enumerate(S):
            i=O[s]; A[s,S.index((1,i))]+=P(p,i); A[s,S.index((0,i))]+=1-P(p,i)
        Vs=[np.linalg.solve(np.eye(n)-d*A,np.array([-th*p-cost(O[s]) for s,(p,q) in enumerate(S)])) for th in ths]
        def W(j,p,i): return -ths[j]*p-cost(i)+d*(P(p,i)*Vs[j][S.index((1,i))]+(1-P(p,i))*Vs[j][S.index((0,i))])
        ok=True
        for s,(p,q) in enumerate(S):
            cand=[q-1,q+1] if protocol=='step' else [i for i in (0,1,2) if i!=q]
            passing=[i for i in cand if 0<=i<=2 and all(W(j,p,i)>=W(j,p,q)-1e-12 for j in range(len(ths)))]
            if not passing: out=q
            else: out=max(passing,key=lambda i:W(chair,p,i))
            if out!=O[s]: ok=False;break
        if ok: eqs.append(O)
    return eqs
def longrun(O,d,k,m,c,start=(1,0)):
    P,_=model(d,k,m,c); n=len(S); A=np.zeros((n,n))
    for s,(p,q) in enumerate(S):
        i=O[s]; A[s,S.index((1,i))]+=P(p,i); A[s,S.index((0,i))]+=1-P(p,i)
    x=np.zeros(n); x[S.index(start)]=1; acc=np.zeros(n)
    for t in range(3000): x=x@A; acc+=x
    acc/=3000
    return sum(acc[s] for s,(p,q) in enumerate(S) if p==1), sum(acc[s]*q/2 for s,(p,q) in enumerate(S))
if __name__=='__main__':
    d,k,m,c=0.95,(0.3,0.15),(0.9,0.3),1.0
    thD=float(sys.argv[1]) if len(sys.argv)>1 else 1.0
    conv=float(sys.argv[2]) if len(sys.argv)>2 else 1.0
    print('states',S,'thD',thD,'cost convexity',conv)
    for proto,chair,lab in [('step',0,'one notch at a time'),('jump',1,'any level, dove chairs'),('jump',0,'any level, hawk chairs')]:
        print(lab)
        for thH in [1.5,2,3,4,6,8,12,20,40]:
            eqs=enum([thH,thD],d,k,m,c,proto,chair,conv)
            print(f"  thH={thH}: "+'; '.join(f"{O} hi={longrun(O,d,k,m,c)[0]:.3f} avg rate={longrun(O,d,k,m,c)[1]:.2f}" for O in eqs),flush=True)
