"""K-state core: inflation pi in {0..K-1}, harm h(pi) increasing, binary rate, unanimity.
Generic outcome maps: at each pi one of 'H' (set high), 'L' (set low), 'S' (keep status quo).
Checks: (a) formula for responsive maps; (b) responsive equilibria are cutoff; (c) uniqueness of F above the ceiling."""
import numpy as np, itertools, random
def chain(K,rho,a,b,s):
    g=np.arange(K)
    P=np.zeros((2,K,K))
    for i in (0,1):
        for p in range(K):
            w=np.exp(-(g-(rho*p+a-b*i))**2/(2*s*s)); P[i,p]=w/w.sum()
    return P
def maps(K): return itertools.product('HLS',repeat=K)
def build(Om,P,K):
    n=2*K; A=np.zeros((n,n)); rate=np.zeros(n,int)
    for q in (0,1):
        for p in range(K):
            i={'H':1,'L':0,'S':q}[Om[p]]; rate[q*K+p]=i; A[q*K+p,i*K:(i+1)*K]=P[i,p]
    return A,rate
def is_eq(Om,ths,c,d,P,h,K,tol=1e-10):
    A,rate=build(Om,P,K); n=2*K
    hv=np.concatenate([h,h])
    X=np.linalg.solve(np.eye(n)-d*A,hv); Z=np.linalg.solve(np.eye(n)-d*A,rate.astype(float))
    for p in range(K):
        # gain of rate 1 over rate 0 at state p (independent of q): g_j = th*alpha - c*gamma
        alpha=d*(P[0,p]@X[0:K]-P[1,p]@X[K:2*K]); gamma=1+d*(P[1,p]@Z[K:2*K]-P[0,p]@Z[0:K])
        g=[th*alpha-c*gamma for th in ths]
        if Om[p]=='H' and not all(x>=-tol for x in g): return False
        if Om[p]=='L' and not all(x<=tol for x in g): return False
        if Om[p]=='S' and not (any(x<-tol for x in g) and any(x>tol for x in g)): return False
    return True
def tau_responsive(k,P,h,d,K):
    Om=['L']*k+['H']*(K-k); A,rate=build(Om,P,K); n=2*K
    X=np.linalg.solve(np.eye(n)-d*A,np.concatenate([h,h]))[:K]; Z=np.linalg.solve(np.eye(n)-d*A,rate.astype(float))[:K]
    t=[]
    for p in range(K):
        al=d*(P[0,p]-P[1,p])@X; ga=1-d*(P[0,p]-P[1,p])@Z; t.append(ga/al)
    return np.array(t)
def frozen_bounds(P,h,d,K):
    xs=[]
    for i in (0,1): xs.append(np.linalg.solve(np.eye(K)-d*P[i],h))
    Dx=xs[0]-xs[1]
    return 1/((1-d)*Dx.max()), 1/((1-d)*Dx.min())  # yF, xF
if __name__=='__main__':
    random.seed(5); stats=dict(draws=0,bad_formula=0,noncutoff_responsive=0,above_cases=0,above_not_unique_F=0,noeq=0,tau_nonmono=0)
    for trial in range(300):
        K=random.choice([3,4]); d=random.choice([0.9,0.95,0.97])
        rho=random.uniform(0.3,0.9); b=random.uniform(0.3,1.5); a=random.uniform(0,1)*(K-1)*(1-rho)+0.3*b; s=random.uniform(0.4,1.2)
        P=chain(K,rho,a,b,s); h=np.arange(K,dtype=float)**random.choice([1,2])
        yF,xF=frozen_bounds(P,h,d,K)
        taus={k:tau_responsive(k,P,h,d,K) for k in range(K+1)}
        for k in range(1,K):
            if np.any(np.diff(taus[k])>1e-12): stats['tau_nonmono']+=1
        for _ in range(6):
            y=np.exp(random.uniform(np.log(0.05),np.log(20))); x=y*np.exp(random.uniform(0.01,np.log(50))); c=1.0
            eqs=[Om for Om in maps(K) if is_eq(Om,[x,y],c,d,P,h,K)]; stats['draws']+=1
            if not eqs: stats['noeq']+=1
            for Om in eqs:
                if 'S' not in Om and ''.join(Om)!=''.join(sorted(Om,reverse=True)): stats['noncutoff_responsive']+=1
            for k in range(K+1):
                Om=tuple(['L']*k+['H']*(K-k)); t=taus[k]
                pred=(y>=max(t[k:],default=-np.inf)-1e-9) and (x<=min(t[:k],default=np.inf)+1e-9)
                if pred!=(Om in eqs): stats['bad_formula']+=1
            ceil=max([min(taus[k][:k],default=np.inf) for k in range(K+1) if y>=max(taus[k][k:],default=-np.inf)],default=-np.inf)
            if x>ceil and x>xF and y<yF:
                stats['above_cases']+=1
                if eqs!=[tuple('S'*K)]: stats['above_not_unique_F']+=1
    print(stats)
