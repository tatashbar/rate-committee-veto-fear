import sympy as sp, random
k,sl,sh,r,d=sp.symbols('k s_l s_h rho delta',positive=True)
k1,k0,m1,m0=k,k+sl,k+r,k+r+sh
E0=1-d*(m0-k0); E1=1-d*(m1-k1); F0=1-d*m0; F1=1-d*m1; Q=k0*F1-k1*F0; Dl=(m0-m1)-(k0-k1)
T=dict(A_M=E1/(d*(k0-k1)),A_L=E0/(d*(k0-k1)),A_F=E0*E1/(d*Q),B_M=E0/(d*(m0-m1)),B_H=E1/(d*(m0-m1)),B_F=E0*E1/(d*Q+d*(1-d)*Dl))
print('Q =',sp.expand(Q))
res={}
for nm,e in T.items():
    for v in (r,d):
        de=sp.factor(sp.together(sp.diff(e,v))); res[(nm,str(v))]=de
        # numeric sign over feasible draws: probs in [0,1], sh>sl
        sg=set()
        for _ in range(3000):
            kk=random.uniform(0,1); s_l=random.uniform(0,1); s_h=random.uniform(s_l,1); rr=random.uniform(0,1); dd=random.uniform(0.01,0.999)
            if not (kk+s_l<=1 and kk+rr+s_h<=1): continue
            val=de.subs({k:kk,sl:s_l,sh:s_h,r:rr,d:dd}); sg.add(sp.sign(val))
        print(nm,'d/d',v,':',sg,'  ',de)
