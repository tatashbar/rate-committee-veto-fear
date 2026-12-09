from closed import *
random.seed(3); same=0; tot=0; Fmaj=0; Funan=0; paradox=0
for trial in range(250):
    d=Fr(random.randint(80,99),100); k1=Fr(random.randint(1,30),100); k0=k1+Fr(random.randint(1,30),100)
    if k0>=Fr(79,100): continue
    m1=Fr(random.randint(int(k0*100)+1,80),100); m0=m1+Fr(random.randint(1,max(1,int(99-m1*100))),100)
    if not (m0<1 and m0-k0>=m1-k1): continue
    th=sorted(Fr(random.randint(1,600),50) for _ in range(3))
    maj=set(equilibria_exact(th,Fr(1),d,(k0,k1),(m0,m1),need=2))
    med=set(equilibria_exact([th[1]],Fr(1),d,(k0,k1),(m0,m1),need=1))
    un=set(equilibria_exact(th,Fr(1),d,(k0,k1),(m0,m1),need=3))
    tot+=1; same+=(maj==med); Fmaj+=((0,0,0,0) in maj); Funan+=((0,0,0,0) in un)
print(f"draws {tot}: majority == median dictator in {same}; frozen eq under majority {Fmaj}, under unanimity {Funan}")
