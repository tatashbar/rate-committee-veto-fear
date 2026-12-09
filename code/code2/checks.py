import numpy as np
from core import *
kap,mu,delta,c=(0.3,0.15),(0.9,0.3),0.95,1.0
code={(0,1,1,0):'M',(0,0,1,0):'K',(0,1,0,0):'G',(0,0,0,0):'F',(0,1,0,1):'L',(1,0,1,0):'H'}
def show(thetas,need=None,beta=1.0,phi=0.0,start=(1,0)):
    eqs=equilibria(thetas,c,delta,kap,mu,need,beta,phi)
    return '; '.join(f"{code.get(O,O)} hi={longrun(O,kap,mu,start,beta)[0]:.3f} rateH={longrun(O,kap,mu,start,beta)[1]:.3f}" for O in eqs)
thD=1.0
print("Unanimity / H dictator / D dictator, thD=1, start (h,L)")
for thH in [1,1.5,2,2.5,3,4,5,6,8,12,20]:
    print(f"thH={thH:5}: U: {show([thH,thD])} | HD: {show([thH],1)} | DD: {show([thD],1)}")
print("\nExogenous state (beta=0) with contemporaneous benefit phi=0.5:")
for thD in [0.5,1,2]:
  for thH in [1,2,4,8,16,32]:
    if thH<thD: continue
    print(f"thD={thD} thH={thH}: {show([thH,thD],beta=0.0,phi=0.5)}")
print("\nThree members D=0.8, M varies, H=20: majority(2) and unanimity(3)")
for thM in [0.8,1.5,2,3,5,10,20]:
    print(f"thM={thM}: maj: {show([20,thM,0.8],2)} | unan: {show([20,thM,0.8],3)}")
