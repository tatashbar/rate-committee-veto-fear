"""Continue the x=0.28 iteration from a multistart end point and print (a,b) each step."""
import numpy as np
from multistart import Gen, sets_from
x=0.28; E0=[(4.49463,1e9)]; E1=[(-1e9,-1.63127)]
for it in range(40):
    N0,N1,_=sets_from(Gen(E0,E1),x); print(it,N0,N1,flush=True); E0,E1=N0,N1
