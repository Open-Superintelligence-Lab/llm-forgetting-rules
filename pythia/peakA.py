# post-hoc: renormalise R to its value at the peak checkpoint (t+1k), clock from t+1k
import json, math, numpy as np, sys
from scipy.optimize import least_squares
P,MN,W,N=6e-4,6e-5,1430,143000
def lr(it): return P*it/W if it<W else MN+(P-MN)/2*(1+math.cos(math.pi*(it-W)/(N-W)))
CUM=np.concatenate([[0],np.cumsum([lr(i)/P for i in range(N)])])
rows={r["step"]:r for r in map(json.loads,open(sys.argv[1]))}
T=[10000,30000,50000,70000,90000]
def gap(c,t): return np.mean(rows[c]["ctrl"][:256])-np.mean(rows[c][f"seen_{t}"])
D=[]
for t in T:
    g0=gap(t-1000,t); t1=t+1000; E1=gap(t1,t)-g0
    for c in sorted(k for k in rows if k>t1 and f"seen_{t}" in rows[k]):
        D.append((t,c,c-t1,CUM[c]-CUM[t1],(gap(c,t)-g0)/E1))
D=np.array(D)
f=lambda p,x:1/(1+(np.exp(p[0])*x)**p[1])
fit=lambda x,y:least_squares(lambda p:f(p,x)-y,[math.log(1/np.median(x)),1.0],bounds=([-30,.05],[30,5])).x
for name,col in [("S",3),("steps",2)]:
    pred=np.full(len(D),np.nan)
    for t in set(D[:,0]):
        m=D[:,0]==t; pred[m]=f(fit(D[~m,col],D[~m,4]),D[m,col])
    y=D[:,4]; r2=1-np.sum((pred-y)**2)/np.sum((y-y.mean())**2); p=fit(D[:,col],y)
    print(name,"heldout R2 %.3f q %.2f half-life %.0f"%(r2,p[1],1/np.exp(p[0])))
