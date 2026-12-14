# Stage VI numerical verification: Python 3, NumPy, NetworkX.
# Part 1: qutrit AME code, Hall obstruction, and exact enumeration.
import itertools as it
import numpy as np
import networkx as nx
D=3
# coordinates a1,a2,a3,b1,b2,b3, syndrome rows and logical labels
H=np.array([[1,1,2,0,0,0],[0,0,0,1,1,2]])
LX=np.array([0,1,1,0,0,0]); LZ=np.array([0,0,0,2,1,0])
B=np.c_[H[:,3:],-H[:,:3]]%3
G=np.vstack((H,LX,LZ)); T=np.c_[G[:,3:],-G[:,:3]]%3
W=np.array(list(it.product(range(3),repeat=6)))
labels=(W@T.T)%3
flat=labels@np.array([27,9,3,1])
# syndromes + commutations with logical X,Z are complete coset labels
P=[(0,1),(1,0),(1,1),(1,2)]
def norm(v):
    v=np.array(v)%3
    if not v.any(): return None
    return tuple(v*int(v[np.flatnonzero(v)[0]])%3)
def acc(B):
    n=B.shape[1]//2
    return [{norm(B[:,[i,n+i]]@v) for v in P}-{None} for i in range(n)]
def match(A):
    g=nx.Graph(); g.add_nodes_from(range(len(A)),bipartite=0)
    for i,ls in enumerate(A):
        g.add_edges_from((i,l) for l in ls)
    m=nx.algorithms.bipartite.maximum_matching(g,top_nodes=list(range(len(A))))
    return {i:m[i] for i in range(len(A)) if i in m}
def qdist(axes,p,eta=np.inf,erase=()):
    pp=np.ones(len(W))
    for i,axis in enumerate(axes):
        loc=W[:,[i,i+3]]
        ps=p if np.isscalar(p) else p[i]
        if i in erase: pp/=9; continue
        zero=np.all(loc==0,axis=1); on=(loc[:,0]*axis[1]-loc[:,1]*axis[0])%3==0
        dom=ps/2 if np.isinf(eta) else ps*eta/(2*(1+eta)); oth=0 if np.isinf(eta) else ps/(6*(1+eta))
        pp*=np.where(zero,1-ps,np.where(on,dom,oth))
    return np.bincount(flat,weights=pp,minlength=81).reshape(9,9)
def err(*args,**kwargs): return 1-qdist(*args,**kwargs).max(axis=1).sum()
print('B',B,'accessible',acc(B),'matching',match(acc(B)),sep='\n')
for eta in [np.inf,10]:
    groups={}
    for axes in it.product(P,repeat=3):
        e=err(axes,.05,eta)
        groups.setdefault(len(set(axes)),[]).append(e)
    print('eta',eta, {k:(len(v),min(v),max(v)) for k,v in groups.items()})
for p in [.0001,.01,.05,.1,.3,2/3]:
    a=err([P[0]]*3,p); b=err(P[:3],p)
    print('p',p,'orig',a,'adapt',b,'delta formulas',a-(2*p-1.5*p*p),b-(2.5*p*p-1.5*p**3))
for a in [[P[0]]*3,P[:3]]:
    print('one loss', [err(a,.05,erase=(i,)) for i in range(3)])
# qutrit counterexample: five qutrit block with two commuting stabilizers and independent spectator |0>
n=6
hX=np.array([[1,1,1,1,1,0],[0]*6,[0]*6]); hZ=np.array([[0]*6,[1,1,1,1,2,0],[0,0,0,0,0,1]])
b=np.c_[hZ,-hX]%3
print('obstruction',acc(b),match(acc(b)))
# weighted counterexample compare two-three distinct lines cases; count lower order slope
for k in [1,2,3]:
    axes=[P[0]]*3 if k==1 else [P[0],P[0],P[1]] if k==2 else P[:3]
    print('distinct',k, 'error 1e-6',err(axes,1e-6),'error .05',err(axes,.05))

# Part 2: weighted matching benchmark on the [[5,3,2]]_3 code.
import numpy as np,itertools as it,networkx as nx
n=5; d=3
P=np.array([(0,1),(1,0),(1,1),(1,2)])
hx=np.ones(n,dtype=int); hz=np.array([1,1,1,1,2]); S=np.array([np.r_[hx,np.zeros(n,int)],np.r_[np.zeros(n,int),hz]])
B=np.c_[S[:,n:],-S[:,:n]]%3
W=np.array(list(it.product(range(d),repeat=n)))
# canonical representatives modulo stabilizer by subtracting X,Z generator to zero a0,b0
powers=3**np.arange(2*n-1,-1,-1)
w=np.array([.5,1,1.5,2,3]); eps=1e-5
prob=np.prod(np.where(W==0,1-eps*w,eps*w/2),axis=1)
results=[]
for axes in it.product(range(4),repeat=n):
    ax=P[list(axes)]
    e=np.c_[W*ax[:,0],W*ax[:,1]]%3
    syn=(e@B.T)%3; syn=syn@np.array([3,1])
    can=(e-e[:,0,None]*S[0]-e[:,n,None]*S[1])%3
    # group equivalent errors, use dictionary by (syndrome, canonical stabilizer coset)
    q={}
    for b,c,p in zip(syn,can@powers,prob): q[b,c]=q.get((b,c),0)+p
    best=np.zeros(9)
    for (b,c),p in q.items(): best[b]=max(best[b],p)
    error=1-best.sum()
    results.append((error,axes))
print('checked',len(results),'minimum',min(results),'first-order prediction',min(w),'observed slope',min(results)[0]/eps)
print('total weight',w.sum(),'matching weight',sum(sorted(w)[1:]))
