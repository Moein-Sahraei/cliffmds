"""Stage VIII: exact enumeration for a five-ququint CSS polynomial code.
Requires NumPy. No quantum-state simulation or Monte Carlo is used.
All arithmetic of Weyl labels is modulo the prime local dimension.
"""
import itertools
import numpy as np


def rank_mod(A, q):
    A = np.array(A, dtype=np.int64, copy=True) % q
    r = 0
    for j in range(A.shape[1]):
        nz = np.flatnonzero(A[r:, j])
        if not len(nz):
            continue
        i = r + int(nz[0])
        A[[r,i]] = A[[i,r]]
        A[r] = A[r] * pow(int(A[r,j]), -1, q) % q
        for i in range(A.shape[0]):
            if i != r:
                A[i] = (A[i] - A[i,j]*A[r]) % q
        r += 1
        if r == A.shape[0]:
            break
    return r


def setup(q, s):
    x = np.arange(q, dtype=np.int64)
    H = np.array([x**j % q for j in range(s)])
    z = np.zeros_like(H)
    S = np.block([[H,z],[z,H]])
    B = np.block([[z,-H],[H,z]]) % q
    assert not np.any(B @ S.T % q)
    assert rank_mod(S,q) == 2*s
    return H,S,B


def label_matrix(q, H, axes):
    # Coordinates (shift, phase) of dominant effective Weyl on each site.
    a,b = np.array(axes).T
    # For q=5,s=2 (one encoded qudit), logical X and Z both use x^s.
    x = np.arange(q,dtype=np.int64)
    logical = x**len(H) % q
    return np.vstack((-H*b,H*a,-logical*b,logical*a)) % q


def distribution(q, M, p):
    n = M.shape[1]
    patterns = np.array(list(itertools.product(range(q),repeat=n)),dtype=np.int64)
    weights = np.count_nonzero(patterns,axis=1)
    probs = (1-p)**(n-weights)*(p/(q-1))**weights
    labels = patterns @ M.T % q
    radix = q**np.arange(M.shape[0],dtype=np.int64)
    ids = labels @ radix
    hist = np.bincount(ids,weights=probs,minlength=q**M.shape[0]).reshape(q*q,-1).T
    return 1-hist.max(axis=1).sum()


def restricted_distance(q,M):
    n=M.shape[1]
    A=np.array(list(itertools.product(range(q),repeat=n)),dtype=np.int64)
    labels=A@M.T%q
    keep=(labels[:,:-2]==0).all(axis=1)&(labels[:,-2:]!=0).any(axis=1)
    return int(np.count_nonzero(A[keep],axis=1).min())


def run():
    q,s=5,2
    H,S,B=setup(q,s)
    original=[(0,1)]*q
    adapted=[(1,int(t**s%q)) for t in range(q)]
    M0=label_matrix(q,H,original)
    M1=label_matrix(q,H,adapted)
    print('H =\n',H)
    print('Adapted syndrome matrix =\n',M1[:-2])
    minors=[rank_mod(M1[:-2,list(J)],q) for J in itertools.combinations(range(q),2*s)]
    print('Ranks of all maximal minors:',minors)
    assert all(v==2*s for v in minors)
    print('Restricted distances:',restricted_distance(q,M0),restricted_distance(q,M1))
    assert restricted_distance(q,M0)==3 and restricted_distance(q,M1)==5
    print('p          original         adapted       adapted/p^3')
    for p in [0.1,0.05,0.01,0.005,0.001]:
        a=distribution(q,M0,p); b=distribution(q,M1,p)
        print(f'{p:.3g}    {a:.12g}    {b:.12g}    {b/p**3:.8g}')
    # General family: test all maximal minors for q=3,5,7 and every s.
    for q in (3,5,7):
        for s in range(1,(q-1)//2+1):
            H,_,_=setup(q,s)
            t=np.arange(q,dtype=np.int64)
            B_eff=np.vstack((-H*(t**s%q),H))%q
            ranks=[rank_mod(B_eff[:,list(J)],q) for J in itertools.combinations(range(q),2*s)]
            assert min(ranks)==2*s
            print(f'Family q={q}, s={s}: checked {len(ranks)} full-rank minors; distance {2*s+1}')
    # A valid binary stabilizer with rank conditions and matching but no MDS selection.
    e1,e2,e3=np.eye(3,dtype=np.int64)
    pairs=[(e2,e3),(e2,e3),(e1,e3),(e1,e2),(e1,e2+e3)]
    A=np.column_stack([v for v,w in pairs]); D=np.column_stack([w for v,w in pairs])
    assert not np.any((A@D.T+D@A.T)%2)
    for m in (1,2,3):
        for J in itertools.combinations(range(5),m):
            assert rank_mod(np.column_stack([u for i in J for u in pairs[i]]),2)>=m
    count=0
    for axes in itertools.product([(1,0),(0,1),(1,1)],repeat=5):
        M=np.column_stack([(a*v+b*w)%2 for (v,w),(a,b) in zip(pairs,axes)])
        count+=all(rank_mod(M[:,list(J)],2)==3 for J in itertools.combinations(range(5),3))
    assert count==0
    print('Binary counterexample: 243 assignments, MDS assignments:',count)

if __name__=='__main__':
    run()
