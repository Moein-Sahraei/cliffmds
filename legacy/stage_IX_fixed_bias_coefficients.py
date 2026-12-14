"""Exhaustive leading-order optimization for [[5,1,3]]_5.
Requires NumPy. Ideal recovery, independent Weyl noise, fixed finite bias.
Axis c=0,...,4 means X Z^c; axis 5 means Z. All arithmetic mod 5.
The coefficient search uses weight-two patterns only, not full-channel enumeration.
"""
from itertools import product, combinations
from fractions import Fraction
import numpy as np

D=5; N=5
AXES=np.array([(1,b) for b in range(D)]+[(0,1)])
WEYL=np.array([(a,b) for a,b in product(range(D),repeat=2) if a or b])
AXIS=np.array([b*pow(int(a),-1,D)%D if a else D for a,b in WEYL])
# 4 syndrome digits, 2 logical commutation digits. Logical reps use t^2.
LABEL=np.array([[(-b,-b*t,a,a*t,-b*t*t,a*t*t) for a,b in WEYL] for t in range(N)])%D
POWERS=D**np.arange(5,-1,-1)
SINGLES=(LABEL@POWERS).ravel()
assert len(set(SINGLES//25))==120 and not np.any(SINGLES//25==0)
I=[]; J=[]; A=[]; B=[]; L=[]
for i,j in combinations(range(N),2):
    for a,b in product(range(24),repeat=2):
        I.append(i); J.append(j); A.append(AXIS[a]); B.append(AXIS[b])
        L.append(((LABEL[i,a]+LABEL[j,b])%D)@POWERS)
I,J,A,B,L=map(np.array,(I,J,A,B,L))
assert len(L)==5760 and not np.any(L//25==0) and not np.isin(L,SINGLES).any()
FREE=np.ones(625,bool); FREE[SINGLES//25]=False; FREE[0]=False
FRAMES=np.array(list(product(range(6),repeat=5)))
BIASES=[Fraction(1,5),Fraction(1),Fraction(10),Fraction(100),Fraction(10000)]

def counts(frame):
    rare=(A!=frame[I]).astype(int)+(B!=frame[J])
    return np.bincount(L*3+rare,minlength=15625*3).reshape(625,25,3)

def numerator(c,eta):
    # Dominant probability = p*5a/[20(a+b)], other = p*b/[20(a+b)]
    a,b=eta.numerator,eta.denominator
    w=np.array([25*a*a,5*a*b,b*b],dtype=np.int64)
    probs=c@w
    den=400*(a+b)**2
    return 10*den-probs[FREE].max(axis=1).sum(),den

def rank(mat):
    mat=np.array(mat,dtype=int,copy=True)%D; r=0
    for j in range(mat.shape[1]):
        nz=np.flatnonzero(mat[r:,j]);
        if not len(nz): continue
        i=r+int(nz[0]); mat[[r,i]]=mat[[i,r]]
        mat[r]=mat[r]*pow(int(mat[r,j]),-1,D)%D
        for i in range(len(mat)):
            if i!=r: mat[i]=(mat[i]-mat[i,j]*mat[r])%D
        r+=1
        if r==len(mat): break
    return r

def matrix(frame):
    a,b=AXES[frame].T; t=np.arange(N)
    return np.array([-b,-b*t,a,a*t,-b*t*t,a*t*t])%D

def restricted_distance(frame):
    a=np.array(list(product(range(D),repeat=N)))
    lab=a@matrix(frame).T%D
    bad=(lab[:,:4]==0).all(1)&(lab[:,4:]!=0).any(1)
    return int((a[bad]!=0).sum(1).min())

def exact_failure(frame,p,eta):
    """Independent cross-check using convolution and direct losing-class sum."""
    arr=np.zeros((D,)*6); arr[(0,)*6]=1
    dom=1 if np.isinf(eta) else eta/(1+eta)
    oth=0 if np.isinf(eta) else 1/(1+eta)
    for t in range(N):
        old=arr; arr=old*(1-p)
        for j,l in enumerate(LABEL[t]):
            prob=p*(dom/4 if AXIS[j]==frame[t] else oth/20)
            arr+=prob*np.roll(old,tuple(l),axis=tuple(range(6)))
    arr=arr.reshape(625,25)
    arr[np.arange(625),arr.argmax(1)]=0
    return float(arr.sum())

def main():
    vals=np.empty((len(FRAMES),len(BIASES)),dtype=np.int64)
    high=np.empty(len(FRAMES),dtype=int); mds=np.zeros(len(FRAMES),bool)
    for i,f in enumerate(FRAMES):
        c=counts(f); dom=c[:,:,0]
        high[i]=dom.sum()-dom[FREE].max(axis=1).sum()
        for j,eta in enumerate(BIASES): vals[i,j],_=numerator(c,eta)
        mat=matrix(f)[:4]
        mds[i]=all(rank(mat[:,list(j)])==4 for j in combinations(range(N),4))
    orig=np.where((FRAMES==[5]*5).all(1))[0][0]
    poly=np.where((FRAMES==[0,1,4,4,1]).all(1))[0][0]
    m=np.flatnonzero(mds)
    print('Frames:',len(FRAMES),'MDS:',len(m))
    print('Minimum large-bias sequential-limit coefficient:',Fraction(int(high.min()),16))
    print('Attainers (all, MDS):',sum(high==high.min()),sum((high==high.min())&mds))
    print('eta | original | polynomial | best MDS | best all | number best')
    for j,eta in enumerate(BIASES):
        v=vals[:,j]; den=400*(eta.numerator+eta.denominator)**2
        best=v.argmin(); bestm=m[v[m].argmin()]
        print(str(eta),*[f'{v[i]/den:.10f}' for i in (orig,poly,bestm,best)],sum(v==v[best]))
    j=BIASES.index(Fraction(100)); v=vals[:,j]; best=v.argmin(); bestm=m[v[m].argmin()]
    for name,i in [('original',orig),('polynomial',poly),('best fixed bias 100',best),('best MDS at 100',bestm)]:
        f=FRAMES[i]; c=counts(f); collisions=int(c[~FREE,:,0].sum())
        print(name,tuple(map(int,f)),'restricted distance',restricted_distance(f),'dominant pairs on single-error syndromes',collisions,'high coefficient',Fraction(int(high[i]),16))
        for p,eta in [(1e-6,100),(.01,100),(.01,10000),(.001,np.inf)]:
            print('  p, eta, exact failure:',p,eta,exact_failure(f,p,eta))
    assert len(m)==3000 and high.min()==12 and high[poly]==24 and high[orig]==152
    assert restricted_distance(FRAMES[best])==4 and restricted_distance(FRAMES[bestm])==5

if __name__=='__main__': main()
