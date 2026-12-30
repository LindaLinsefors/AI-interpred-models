"""Try a decomposition by ties, and lifting one of the tied positions.
All templates from isolated inputs only. Larger inputs positive.
Before looking: I expect swap differences to be closer to a single
age code than the tape at equal inputs. Predict the same code for the
excess over second place as for the one-positive-input network.
"""
from pathlib import Path
import sys
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]/'mechanistic-report'/'hide'))
from modes import w,W,U,ORD,LEFT,RIGHT,IS_COMPLEX


def state(x):
    h=np.zeros(x.shape[:-1]+(16,))
    for u in np.moveaxis(x,-1,0):
        h=(h@W.T+u[...,None]*w).clip(min=0)
    return h


def mode(names):
    proj=np.zeros((16,16))
    for k in names:
        proj[np.ix_(ORD,ORD)]+=(1+int(IS_COMPLEX[k]))*np.real(np.outer(RIGHT[k],LEFT[k]))
    return proj.T


outputs={'state':np.eye(16),'scores':(U-U.mean(0)).T,'thresholds':(-W[[1,4,6,7,8]]/w[[1,4,6,7,8],None]).T,
         'clock':mode(['clock']),'tape':mode(['h2','h3','alt','short']),'runner':mode(['runner']),
         'level':mode(['level'])}


def rms(a):
    return np.sqrt((a*a).sum(-1).mean())


def errors(label,a,b):
    print(label,*[round(rms((b-a)@p)/max(rms(a@p),1e-12),4) for p in outputs.values()])


def templates(ages):
    # A position is indexed by its age. All other inputs are zero.
    vectors=np.eye(10)[9-ages]
    single=state(vectors)
    i,j=np.where(~np.eye(len(ages),dtype=bool))
    pair=state(vectors[i]+vectors[j])
    lift=state(2*vectors[i]+vectors[j])-pair
    lifted=np.zeros((len(ages),len(ages),16))
    lifted[i,j]=lift
    swap=lifted[i,j]-lifted[j,i]
    print("age set",ages)
    errors('lift vs single',lift,single[i])
    errors('swap vs single diff',swap,single[i]-single[j])
    # Eliminate the direct pair. Each third position gives a prediction
    # for the missing edge, averaged over the other vertices.
    cross=lifted-lifted.transpose(1,0,2)
    est=cross.sum(1)/len(ages)
    pred=(len(ages)*(est[i]-est[j])-2*swap)/(len(ages)-2)
    errors('swap via others',swap,pred)
    # Fit the additive tied representation leaving the pair unseen.
    eye=np.eye(len(ages))
    tie_design=eye[i]+eye[j]
    fit=np.linalg.lstsq(tie_design,pair,rcond=None)[0]
    pred=np.empty_like(pair)
    for k,(a,b) in enumerate(zip(i,j)):
        keep=~(((i==a)&(j==b))|((i==b)&(j==a)))
        pred[k]=tie_design[k]@np.linalg.lstsq(tie_design[keep],pair[keep],rcond=None)[0]
    errors('tie held pair out, centered',pair-pair.mean(0),pred-pair.mean(0))
    errors('tie vs sum of singles',pair,single[i]+single[j])
    return single,est,fit


def natural(seed,n=100_000):
    rng=np.random.default_rng(seed)
    x=rng.standard_normal((n,10))
    order=x.argsort(1)
    i,j=order[:,-1],order[:,-2]
    ok=(i<=7)&(j<=7)&(x[np.arange(n),j]>0)
    x,i,j=x[ok],i[ok],j[ok]
    r=np.arange(len(x))
    m,s=x[r,i,None],x[r,j,None]
    tie=x.copy()
    tie[r,i]=s[:,0]
    y=tie.copy()
    y[r,j]=m[:,0]
    return x,y,tie,9-i,9-j,m-s,s


def check(seed):
    single,exchange,fit=templates(np.arange(2,10))
    x,y,tie,i,j,g,s=natural(seed)
    print('normal n, seed',len(x),seed)
    a,b,c=map(state,(x,y,tie))
    i,j=i-2,j-2
    errors('lift vs single',a-c,g*single[i])
    errors('swap vs single diff',a-b,g*(single[i]-single[j]))
    errors('swap vs fitted diff',a-b,g*(exchange[i]-exchange[j]))
    errors('tie vs additive',c,s*(fit[i]+fit[j]))
    errors('state vs simple',a,s*(fit[i]+fit[j])+g*single[i])
    actual=(a@U.T).argmax(1)
    target=(b@U.T).argmax(1)
    print('original and swapped accuracy, unchanged answers',
          (actual==7-j).mean(),(target==7-i).mean(),(actual==target).mean())
    for label,T in [('single',single),('swap template',exchange)]:
        edited=((a+g*(T[j]-T[i]))@U.T).argmax(1)
        print(label,'edit names intended, agrees swap',
              (edited==7-i).mean(),(edited==target).mean())


if __name__=='__main__':
    print('relative Euclidean error',*outputs.keys())
    templates(np.arange(10))
    check(3012)
