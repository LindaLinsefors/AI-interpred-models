"""Second round, after reading Juniper's initial paused draft.
Does shifting just the phase isolate the contingent answer and preserve
the middle? I expect most of the middle loss to persist. Use the complex
left coordinate for magnitude; the right eigenvectors need not be orthogonal.
"""
from lyra_excess import np,state,predict,U,mode
from lyra_exchange import LEFT,ORD,RIGHT

def check(seed):
    rng=np.random.default_rng(seed)
    x=rng.normal(size=(100_000,9))
    j,i=x.argsort(1)[:,-2:].T
    ok=(x[np.arange(len(x)),j]>0)&(i<=6)&(j<=6)
    x,i,j=[z[ok] for z in (x,i,j)]
    r=np.arange(len(x))
    m,s=x[r,i,None],x[r,j,None]
    y=x.copy()
    y[r,i],y[r,j]=s[:,0],m[:,0]
    h,b=state(x),state(y)
    delta=b-h
    def coord(h):
        return h[:,ORD]@LEFT['clock']
    def pattern(z):
        mat=np.zeros_like(h)
        mat[:,ORD]=2*(z[:,None]*RIGHT['clock']).real
        return mat
    z1,z2=coord(h),coord(b)
    dclock=pattern(z2-z1)
    assert np.allclose(dclock,delta@mode(['clock']))
    angle=pattern(z2*(abs(z1)/abs(z2))-z1)
    radius=pattern(z1*(abs(z2)/abs(z1))-z1)
    assert np.allclose(abs(coord(h+angle)),abs(z1))
    assert np.allclose(abs(coord(h+radius)),abs(z2))
    p=state(np.eye(9))
    dp=(m-s)*(p[j]-p[i])
    print("seed",seed,"sample size",len(x))
    print("label n negative now_j high_j both_j low_j mid_new all_four with_0.9S_j original_i_after_high both_i")
    def show(name,v,k=slice(None)):
        now=(v@U.T).argmax(1)==j+1
        high=predict(v,1.25*m)
        low=predict(v,.1*s)==j
        mid=predict(v,(m+s)/2)==9
        near=predict(v,.9*s)==j
        print(name,len(now[k]), *[round(float(a[k].mean()),6) for a in [(v<0).any(1),now,high==j,
              now&(high==j),low,mid,now&(high==j)&low&mid,near,high==i,
              ((v@U.T).argmax(1)==i+1)&(high==i)]])
    tape=mode(['short','alt','h2','h3'])
    variants={'base':h,'swap':b,'clock':h+dclock,'clock_clip':(h+dclock).clip(min=0),
              'angle':h+angle,'angle_clip':(h+angle).clip(min=0),'radius':h+radius,
              'radius_clip':(h+radius).clip(min=0),'impulse':h+dp,
              'other_coordinates':b-dclock,'angle_other':b-dclock+angle,
              'impulse_except_clock':h+dp-dp@mode(['clock'])+dclock,
              'clock_and_impulse_tape':h+dclock+dp@tape}
    for name,v in variants.items():
        show(name,v)
    # Inspect only rows where none of the three individual clock edits goes negative.
    common=np.minimum.reduce([variants[k] for k in ['clock','angle','radius']]).min(1)>=0
    for group,idx in [('nonnegative',common),('gap<.1M',(m-s)[:,0]<.1*m[:,0]),('gap>.4M',(m-s)[:,0]>.4*m[:,0])]:
        for k in ['base','clock','angle','radius','impulse','other_coordinates']:
            show(group+'_'+k,variants[k],idx)

if __name__=='__main__':
    check(3025)
    check(3026)
