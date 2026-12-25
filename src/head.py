from core import *
# head-local coords: origin = between the eyes, on the ear plane.  world = local + HEAD0
HEAD0=np.array([0.,0.,554.])
def _se(w,F,S,B,pf=2.4,pb=2.1):
    """half ring of 5 control points from super-ellipse values. F,S,B = (f,z)."""
    kf=2**(-1/pf); kb=2**(-1/pb)
    return [[0,F[0],F[1]],[w*kf,S[0]+(F[0]-S[0])*kf,S[1]+(F[1]-S[1])*kf**1.6],[w,S[0],S[1]],[w*kb,S[0]+(B[0]-S[0])*kb,S[1]+(B[1]-S[1])*kb],[0,B[0],B[1]]]
def _cr(phi,z0=20.,rz=49.,w=43.5,ff=49.4,bb=43.5,c=5.):
    a=np.radians(phi); e=2/2.12; z=z0+rz*np.cos(a)**e; s=np.sin(a)**e; return _se(w*s,(c+ff*s,z),(c,z),(c-bb*s,z),2.15,2.1)
RINGS=[_cr(7),_cr(20),_cr(38),_cr(56),_cr(73),
 _se(42.3,(54.0,15),(4,15),(-37.5,13),2.25),
 _se(40.6,(53.2,5.5),(3.6,5),(-36,1),2.35),
 _se(38.3,(51.4,-4),(3.4,-5),(-33,-10),2.42),
 [[0.00,51.70,-12.50],[26.05,39.66,-12.87],[34.94,4.40,-13.50],[25.12,-19.25,-16.73],[0.00,-28.50,-18.00]],
 [[0.00,52.00,-21.00],[23.41,41.08,-20.59],[32.91,10.50,-19.17],[22.80,-9.50,-22.00],[0.00,-22.00,-25.00]],
 [[0.00,50.90,-27.90],[23.00,36.52,-27.35],[30.61,11.50,-22.62],[19.80,-9.60,-25.80],[0.00,-18.00,-30.00]],
 [[0.00,49.00,-34.71],[16.41,34.76,-33.88],[25.24,12.00,-26.89],[17.20,-9.40,-28.80],[0.00,-15.60,-35.00]],
 [[0.00,44.60,-40.82],[12.10,34.65,-35.86],[20.75,11.50,-29.78],[14.70,-9.00,-31.80],[0.00,-14.20,-39.50]],
 [[0.00,36.00,-40.12],[10.17,28.40,-36.44],[15.34,8.00,-31.28],[12.40,-8.40,-36.60],[0.00,-13.20,-43.50]],
 [[0.00,24.80,-38.40],[8.50,18.80,-37.60],[12.60,4.20,-34.80],[10.30,-8.00,-43.60],[0.00,-12.60,-48.00]],
 [[0,17.6,-46.4],[8.7,12.6,-46.4],[12.0,2.4,-45.6],[9.3,-7.8,-51.5],[0,-12.4,-53.5]],
 [[0,16.0,-57.0],[8.8,11.1,-57],[12.1,1.6,-56.5],[9.2,-8.4,-57.5],[0,-12.8,-59]],
 [[0,16.6,-63.5],[10.1,11.4,-63.4],[14.0,1.0,-62.6],[10.5,-9.2,-62.4],[0,-13.8,-63]],
 [[0,18.4,-71],[17,13.6,-69.4],[26,0.4,-67.8],[17,-11.6,-67],[0,-16,-67.6]],
 [[0,20.6,-80],[26,15.4,-77.6],[41,-0.8,-75],[27,-14.6,-75],[0,-18.6,-76]],
 [[0,22.4,-92],[29.5,16.4,-90],[46,-1.8,-90],[30,-16.4,-90],[0,-20.4,-91]],
]
RINGS=np.array(RINGS,float)
class HeadSurf:
    def __init__(s,rings=RINGS):
        R=rings; full=np.zeros((len(R),9,3))
        full[:,:5]=R; full[:,5:8]=R[:,3:0:-1]*np.array([-1,1,1]); full[:,8]=R[:,0]
        s.th=np.linspace(0,2*np.pi,9)
        # chord param along t from average of front/side/back meridians
        d=np.linalg.norm(np.diff(R[:,[0,2,4]],axis=0),axis=2).mean(1); s.t=np.r_[0,np.cumsum(d)]; s.T=s.t[-1]
        s.around=CubicSpline(s.th,full,axis=1,bc_type='periodic')
        s.nr=len(R)
        s.pole=np.array([0,5.,69.15])
    def grid(s,th,t):
        ring=s.around(th) # (nr,nth,3)
        # include a smooth pole
        return CubicSpline(s.t,ring,axis=0,bc_type='natural')(t)
CHEEK=0.0
def features(P):
    """nose, sockets, cheeks, chin: displacement added to the smooth head"""
    x,f,z=P[...,0],P[...,1],P[...,2]; front=smooth(8,26,f)
    d=np.zeros_like(P); ax=np.abs(x)
    # nose + muzzle follow an explicit midline curve (measured against several anime-style avatars):
    # soft ski-slope bridge, small upturned tip, diagonal underside running into the upper lip, chin set back ~20 deg
    base=np.interp(z,_MZ,_MF); tgt=TARGET(np.clip(z,-39.9,11)); full=np.where((z<11)&(z>-39.5),tgt-base,0.0)*smooth(-39.5,-37.5,z)*(1-smooth(5,11,z))
    muz=np.where(z<-17.5,full,np.minimum(full,2.6*smooth(-8.5,-17.5,z)))
    nose=full-muz; w=1.75+0.75*smooth(-15,0,z)
    d[...,1]+=front*nose*(0.72*gauss(x,w)+0.28*gauss(x,4.3))
    d[...,1]+=front*muz*gauss(x,lerp(8.4,9.6,smooth(-26,-36,z)))
    # eye sockets (gentle)
    d[...,1]-=front*1.5*gauss(z-2.0,8.0)*gauss(ax-19.5,9.0)
    # cheeks
    # round child cheeks: a soft pad beside the mouth that also fills the three-quarter outline
    n=np.stack([np.sign(x)*0.68,np.full_like(x,0.72),np.full_like(x,-0.10)],-1)
    d+=(front*CHEEK*gauss(z+25.2,8.1)*gauss(ax-24.0,9.9))[...,None]*n
    return d
def neck_features(P):
    x,f,z=P[...,0],P[...,1],P[...,2]; ax=np.abs(x); d=np.zeros_like(P); front=smooth(4,12,f)
    # collar bones: ridge from sternal notch outward, and the notch
    zc=-70.8+0.055*(ax-3)-0.0012*(ax-3)**2
    ridge=gauss(z-zc,1.35)*smooth(2.5,6,ax)*(1-smooth(24,34,ax))
    d[...,1]+=front*1.15*ridge; d[...,1]-=front*0.9*gauss(z-zc-3.4,1.7)*smooth(3,8,ax)*(1-smooth(20,30,ax))
    d[...,1]-=front*1.1*gauss(x,2.3)*gauss(z+69.5,2.2)
    return d
HS=HeadSurf()
_t=np.linspace(0,HS.t[13],1200); _m=HS.grid(np.array([0.0]),_t)[:,0]; _k=(_m[:,1]>30)&(_m[:,2]<50); _o=np.argsort(_m[_k,2]); _MZ=_m[_k,2][_o]; _MF=_m[_k,1][_o]
_P=np.array([(11,53.75),(7,53.2),(3,52.4),(-.5,51.75),(-3.5,51.75),(-5.8,52.5),(-8.0,53.9),(-9.9,55.6),(-11.3,56.75),(-12.3,57.1),(-13.3,56.8),(-14.8,55.8),(-17.0,54.9),(-20.0,54.45),(-23.0,54.1),(-25.0,53.7),(-26.4,53.2),(-28.4,52.9),(-30.6,51.8),(-32.4,51.1),(-34.2,50.6),(-35.7,49.9),(-37.3,48.7),(-38.8,46.8),(-39.9,44.5)])
TARGET=PchipInterpolator(_P[::-1,0],_P[::-1,1])
# ---------------- jaw: the resting face is the design; opening the mouth lowers chin, lower lip and jaw line together
DROP=3.2; JD=np.array([0,-.22,-1.0])
def jaw_w(P):
    """how much a point of the resting face follows the jaw (0..1)"""
    x,f,z=P[...,0],P[...,1],P[...,2]; return smooth(-11.0,-42.0,z)*smooth(4,30,f)*smooth(-60,-41,z)      # spread over the whole lower face, so the resting jaw keeps the same even curve
SLIM=0.0
def opened(P,c=DROP):
    w=jaw_w(P); D=c*w[...,None]*JD; D[...,0]-=P[...,0]*SLIM*(c/DROP)*w*smooth(-24,-34,P[...,2]); return P+D
def closed_of(Q,c=DROP,it=12):
    P=Q.copy()
    for _ in range(it): P=Q-(opened(P,c)-P)
    return P
CHINX=[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0]
CHINZ=[0.529, 0.636, 0.828, 0.987, 1.053, 1.09, 1.042, 0.916, 0.743, 0.538, 0.354, 0.219, 0.16, 0.133, 0.151, 0.161, 0.079, 0.0]
def chin(P):
    """draws the lower edge of the chin exactly like the concept: straight sides easing into a small soft tip"""
    x,f,z=P[...,0],P[...,1],P[...,2]; d=np.zeros_like(P); d[...,2]=np.interp(np.abs(x),CHINX,CHINZ)*smooth(-31.5,-37.0,z)*smooth(14,26,f); return d
def head_points_closed(th,t):
    P=HS.grid(th,t); P=P+features(P); P=P+chin(P); return P+neck_features(P)
def head_points(th,t): return opened(head_points_closed(th,t))
def head_grid(nth=160,nt=200):
    th=np.linspace(0,2*np.pi,nth,endpoint=False); t=np.linspace(0,HS.T,nt)
    P=head_points(th,t); return grid(P,closed_u=True,cap0=np.array([0,5.,69.15]))
