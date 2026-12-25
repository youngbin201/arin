"""Hands, legs, plain shorts, slouch socks and laced sneakers. World T units (z=0 ground)."""
import bpy
from core import *
from scipy.interpolate import interp1d
# leg profile measured from the turnaround (character's left leg): z, centre x, half width, centre f, half depth
LEG=np.array([(300,25.5,23.5,8.5,26),(275,28.5,23.2,10.5,25.8),(256,30.8,22.3,11.8,25),(248,30.9,21.6,12,24.3),(240,30.5,20.9,12,23.3),(232,30,19.6,11.5,21.9),(224,29.8,18.6,11.1,20.5),(216,29,17.5,10.8,19.4),(208,28.4,16.8,10,18.4),(200,27.7,16.1,9.1,17.6),(192,27.2,15.5,8.3,17.1),(184,27.2,15.3,7.2,17.0),(176,28,15.2,5.2,17),(168,29.4,14.9,2.6,16.9),(160,30.7,14.8,0,16.8),(152,31.6,15,-2,16.8),(144,32,15.2,-3.4,16.8),(136,32,15.1,-4.1,16.6),(128,31.8,14.7,-4.5,15.9),(120,31.6,13.9,-4.6,15),(112,31.4,12.9,-4.6,14),(104,30.9,11.7,-4.5,12.8),(96,30.2,10.7,-4,12),(88,29.6,10.1,-3.4,11.2),(78,29.2,9.8,-2.8,11),(66,29.0,9.8,-2.2,11.4),(55,29,10,-1.6,12)],float)[::-1]
_leg=[CubicSpline(LEG[:,0],LEG[:,k]) for k in (1,2,3,4)]
def leg():
    z=np.r_[np.linspace(60,88,5)[:-1],np.linspace(88,160,12)[:-1],np.linspace(160,212,14)[:-1],np.linspace(212,296,10)]; na=26; a=np.arange(na)/na*2*np.pi
    G=np.zeros((len(z),na,3))
    for j,zz in enumerate(z):
        cx,hw,cf,hd=[f(zz) for f in _leg]; ca,sa=np.cos(a),np.sin(a) # a=0 -> +x, a=90 -> forward
        r=(np.abs(ca)**2.15+np.abs(sa)**2.15)**(-1/2.15); x=hw*ca*r; f=hd*sa*r
        # knee cap and shin hint
        kn=gauss(zz-189,7.5)*np.clip(sa,0,1)**3; f=f+1.0*kn*gauss(ca,.42); f=f-0.7*gauss(zz-177,4)*np.clip(sa,0,1)**4; f=f-0.7*gauss(zz-203,5)*np.clip(sa,0,1)**4
        f=f+0.9*gauss(zz-186,9)*np.clip(-sa,0,1)**3*0
        G[j]=np.stack([cx+x,cf+f,np.full(na,zz)],1)
    m=grid(G,closed_u=True,cap1=G[-1].mean(0)+[0,0,2]); fix_orient_open(m); m.name='Body_Leg_L'; m.mat='skin'; m.size=(100,236); return m
def fix_orient_open(m):
    n=corner_normals(m).mean(1); c=m.V[m.F].mean(1); ax=m.V[:,:2].mean(0); r=c-np.array([ax[0],ax[1],0]); r[:,2]=0
    if (n*r).sum(1).mean()<0: m.flip()
    return m
def shorts():
    """loose dark safety shorts under the skirt, so no pose shows anything but shorts"""
    def sdf(P):
        Q=P.copy(); Q[:,0]=np.abs(Q[:,0]); 
        d=sd_ellipsoid(Q,(0,8.5,318),(48,36.5,46)); zt=Q[:,2]; cx,hw,cf,hd=[f(np.clip(zt,250,300)) for f in _leg]
        fl=3.4+2.6*smooth(292,262,zt); l=(np.hypot((Q[:,0]-cx)/(hw+fl),(Q[:,1]-cf)/(hd+fl))-1)*24; l=np.maximum(l,zt-318); u=smin(d,l,6.0); return np.maximum(u,269.5-Q[:,2])
    m=voxel_sdf_mesh(sdf,(-66,-44,250),(66,60,372),2.4); m=quadriflow(m,1500,sym=False,boundary=False);  fix_orient(m); m.name='Body_Shorts'; m.mat='shorts'; m.outline=0; return m
# ------------------------------------------------------------------ socks
def sock():
    z=np.r_[84.5,84.0,82.8,80.6,79.6,np.linspace(78.4,46,25)]; na=32; a=np.arange(na)/na*2*np.pi; G=[]
    for zz in z:
        cx,hw,cf,hd=[f(zz) for f in _leg]; ca,sa=np.cos(a),np.sin(a); band=smooth(79.2,80.4,zz); e=1.3+0.5*band-0.25*gauss(zz-79.6,.5)
        w=0
        for q,(zc,tilt,ph,amp,wd) in enumerate(((75.5,2.2,.4,1.0,1.7),(70.4,3.0,2.6,1.15,1.9),(65.6,2.4,4.4,1.2,1.8),(60.6,3.2,1.2,1.3,2.0),(55.8,2.0,3.4,1.2,2.0),(51.0,2.4,5.4,1.1,2.0))):
            zl=zc+tilt*np.sin(a+ph)*0.5+0.8*np.sin(2*a+ph*2); w=w+amp*(0.65+0.35*np.cos(a-ph))*gauss(zz-zl,wd)
        e=e+w*(1-band)*1.0; 
        if zz>84.2: e=0.15
        G.append(np.stack([cx+(hw+e)*ca,cf+(hd+e)*sa,np.full(na,zz)],1))
    m=grid(np.array(G),closed_u=True); fix_orient_open(m); m.name='Sock_L'; m.mat='sock'; m.size=(75,40); return m
# ------------------------------------------------------------------ sneakers (local: x across, f along, origin under the ankle)
SHOE_OUTLINE=np.array([(0,67.2),(8.5,65.0),(15.5,57.5),(19.6,46),(20.6,34),(19.0,20),(16.6,6),(16.2,-8),(15.4,-19),(9.5,-26.4),(0,-28.2),(-9.5,-26.4),(-15.4,-19),(-16.0,-8),(-15.8,6),(-17.6,20),(-19.6,34),(-19.0,46),(-14.8,57.5),(-8.0,65.0)],float)   # sole-line outline, + is the outer side
SC=np.array([0,-3.5])
def _dir_param(pts,n):
    c=catmull(pts,1200,True); return c
def shoe_grid():
    nu=56; al=np.arange(nu)/nu*2*np.pi
    O=_dir_param(SHOE_OUTLINE,0); l=np.r_[0,np.cumsum(np.linalg.norm(np.diff(np.vstack([O,O[:1]]),axis=0),axis=1))]; L=l[-1]
    # column spacing: collar angle a <-> outline arclength
    sfrac=np.linspace(0,1,nu,endpoint=False); Ou=np.stack([np.interp(sfrac*L,l,np.r_[O[:,k],O[0,k]]) for k in (0,1)],1)
    half=np.interp(np.where(sfrac<=.5,sfrac,1-sfrac),[0,.05,.12,.2,.3,.4,.5],[0,.10,.30,.62,1.25,2.2,np.pi]); ang=np.where(sfrac<=.5,half,2*np.pi-half)
    # collar edge
    ca=np.stack([12.6*np.sin(ang),SC[1]+15.6*np.cos(ang)],1); zc=np.interp(np.abs(np.where(ang>np.pi,2*np.pi-ang,ang)),[0,.35,.8,1.4,2.1,2.7,np.pi],[56.5,55.0,50.5,47.6,47.4,50.2,51.8])
    z0=sole_top(Ou[:,1])
    v=np.r_[0,.045,.09,.15,.22,.30,.38,.46,.54,.62,.70,.78,.86,.93,1.0]
    toe=np.array([(0,0),(-.012,.11),(.03,.205),(.10,.262),(.20,.298),(.32,.328),(.42,.372),(.51,.43),(.595,.51),(.675,.60),(.75,.695),(.825,.79),(.895,.88),(.95,.945),(1,1)])
    side=np.array([(0,0),(-.16,.07),(-.24,.14),(-.24,.225),(-.16,.32),(-.03,.41),(.12,.495),(.28,.575),(.43,.65),(.57,.72),(.69,.785),(.80,.85),(.89,.91),(.95,.96),(1,1)])
    heel=np.array([(0,0),(-.22,.07),(-.32,.15),(-.30,.24),(-.18,.34),(0,.44),(.20,.53),(.38,.61),(.54,.685),(.66,.75),(.76,.81),(.85,.87),(.92,.925),(.965,.965),(1,1)])
    ab=np.minimum(sfrac,1-sfrac); wt=1-smooth(.02,.24,ab); wh=smooth(.36,.48,ab); ws=1-wt-wh
    G=np.zeros((len(v),nu,3))
    for j in range(len(v)):
        s=wt*toe[j,0]+ws*side[j,0]+wh*heel[j,0]; h=wt*toe[j,1]+ws*side[j,1]+wh*heel[j,1]; xy=Ou+(ca-Ou)*s[:,None]; G[j]=np.stack([xy[:,0],xy[:,1],z0+(zc-z0)*h],1)
    return G,Ou,ca,zc,sfrac
def sole_top(f): return np.interp(f,[-29,-20,-8,4,18,36,52,60,67.5],[19.5,18.8,16.4,13.8,12.2,11.8,12.6,14.2,16.4])
def sole_bot(f): return 0.35+2.6*gauss(f-9,7.0)+4.6*smooth(46,68,f)**1.6+1.0*smooth(-20,-29,f)
def shoe():
    out=[]; G,Ou,ca,zc,sf=shoe_grid(); nu=G.shape[1]
    # upper, with a soft padded collar rolled inwards
    up=[*G]; cen=np.array([0,SC[1]]); e=G[-1]; 
    for s,dz in ((0.985,1.1),(0.94,1.5),(0.88,0.9),(0.85,-1.5),(0.84,-9)): q=e.copy(); q[:,:2]=cen+(e[:,:2]-cen)*s; q[:,2]+=dz; up.append(q)
    m=grid(np.array(up),closed_u=True); fix_orient_open(m); 
    n=corner_normals(m); k=np.argmax(m.V[m.F].mean(1)[:,1]); 
    if n[k].mean(0)[1]<0: m.flip()
    m.name='Shoe_Upper'; m.mat='shoe'; m.size=(170,70); out.append(m); G_=G
    # sole
    rows=[]; f=Ou[:,1]; zt=sole_top(f)+0.6; zb=sole_bot(f); c=np.array([0,18.0]); nrm=norm(np.stack([np.roll(Ou[:,1],-1)-np.roll(Ou[:,1],1),-(np.roll(Ou[:,0],-1)-np.roll(Ou[:,0],1))],1)); nrm*=np.sign((nrm*(Ou-c)).sum(1,keepdims=True))
    for off,h in ((-2.2,1.0),(0.5,1.02),(1.9,.93),(2.2,.72),(1.5,.50),(1.7,.30),(1.5,.12),(.6,.0),(-2.5,-.02)):
        q=Ou+nrm*off; rows.append(np.stack([q[:,0],q[:,1],zb+(zt-zb)*h],1))
    bc=np.array([0,18.,.8]); inner=[]; 
    for s in (.6,.25): q=c+(Ou-c)*s; inner.append(np.stack([q[:,0],q[:,1],sole_bot(q[:,1])],1))
    s=grid(np.array(rows+inner),closed_u=True,cap1=np.array([0,18.,sole_bot(18.)])); fix_orient(s); 
    k=np.argmin(s.V[s.F[:, :3]].mean(1)[:,2]); 
    if corner_normals(s)[k].mean(0)[2]>0: s.flip()
    s.name='Shoe_Sole'; s.mat='sole'; s.smooth_angle=62; s.size=(170,34); out.append(s)
    # surface lookup on the upper
    from scipy.interpolate import RectBivariateSpline
    nv=G.shape[0]; Gx=np.concatenate([G,G[:,:1]],1); ug=np.linspace(0,1,nu+1); vg=np.linspace(0,1,nv); sp=[RectBivariateSpline(vg,ug,Gx[...,k],kx=3,ky=3) for k in range(3)]
    def S(u,v,off=0.): 
        u=np.asarray(u,float)%1.0; v=np.asarray(v,float); p=np.stack([q.ev(v,u) for q in sp],-1); du=np.stack([q.ev(v,u,dy=1) for q in sp],-1); dv=np.stack([q.ev(v,u,dx=1) for q in sp],-1); n=norm(np.cross(du,dv)); s=np.sign((n*(p-np.array([0,18.,10]))).sum(-1,keepdims=True)); return p+n*s*np.asarray(off)[...,None] if np.ndim(off) else p+n*s*off
    # tongue: padded plate rising out of the lacing
    t=np.linspace(0,1,12); wv=np.interp(t,[0,.5,.85,1],[7.2,7.8,8.2,6.4]); spn=np.array([S(0.0,v,0.1) for v in np.linspace(.40,.97,9)]); top=spn[-1]; ext=np.array([top+[0,-1.4,3.6],top+[0,-3.4,6.2]]); C=catmull(np.vstack([spn,ext]),12); T,N,B=frames(C,np.array([0,1.,.3])); th=np.interp(t,[0,.6,.9,1],[.9,1.2,2.0,.5])
    k=12; a=np.arange(k)/k*2*np.pi; ca2,sa2=np.cos(a),np.sin(a); r=(np.abs(ca2)**3+np.abs(sa2)**3)**(-1/3); sec=np.stack([np.stack([ca2*r*w,sa2*r*h-0.10*(ca2*r*w)**2/ w*0.8],1) for w,h in zip(wv,th)]); g=sweep(C,N,B,sec); fix_orient(g); g.name='Shoe_Tongue'; g.mat='shoe'; g.size=(40,34); out.append(g)
    # eyelets + laces
    rowsv=np.array([.47,.56,.65,.74,.83]); ue=np.array([.066,.062,.058,.053,.048]); laces=[]
    ptsL=[S(u,v,1.0) for u,v in zip(ue,rowsv)]; ptsR=[S(1-u,v,1.0) for u,v in zip(ue,rowsv)]
    def lace(pts,r=1.05,n=8): c=catmull(np.array(pts),n); q=tube(c,r,5,up=(0,.4,1),flat=.62); fix_orient(q); return q
    def over(p,q,h): m_=(p+q)/2; up_=norm(np.array([0,.62,.78])); return [p-up_*1.0,p+up_*.7,m_+up_*h,q+up_*.7,q-up_*1.0]
    for i in range(5):
        laces.append(lace(over(ptsL[i],ptsR[i],3.0)))
        if i<4: laces.append(lace(over(ptsL[i],ptsR[i+1],2.5),.95)); laces.append(lace(over(ptsR[i],ptsL[i+1],3.5),.95))
    # bow
    kn=S(0.0,.885,3.6); up_=norm(np.array([0,.62,.78])); fw=norm(np.array([0,.78,-.62]))
    q=tube(np.array([kn+[-2.0,0,0],kn+up_*.5,kn+[2.0,0,0]]),1.9,8,up=up_); fix_orient(q); laces.append(q)
    for sx in (1,-1):
        loop=[kn,kn+[sx*5.5,0,0]+up_*2.4,kn+[sx*12.0,-1,0]+up_*2.2+fw*1.0,kn+[sx*15.2,-1.5,0]+up_*0.2+fw*4.0,kn+[sx*11.5,-.5,0]-up_*.6+fw*5.2,kn+[sx*5.0,0,0]+up_*0.1+fw*2.6,kn+up_*.2]
        laces.append(lace(loop,1.0,20))
        tail=[kn,kn+[sx*4.6,0,0]+up_*1.6+fw*3.2,kn+[sx*9.6,0,0]+up_*0.5+fw*8.6,kn+[sx*14.6,-1.0,0]-up_*2.0+fw*14.4,kn+[sx*17.0,-1.6,0]-up_*4.0+fw*18.6]; laces.append(lace(tail,.95,12))
    L=join(laces,'Shoe_Laces'); L.mat='lace'; L.outline=.8; out.append(L)
    ey=[]
    for p,s_ in [(p,1) for p in ptsL]+[(p,-1) for p in ptsR]:
        a=np.arange(7)/7*2*np.pi; n=norm(p-np.array([0,p[1]-6,p[2]-16])); e1=norm(np.cross(n,[0,1.,0])); e2=np.cross(n,e1); P=p-n*.15+1.5*(np.cos(a)[:,None]*e1+np.sin(a)[:,None]*e2); q=tube(P,.55,3,up=n,closed=True); fix_orient(q); ey.append(q)
    E=join(ey,'Shoe_Eyelets'); E.mat='lace'; E.outline=.5; out.append(E)
    # heel pull tab
    h=S(.5,.90,.4); P=np.array([h+[0,0,-9],h+[0,-1.3,-4.5],h+[0,-2.2,.5],h+[0,-3.0,4.4],h+[0,-1.6,6.4],h+[0,0.6,4.6],h+[0,1.2,1.0]]); C=catmull(P,18); T,N,B=frames(C,np.array([0,-1.,0.2])); sec=np.array([(-2.9,-.55),(2.9,-.55),(2.9,.55),(-2.9,.55)]); g=sweep(C,N,B,np.repeat(sec[None],18,0)); fix_orient(g); g.name='Shoe_HeelTab'; g.mat='shoe'; g.smooth_angle=50; g.size=(12,30); out.append(g)
    # place: ankle position, slight toe-out; sheet scale is already T
    R=rot((0,0,1),-5.0)
    for m in out: m.V=m.V@R.T+np.array([29.0,-1.0,0.0]); m.name+='_L'
    return out
# ------------------------------------------------------------------ hand
SH=np.array([38.,-3.,478.]); EL=np.array([88.,-2.5,399.]); WR=np.array([136.5,3.,326.5])
FD=norm(WR-EL)
def hand_frame():
    X=norm(rot((0,1.,0),0)@FD); X=norm(FD+np.array([.13,.02,.10]))      # slight outward lift like the concept pose
    Yt=np.array([0,1.,0]); Y=norm(Yt-(Yt@X)*X)                           # thumb side = forward
    Z=np.cross(X,Y); Z=Z if Z[0]*1+Z[2]*.6>0 else -Z                     # back of the hand = outward/up
    R=rot(X,-14); Y=R@Y; Z=R@Z; return np.stack([X,Y,Z],1)
HF=hand_frame()
FINGERS={ # base (X,Y,Z), segment lengths, radii, curl per joint, spread. Slim and slightly fanned, so neighbours never fuse and a V sign opens from the knuckle
 'Index':((22.0,7.0,.5),(9.9,6.9,5.6),(2.45,2.18,1.98,1.52),(8,12,8),8),
 'Middle':((23.3,2.35,1.0),(10.9,7.5,5.8),(2.5,2.22,2.02,1.56),(12,14,10),2),
 'Ring':((22.5,-2.4,.7),(10.1,7.1,5.6),(2.4,2.12,1.92,1.48),(16,16,11),-5),
 'Little':((20.2,-6.7,-.1),(7.9,5.5,5.0),(2.1,1.86,1.68,1.32),(20,17,12),-13)}
def finger_joints():
    J={}
    for k,(b,ln,r,cu,sp) in FINGERS.items():
        p=np.array(b,float); P=[p]; yaw=np.radians(sp); pitch=0
        for L,c in zip(ln,cu): pitch+=np.radians(c); d=np.array([np.cos(pitch)*np.cos(yaw),np.sin(yaw)*np.cos(pitch),-np.sin(pitch)]); p=p+d*L; P.append(p)
        J[k]=(np.array(P),r)
    J['Thumb']=(np.array([(5.0,5.2,-2.0),(13.4,10.8,-4.6),(20.4,14.6,-6.6),(26.4,16.8,-8.2)]),(3.6,2.95,2.55,1.9)); return J
JO=finger_joints()
def hand_world(P): return np.asarray(P)@HF.T+WR
def hand_sdf(P):
    d=sd_capsule(P,(-30,0,0),(-2,0,0),7.6,6.2); d=smin(d,sd_ellipsoid(P,(12,0.6,-.4),(15,8.6,4.7)),4.0)
    for k in ('Index','Middle','Ring','Little'):
        J,r=JO[k]; d=smin(d,sd_capsule(P,(4,J[0][1]*.55,0),J[0]-np.array([1.2,0,0]),4.0,r[0]+.55),2.2)
    for k,(J,r) in JO.items():
        q=1e9
        for i in range(3): q=np.minimum(q,sd_capsule(P,J[i],J[i+1],r[i],r[i+1]))
        d=smin(d,q,2.4 if k=='Thumb' else .8)
    d=smin(d,sd_ellipsoid(P,(9.5,6.0,-3.2),(8.5,5.0,3.8)),2.5); return smin(d,sd_ellipsoid(P,(9.5,-5.0,-2.2),(9,4.0,3.6)),2.5)
def hand():
    """box-modelled hand (loops at every finger joint), one Catmull-Clark level, snapped to a smooth implicit hand"""
    cols=np.array([-8.9,-6.2,-4.15,-2.15,0.0,2.1,4.25,6.5,9.3]); V=[];F=[]; base=[None]*9
    st=[(-24,7.3,-7.3,6.9,-6.9),(-13,7.0,-7.0,6.3,-6.3),(-4,6.6,-6.6,5.0,-5.2),(1.5,7.0,-6.8,4.6,-4.9),(6.5,8.4,-7.6,4.5,-5.4),(11.5,9.4,-8.4,4.4,-5.6),(16.5,9.6,-8.8,4.2,-4.8)]
    kx=np.array([19.6,20.6,21.6,22.8,23.4,23.8,23.4,22.6,21.8])
    def ring(x,yh,yl,zt,zb):
        t=(cols-cols[0])/(cols[-1]-cols[0]); y=lerp(yl,yh,t); e=np.sqrt(np.clip(1-((y-(yh+yl)/2)/((yh-yl)/2)*0.80)**2,0,1)); x=np.broadcast_to(x,9); return np.concatenate([np.stack([x,y,zt*e],1),np.stack([x,y,zb*e],1)[::-1]])   # 9 top (low->high y), 9 bottom (high->low y)
    R=[ring(*q) for q in st]+[ring(kx,9.2,-8.8,3.7,-3.4)]
    for r in R: V.extend(r.tolist())
    n=18; idx=lambda j,i:j*n+i%n
    for j in range(len(R)-1):
        for i in range(n):
            if i==8 and j in (4,5): continue            # thumb opening: side quads between stations 4-5-6
            F.append([idx(j,i),idx(j,i+1),idx(j+1,i+1),idx(j+1,i)])
    top=lambda j,c: idx(j,c); bot=lambda j,c: idx(j,17-c); K=len(R)-1
    def extrude(loop,rings,capq):
        prev=loop
        for r in rings:
            k0=len(V); V.extend(np.asarray(r).tolist()); cur=list(range(k0,k0+6))
            for i in range(6): F.append([prev[i],prev[(i+1)%6],cur[(i+1)%6],cur[i]])
            prev=cur
        F.append([prev[0],prev[1],prev[4],prev[5]]); F.append([prev[1],prev[2],prev[3],prev[4]])
    def rings_for(J,rad,stations,side,up,scale=1.12):
        seg=np.diff(J,axis=0); L=np.linalg.norm(seg,axis=1); cum=np.r_[0,np.cumsum(L)]; out=[]
        for q,sc in stations:
            i=min(np.searchsorted(cum,q,side='right')-1,2); t=(q-cum[i])/L[i]; c=J[i]+seg[i]*t; d=seg[i]/L[i]
            if abs(q-cum[1])<1.3 and True: d=norm(seg[0]/L[0]+seg[1]/L[1])
            if abs(q-cum[2])<1.3: d=norm(seg[1]/L[1]+seg[2]/L[2])
            r=lerp(rad[i],rad[i+1],np.clip(t,0,1))*scale*sc; s_=norm(side-(side@d)*d); u_=np.cross(d,s_); u_=u_ if u_@up>0 else -u_
            out.append([c-s_*r*.85+u_*r*.72,c+u_*r*1.12,c+s_*r*.85+u_*r*.72,c+s_*r*.85-u_*r*.72,c-u_*r*1.12,c-s_*r*.85-u_*r*.72])
        return out
    for f,(k,c0) in enumerate((('Little',0),('Ring',2),('Middle',4),('Index',6))):
        J,r=JO[k]; L=np.linalg.norm(np.diff(J,axis=0),axis=1); a_,b_,c_=L; stn=[(a_*.30,1.05),(a_*.68,1),(a_-1.0,1),(a_+1.0,1),(a_+b_*.52,1),(a_+b_-.9,1),(a_+b_+.9,1),(a_+b_+c_*.55,1.02),(a_+b_+c_*.92,.92),(a_+b_+c_+1.15,.55)]
        loop=[top(K,c0),top(K,c0+1),top(K,c0+2),bot(K,c0+2),bot(K,c0+1),bot(K,c0)]; extrude(loop,rings_for(J,r,stn,np.array([0,1.,0]),np.array([0,0,1.])),None)
    J,r=JO['Thumb']; L=np.linalg.norm(np.diff(J,axis=0),axis=1); a_,b_,c_=L; stn=[(a_*.72,1.08),(a_-1.0,1.02),(a_+1.1,1),(a_+b_*.5,1),(a_+b_-1.0,1),(a_+b_+1.0,1.02),(a_+b_+c_*.55,1.04),(a_+b_+c_*.95,.92),(a_+b_+c_+1.4,.52)]
    loop=[top(6,8),top(5,8),top(4,8),bot(4,8),bot(5,8),bot(6,8)]; extrude(loop,rings_for(J,r,stn,np.array([-1.,.25,0]),np.array([0,0.25,1.])),None)
    m=Mesh('Body_Hand_L',np.array(V),np.array(F),mat='skin'); 
    e={}; bad=0
    for f in m.F:
        for i in range(4): k=(f[i],f[(i+1)%4]); bad+=k in e; e[k]=1
    print('hand cage quads',len(m.F),'winding conflicts',bad)
    m=subsurf(m,1); sdf=hand_sdf
    nbr=[set() for _ in m.V]
    for f in m.F:
        for i in range(4): nbr[f[i]].update((f[(i+1)%4],f[(i-1)%4]))
    edge=m.V[:,0]<-23.5
    def proj(V,k=4):
        for _ in range(k):
            h=.05; g=np.stack([sdf(V+[h,0,0])-sdf(V-[h,0,0]),sdf(V+[0,h,0])-sdf(V-[0,h,0]),sdf(V+[0,0,h])-sdf(V-[0,0,h])],1); V=V-norm(g)*np.clip(sdf(V),-1.2,1.2)[:,None]
        return V
    m.V=proj(m.V)
    for _ in range(2): A_=np.array([m.V[list(b)].mean(0) for b in nbr]); Q=proj(0.75*m.V+0.25*A_); m.V=np.where(edge[:,None],m.V,Q)
    # iron out the few quads that folded over at the thumb root and between the fingers
    for it in range(60):
        P_=m.V[m.F]; cn=norm(np.cross(np.roll(P_,-1,1)-P_,np.roll(P_,1,1)-P_)); vn=vertex_normals(m); q_=np.einsum('ijk,ijk->ij',cn,vn[m.F]); q_=q_*np.sign(np.median(q_)); bad=(q_.min(1)<.22); 
        if not bad.any(): break
        act=np.zeros(len(m.V),bool); act[m.F[bad]]=True
        for _ in range(1): act[[j for i in np.where(act)[0] for j in nbr[i]]]=True
        act&=~edge; I=np.where(act)[0]; A_=np.array([m.V[list(nbr[i])].mean(0) for i in I]); q=.4*m.V[I]+.6*A_; m.V[I]=.6*q+.4*proj(q,1)
    print('hand folds left',int(bad.sum()),'after',it,'rounds')
    n=corner_normals(m).mean(1); c=m.V[m.F].mean(1); k=c[:,0]<-8
    if (n[k]*(c[k]*[0,1,1])).sum(1).mean()<0: m.flip()
    m.tag['local']=m.V.copy(); m.V=hand_world(m.V)
    if np.linalg.det(HF)<0: m.flip()
    m.name='Body_Hand_L'; m.mat='skin'; m.size=(60,60); return m
def build():
    L=[leg(),sock(),*shoe(),hand()]; out=[]
    for m in L: out+= [m,m.mirrored(m.name[:-1]+'R')]
    out.append(shorts()); return out
if __name__=='__main__':
    import pickle
    ms=build(); pickle.dump(ms,open(OUT+'/body.pkl','wb')); print('body tris',sum(m.ntri() for m in ms))
