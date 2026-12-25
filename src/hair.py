"""Hair: swept-back cap, bangs, side curtains, side locks, side ponytail with ringlets, pom-pom tie, snap clip."""
import bpy
from core import *
import head, facemesh as fm
from mathutils.bvhtree import BVHTree
rng=np.random.default_rng(7)
CEN=np.array([0,5.,16.])
_hm=head.head_grid(140,170); _bvh=BVHTree.FromPolygons([tuple(v) for v in _hm.V],[tuple(f) if f[3]>=0 else tuple(f[:3]) for f in _hm.F.tolist()])
def skull_r(d):
    d=np.atleast_2d(d); out=np.zeros(len(d))
    for i,v in enumerate(d):
        loc=_bvh.ray_cast(tuple(CEN+v*120),tuple(-v))[0]; out[i]=np.linalg.norm(np.array(loc)-CEN) if loc is not None else 45.
    return out
def shell(P,off):
    """push rough points radially on to the skull surface plus an offset"""
    P=np.atleast_2d(np.asarray(P,float)); d=norm(P-CEN); return CEN+d*(skull_r(d)+np.broadcast_to(off,(len(P),)))[:,None]
def slerp(a,b,t):
    a=norm(a);b=norm(b); w=np.arccos(np.clip((a*b).sum(-1,keepdims=True),-1,1)); s=np.sin(w); s=np.where(s<1e-6,1,s); t=np.asarray(t)[...,None]; return (np.sin((1-t)*w)*a+np.sin(t*w)*b)/s
LENS=10
def section(w,t,ridge=0.0,k=LENS,back=0.45):
    """lens cross-section: domed outside, flatter inside, optional centre ridge"""
    a=np.arange(k)/k*2*np.pi; x=np.cos(a); y=np.sin(a); yy=np.where(y>=0,(1-np.abs(x)**2.2)**0.8*(1+ridge*(1-np.abs(x))),-back*(1-np.abs(x)**2.0)); return np.stack([x*w,yy*t],1)
def clump(P,W,T,up,n=22,k=LENS,ridge=0.15,twist=None,name='Hair',tipcap=True,back=0.45,smooth_path=True,leaf=0):
    """tapered hair lock along points P with outward normals 'up'"""
    P=np.asarray(P,float); C=catmull(P,n) if smooth_path else P; n=len(C); u=np.linspace(0,1,n)
    W=np.interp(u,np.linspace(0,1,len(W)),W) if not callable(W) else W(u); T=np.interp(u,np.linspace(0,1,len(T)),T) if not callable(T) else T(u)
    U=up(C) if callable(up) else np.broadcast_to(np.asarray(up,float),C.shape)
    Tn,N,B=frames(C,U)
    if leaf: W=W*np.sqrt(np.clip(1-np.clip((u-(1-leaf))/leaf,0,1)**2.0,0,1)); T=T*np.sqrt(np.clip(1-np.clip((u-(1-leaf))/leaf,0,1)**2.0,.02,1))
    if twist is not None:
        a=twist(u) if callable(twist) else np.interp(u,np.linspace(0,1,len(twist)),twist); N,B=N*np.cos(a)[:,None]+B*np.sin(a)[:,None],B*np.cos(a)[:,None]-N*np.sin(a)[:,None]
    sec=np.stack([section(max(w,.02),max(t,.02),ridge,k,back) for w,t in zip(W,T)]); m=sweep(C,N,B,sec); fix_orient(m); m.name=name; m.mat='hair'; m.tag.update(path=C,ulen=np.linalg.norm(np.diff(C,axis=0),axis=1).sum(),wid=2*W.max()); return m
radial=lambda C: norm(C-CEN)
ROOT=np.array([23.,-21.,68.]); ROOT_AX=norm(np.array([0.42,-0.55,0.72]))
# ------------------------------------------------------------------ swept-back cap
HAIRLINE=np.array([(0.6,31,64),(-14,32,60),(-27,30,49),(-36.5,25,33),(-41,18,18),(-42,8,11.5),(-41,-1.0,7),(-38,-5.5,-6),(-31,-8.0,-17),(-21,-11,-26),(-11,-12.6,-31),(0,-14.2,-28.5),
 (11,-12.6,-31),(21,-11,-26),(31,-8.0,-17),(38,-5.5,-6),(41,-1.0,7),(42,8,11.5),(41,18,18),(36.5,25,33),(27,30,49),(14,32,60)],float)
def cap():
    H=catmull(HAIRLINE,900,True); H=shell(H,0.6); L=np.r_[0,np.cumsum(np.linalg.norm(np.diff(np.vstack([H,H[:1]]),axis=0),axis=1))]; tot=L[-1]
    # clump borders with uneven widths
    widths=[]; 
    while sum(widths)<tot: widths.append(rng.uniform(8.0,15.0))
    widths=np.array(widths)*tot/sum(widths); br=np.r_[0,np.cumsum(widths)]; nc=len(widths)
    per=7; S=np.concatenate([br[i]+widths[i]*np.array([0,.10,.27,.5,.73,.90,.985])[:per] for i in range(nc)]); U=np.concatenate([[0,.10,.27,.5,.73,.90,.985]]*nc); ci=np.repeat(np.arange(nc),per)
    h=np.stack([np.interp(S%tot,L,np.r_[H[:,k],H[:1,k]]) for k in range(3)],1); d0=norm(h-CEN); dr=norm(ROOT-CEN)
    nt=22; t=np.linspace(0,1,nt)**0.92; e1=norm(np.cross(ROOT_AX,[0,0,1.])); e2=np.cross(ROOT_AX,e1)
    G=np.zeros((nt,len(S),3)); bump=(1-(2*U-1)**2)**0.55; amp=np.repeat(rng.uniform(0.75,1.25,nc),per)
    # where the strand meets the tie
    inc=d0-(d0@dr)[:,None]*dr; al=np.arctan2(inc@e2,inc@e1)
    ring=ROOT+ROOT_AX*1.5+5.4*(np.cos(al)[:,None]*e1+np.sin(al)[:,None]*e2)
    for j,tt in enumerate(t):
        d=slerp(d0,np.broadcast_to(dr,d0.shape),np.full(len(S),tt*0.93)); off=0.9+5.6*smooth(0,0.42,tt)+0.6*np.sin(np.pi*tt)
        depth=2.0*smooth(-0.02,0.16,tt)*(1-0.55*smooth(.6,1,tt)); p=shell(CEN+d*50,off-depth*(1-bump)*amp+0.35*amp*bump*np.sin(np.pi*tt)); w=smooth(0.80,1.0,tt); G[j]=p*(1-w)+ring*w
    # jagged tips along the nape and behind the ears
    nape=smooth(4,-10,h[:,2])[:,None]; ext=(1-np.abs(2*U-1))**1.15*np.repeat(rng.uniform(1.6,4.6,nc),per); tdir=norm(G[0]-G[2]); G[0]+=tdir*(.16*ext[:,None]*nape)      # the edge itself stays an even line; nape() adds the fine hairs
    m=grid(G,closed_u=True); 
    # UV: u in clump units, v along strand
    nu=len(S); uu=np.r_[ci+U,nc]/nc; m.UV=grid(G,closed_u=True,uv=np.stack(np.meshgrid(uu,np.r_[t]),-1)).UV
    n=corner_normals(m).mean(1); c=m.V[m.F].mean(1)-CEN
    if (n*c).sum(1).mean()<0: m.flip()
    m.name='Hair_Cap'; m.mat='hair'; m.tag.update(kind='cap',nc=nc,size=(tot,75)); return m
def nape():
    """fine short hairs along the nape and behind the ears, so the hairline ends softly instead of in a cut edge"""
    r=np.random.default_rng(11); H=shell(catmull(HAIRLINE,900,True),0.6); k=np.where((H[:,2]<4)&(H[:,1]<2))[0]; out=[]
    def on(P,o):
        Q=[];N=[]
        for p,q in zip(P,o): loc,n,_,_=_bvh.find_nearest(tuple(p)); n=np.array(n); n=n if n@(np.array(loc)-np.array([0,-2.,p[2]]))>0 else -n; Q.append(np.array(loc)+n*q); N.append(n)
        return np.array(Q),np.array(N)
    up=lambda C: on(C,np.zeros(len(C)))[1]
    n=30; s=np.linspace(k[0]+4,k[-1]-4,n)+r.uniform(-7,7,n)
    for q in s:
        p=H[int(np.clip(q,0,899))]; _,nn=on(p[None],[0]); nn=nn[0]; away=norm(p-ROOT); d=.45*away+np.array([0,.10,-.85])+np.array([-.10*np.sign(p[0]),r.uniform(-.15,.15),0]); d=norm(d-(d@nn)*nn); L=r.uniform(4.2,8.2); sd=norm(np.cross(nn,d))*r.uniform(-1.6,1.6)
        P=np.array([p-d*5,p-d*1.5,p+d*L*.45,p+d*L+sd]); P,_=on(P,[.7,.8,.65,.40]); m=clump(P,[1.5,r.uniform(1.5,2.3),r.uniform(1.0,1.5),.06],[.45,.60,.42,.05],up,9,name='Hair_SideNape',k=5,ridge=0); m.tag['kind']='under'; m.outline=.6; out.append(m)
    return out
def undercap():
    """plain dark layer directly on the scalp so no skin can show between locks"""
    H=shell(catmull(HAIRLINE,72,True),0.35); d0=norm(H-CEN); top=norm(np.array([0,-6.,60.])); nt=9; G=[]
    for tt in np.linspace(0,0.97,nt): G.append(shell(CEN+slerp(d0,np.broadcast_to(top,d0.shape),np.full(len(H),tt))*50,0.35+2.0*smooth(0,.3,tt)))
    m=grid(np.array(G),closed_u=True,cap1=shell(CEN+top[None]*50,2.3)[0]); n=corner_normals(m).mean(1); c=m.V[m.F].mean(1)-CEN
    if (n*c).sum(1).mean()<0: m.flip()
    m.name='Hair_Under'; m.mat='hair'; m.tag.update(kind='under'); m.outline=0; return m
# ------------------------------------------------------------------ front hair
OF=np.array([0.6,28,68.])
leafy=lambda q: (q[0],q[1],[*q[2][:-1],q[2][-2]*.92],[*q[3][:-1],q[3][-2]*.9])
BANGS=[(-18.3,-15.4),(-15.4,-9.8),(-9.8,-4.9),(-4.9,.2),(.2,2.5),(2.5,9.1),(9.1,12.7),(12.7,15.6)]
SLITS=[(3.0,10),(.75,8),(0,3),(1.25,11),(.0,3),(.85,6),(1.9,15),(.25,4),(1.3,7)]      # gap at the tips and how far up it runs, border by border (from the drawing)
def bang_z(i): a,b=BANGS[i]; return 12.35+.03*abs((a+b)/2+1.4)+[.95,.0,.30,-.20,.42,-.12,.25,.80][i]
def front():
    out=[]
    def lock(pts,off,W,T,name,n=20,**k):
        P=shell(np.array(pts,float),0.0); d=norm(P-CEN); o=np.interp(np.linspace(0,1,len(pts)),np.linspace(0,1,len(off)),off); P=P+d*o[:,None]; m=clump(P,W,T,radial,n,name=name,**k); m.tag.setdefault('kind','lock'); out.append(m); return m
    # centre bangs: blunt cut just above the lashes, split into uneven strands whose tips leave thin slits
    for i,(a,b) in enumerate(BANGS):
        x=(a+b)/2; w=(b-a)/2; zc=bang_z(i); lf=[0,.35,-.1,.45,.05,.4,-.05,.3][i]
        zz=np.array([68.5,63,50,38,30,23,17.5,zc]); ff=np.array([24,39,52,57.1,59.0,60.0,60.2,60]); kx=np.array([.18,.55,.90,.97,.99,1,1.003,1.005]); fw=np.array([.42,.86,1.16,1.22,1.19,1.14,1.08,1.02])
        def edge(g,h): r=np.clip(1-(zz-zc)/h,0,1)**.8; return -w*(fw-1)*(1-r)+g/2*r
        eL=a+edge(*SLITS[i]); eR=b-edge(*SLITS[i+1]); cx=(eL+eR)/2; W_=(eR-eL)/2; pts=np.stack([np.where(kx<.8,.6,0)+cx*kx,ff,zz],1)
        lock(pts,np.array([4.2,6.2,7.4,7.9,8.1,8.2,8.0,7.6])+lf,W_,[1.4,2.3,2.7,2.55,2.35,2.1,1.75,1.15],'Hair_Bangs',n=24,ridge=0.12,k=10)
    # curtains, character's right (image left): overlapping locks with a filled layer underneath
    R=[([(-1,27,68),(-12.4,39.5,60),(-21.9,46.7,45),(-30.4,43.0,27.3),(-36.9,34.6,12),(-40.2,28.0,1.0)],[4.8,6.9,7.3,6.5,4.6,3.0],[1.9,6.3,8.3,8.3,6.4,1.0],[1.4,2.8,3.0,2.7,2.1,.6]),
       ([(-2,25,68),(-18,34,60),(-32,36,42),(-40,28,23),(-43.5,20,6),(-44.5,15,-6)],[5.0,7.0,7.4,6.4,5.0,3.6],[1.8,5.6,7.6,7.6,6.0,1.0],[1.4,2.9,3.3,3.1,2.4,.6]),
       ([(-2,22,68.5),(-21,27,60),(-38,24,41),(-44.5,17,22),(-46,10,7),(-46.5,6,-3)],[4.8,6.8,7.4,6.8,6.2,5.2],[1.8,5.8,7.8,7.6,5.8,0.9],[1.4,2.8,3.3,3.1,2.4,.6]),
       ([(-3,18,69),(-23,18,61),(-41,13,41),(-46.5,7,24),(-47.5,1,12),(-47,-3,5)],[4.4,6.4,7.0,6.6,6.2,5.6],[1.8,5.8,7.4,6.8,5.0,0.8],[1.4,2.6,3.0,2.8,2.2,.6]),
       ([(-2,22,67),(-18,29,58),(-34,29,40),(-41.5,22,20),(-43.5,15,5)],[2.2,3.2,3.4,3.0,2.4],[3,9,12,11,7],[1,1.8,2.2,2.0,1.0])]
    for i,q in enumerate(R): lock(*(leafy(q) if i<4 else q),'Hair_SideR' if i<4 else 'Hair_SideUnder',n=26,ridge=0.18 if i<4 else 0,leaf=.40 if i<4 else .30)
    # character's left: hair pinned back by the clip, sweeping over the ear
    Lq=[([(1.4,27,68),(11.6,39.9,60),(20.3,47.4,45),(28.6,44.0,28.2),(35.9,35.4,13),(39.9,28.0,1.0)],[4.8,6.9,7.3,6.5,4.6,3.0],[1.9,7.2,9.0,8.9,6.8,1.0],[1.4,2.8,3.0,2.7,2.1,.6]),
        ([(3,25,68),(18,34,60),(31,37,43),(39.5,29,25),(44,18,14),(45,7,11.5)],[5.0,7.0,7.4,6.4,4.8,3.4],[1.8,5.6,7.6,7.6,5.8,0.9],[1.4,2.9,3.3,3.0,2.2,.5]),
        ([(4,21,69),(21,26,60),(37,24,42),(44.5,15,27),(47,4,19),(46,-7,16)],[4.6,6.6,7.0,6.2,5.0,3.6],[1.8,5.6,7.4,7.0,5.0,0.8],[1.4,2.7,3.1,2.8,2.0,.5]),
        ([(2,22,67),(18,29,58),(34,29,40),(41.5,21,22),(43.5,14,10)],[2.2,3.2,3.4,3.0,2.2],[3,9,12,11,7],[1,1.8,2.2,2.0,1.0])]
    for i,q in enumerate(Lq): lock(*(leafy(q) if i<3 else q),'Hair_SideL' if i<3 else 'Hair_SideUnder',n=26,ridge=0.18 if i<3 else 0,leaf=.40 if i<3 else .30)
    return out
# ------------------------------------------------------------------ side locks with a curl
def helix_lock(spine,W,T,r,turns,t0,phase,n,name,hand=1,rtip=1.0,up=None,k=8,ridge=.12):
    C=catmull(spine,n); u=np.linspace(0,1,n); Tn,N,B=transport(C,up if up is not None else np.array([0,1.,0])); g=smooth(t0,min(t0+.30,1),u)*(1-(1-rtip)*smooth(.85,1,u)); a=phase+hand*2*np.pi*turns*np.clip((u-t0)/(1-t0),0,1)**0.95
    rad=np.cos(a)[:,None]*N+np.sin(a)[:,None]*B; P=C+rad*(r*g)[:,None]-(np.cos(phase)*N+np.sin(phase)*B)*(r*g*0.0)[:,None]
    base=(up if up is not None else np.array([0,1.,0])); U=norm(rad*g[:,None]+np.broadcast_to(base,P.shape)*(1-g)[:,None]+1e-6); m=clump(P,W,T,lambda c:U,n,k=k,ridge=ridge,name=name,smooth_path=False,back=0.8); m.tag['kind']='curl'; return m
def sidelocks():
    out=[]
    for sx,spine,ph,hd in ((-1,[(-37.5,31,16),(-40.2,25.5,2),(-41,21.5,-10),(-41,19.5,-21),(-40.5,19,-32),(-40,19,-41),(-39.5,19,-48)],0.4,1),(1,[(36.5,33,16),(39.4,26.5,2),(40,22,-10),(39.6,20,-21),(38.6,19.5,-32),(37.6,19.5,-41),(37,19.5,-49)],2.6,-1)):
        n=66; up=norm(np.array([sx*0.75,0.65,0])); nm='Hair_LockR' if sx<0 else 'Hair_LockL'
        out.append(helix_lock(spine,[2.3,3.0,2.8,2.6,2.7,2.6,2.0,.25],[1.2,1.7,1.7,1.6,1.7,1.6,1.3,.2],4.0,1.5,0.50,ph,n,nm,hd,up=up))
        s2=np.array(spine)+[sx*0.9,1.2,0]; s2[:,0]+=sx*np.linspace(0,2.4,len(s2)); s2[-1,2]+=9; s2[-2,2]+=5
        out.append(helix_lock(s2,[.4,.55,.5,.5,.5,.45,.35,.1],[.4,.5,.45,.45,.45,.4,.3,.1],3.0,.9,0.55,ph+.8,40,nm,hd,up=up,k=5))
    return out
# ------------------------------------------------------------------ ponytail
SPINE=np.array([(23,-21,68),(29,-29,80),(39,-39,81),(50,-47.5,66),(57,-52,45),(60.5,-53,22),(61,-52,0),(60,-50,-20),(58.5,-48,-38),(57.5,-47,-50)],float)
def ponytail():
    out=[]; n=70; S=catmull(SPINE,400); u4=np.linspace(0,1,400); T4,N4,B4=transport(S,np.array([-1.,0.2,0.3]))
    env=lambda u: np.interp(u,[0,.05,.14,.30,.46,.62,.80,1],[3.2,4.6,7.6,10.2,11.2,12.6,14.6,17.0])
    ang=np.linspace(0,2*np.pi,7,endpoint=False)+np.array([0,.12,-.1,.1,0,-.1,.08]); ends=[1.0,.88,.97,.84,1.0,.90,.95]; hands=[1,-1,1,-1,1,1,-1]; phs=[.3,2.2,4.0,1.2,5.4,3.1,.9]; tn=[1.95,1.7,2.1,1.65,1.9,1.75,2.0]
    specs=[(a,1.0 if i%2==0 else .92,ends[i],7.7,hands[i],phs[i],tn[i]) for i,a in enumerate(ang)]+[(a,.36,e,7.6,h,p,1.8) for a,e,h,p in ((0.9,.86,1,0),(3.6,.91,-1,2))]
    for i,(a,rho,end,w,hd,ph,turns) in enumerate(specs):
        u=np.linspace(0,end,n); ev=lambda A: np.stack([np.interp(u,u4,A[:,k]) for k in range(3)],1); C=ev(S);N=norm(ev(N4));B=norm(ev(B4)); a2=a+0.5*u; rad=np.cos(a2)[:,None]*N+np.sin(a2)[:,None]*B
        base=C+rad*(env(u)*rho)[:,None]
        # big ringlets: wide ribbon wound around its own axis from the middle of the tail down
        g=smooth(.34,.62,u); q=np.clip((u-.32)/(end-.32),0,1); th=ph+hd*2*np.pi*turns*q**1.05; r=(6.6 if rho>.5 else 4.2)*g*(1-.18*smooth(.8,1,q))
        T,N1,B1=transport(base,rad[0]); cr=np.cos(th)[:,None]*N1+np.sin(th)[:,None]*B1; P=base+cr*r[:,None]
        hook=smooth(.90,1.0,q); P+=rad*(5.0*hook)[:,None]; P[:,2]+=6.5*hook**1.5
        U=norm(rad*(1-g)[:,None]+cr*(g+.001)[:,None]); v=u/end
        W=np.interp(v,[0,.05,.16,.34,.5,.68,.84,.93,1],[2.2,3.0,5.0,6.2,5.4,4.9,4.3,3.0,.2])*w/6.6; Th=np.interp(v,[0,.1,.28,.5,.8,.93,1],[1.8,2.7,3.6,2.7,2.1,1.5,.2])
        m=clump(P,W,Th,lambda c:U,n,k=8,ridge=.22,name='Hair_Tail',smooth_path=False,back=.55); m.tag['kind']='tail'; m.tag['u']=u; out.append(m)
    # loose thin strands on the outside
    for a,end in ((0.2,.80),(5.6,.74)):
        u=np.linspace(0,end,46); C=np.stack([np.interp(u,u4,S[:,k]) for k in range(3)],1); P=C+np.stack([7+10*smooth(0,.4,u)+4*np.sin(u*9),-2-3*u,4*smooth(0,.2,u)],1); m=clump(P,[.3,.6,.6,.5,.1],[.3,.5,.5,.4,.1],lambda c:np.array([1.,0,0]),46,k=5,name='Hair_Tail',smooth_path=False); m.tag['kind']='tail'; out.append(m)
    return out
def strays():
    out=[]
    P=shell(np.array([(-20,24,58),(-36,18,42)]),[6.8,7.2]); pts=np.vstack([P,[(-52,20,33),(-62,24,28.5),(-72,28,28),(-80,30,31)]]); m=clump(pts,[.26,.30,.26,.20,.14,.05],[.26,.28,.24,.19,.13,.05],np.array([0,1.,0]),30,k=5,name='Hair_Stray'); m.tag['kind']='stray'; m.outline=1; m.ow=np.full(len(m.V),.5); out.append(m)
    return out
# ------------------------------------------------------------------ accessories
def pom(c,r,seed,name):
    import bmesh
    from mathutils import noise,Vector
    bm=bmesh.new(); bmesh.ops.create_icosphere(bm,subdivisions=3,radius=1.0); V=np.array([v.co[:] for v in bm.verts]); F=np.array([[v.index for v in f.verts]+[-1] for f in bm.faces]); bm.free()
    d=np.array([noise.noise(Vector(v*5.6)+Vector((seed,0,0)))*0.15+noise.noise(Vector(v*2.0)+Vector((0,seed,0)))*0.05+noise.noise(Vector(v*11)+Vector((0,0,seed)))*0.07 for v in V]); V=V*(1+d)[:,None]*r
    m=Mesh(name,V+c,F,mat='pom'); m.UV[:,:3,:]=0; fix_orient(m); m.smooth_angle=180; return m
def accessories():
    out=[pom(np.array([15.5,-13.,83.]),8.8,3.1,'Acc_Pom_A'),pom(np.array([32.,-17.,79.5]),9.6,9.7,'Acc_Pom_B')]
    a=np.arange(28)/28*2*np.pi; e1=norm(np.cross(ROOT_AX,[0,0,1.])); e2=np.cross(ROOT_AX,e1); C=ROOT+ROOT_AX*2.2; P=C+6.3*(np.cos(a)[:,None]*e1+np.sin(a)[:,None]*e2); t=tube(P,2.0,8,up=ROOT_AX,closed=True); fix_orient(t); t.name='Acc_HairTie'; t.mat='pom'; out.append(t)
    # snap clip: rounded long triangle frame lying on the hair
    A=np.array([20.8,47.5,24.0]); Bp=np.array([38.6,30.,36.]); n=132; L=1.0
    prof=np.array([(0.0,0),(0.0,2.2),(0.05,3.25),(0.16,3.3),(0.5,2.45),(0.86,1.55),(0.97,1.1),(1.0,0),(0.97,-1.1),(0.86,-1.55),(0.5,-2.45),(0.16,-3.3),(0.05,-3.25),(0.0,-2.2)]); pr=catmull(prof*[23.,1],n,True)/[23.,1]
    mid=shell(slerp(norm(A-CEN)[None],norm(Bp-CEN)[None],np.linspace(0,1,40)[:,None]).reshape(-1,3)*50+CEN,10.4); tm=np.linspace(0,1,40); Tn=tangents(mid); Nn=norm(mid-CEN); Bn=np.cross(Tn,Nn)
    f=lambda A_,q: np.stack([np.interp(q,tm,A_[:,k]) for k in range(3)],1); P=f(mid,pr[:,0])+f(Bn,pr[:,0])*pr[:,1:2]; Np=norm(f(Nn,pr[:,0]))
    T,N,B=frames(P,Np,True); sec=np.array([(-1,-.8),(1,-.8),(1,.45),(.55,.8),(-.55,.8),(-1,.45)])*[.95,.95]; m=sweep(P,N,B,np.repeat(sec[None],n,0),closed_path=True); fix_orient(m); m.name='Acc_HairClip'; m.mat='clip'; m.smooth_angle=50; out.append(m)
    return out
def build():
    ms=[undercap(),cap(),*nape(),*front(),*sidelocks(),*ponytail(),*strays(),*accessories()]
    for m in ms: m.V=m.V+head.HEAD0
    return ms
