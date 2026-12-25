"""Empire-waist dress and open cardigan (character's own clothes from the concept art)."""
import bpy, pickle
from core import *
from body import SH,EL,WR,FD
from scipy.spatial import cKDTree
rng=np.random.default_rng(11)
# ------------------------------------------------------------------ dress
DR=np.array([(476,27.5,23.0,-19.5),(473,29.5,25.2,-20.6),(470,30.5,26.6,-21),(460,33,31,-22.5),(448,35,35,-23.5),(436,36,37.4,-24),(426,35.8,37.8,-24),(422,35.2,37.0,-23.5),(418,36.2,38.0,-24),(410,39.2,40.4,-25.5),(395,44,43.4,-27.5),(375,50,47.4,-31),(350,56.4,51.8,-35),(325,62.4,56,-38.6),(300,69,60.6,-43),(280,74.4,64.6,-46.5),(262,79.0,68.0,-49.5)],float)[::-1]
_dr=[PchipInterpolator(DR[:,0],DR[:,k]) for k in (1,2,3)]
def dress_base(z,a):
    """a=0 -> character's left (+x), pi/2 -> front"""
    w,ff,fb=[f(np.clip(z,262,476)) for f in _dr]; p=lerp(2.05,2.3,smooth(330,440,z)); ca,sa=np.cos(a),np.sin(a); r=(np.abs(ca)**p+np.abs(sa)**p)**(-1/p); cf=(ff+fb)*0.5*0+4.0*smooth(440,300,z)+3.0
    return np.stack([w*ca*r,np.where(sa>=0,cf+(ff-cf)*sa*r,cf+(cf-fb)*sa*r),z],-1)
NL,PC=12,12; NC=NL*PC
LW=np.array([1.10,.86,1.22,.92,1.08,.84,1.0,1.12,.88,1.05,.95,1.0]); LW=LW/LW.sum(); LB=np.r_[0,np.cumsum(LW)]; LH=np.array([7.2,5.8,8.4,6.0,7.6,5.6,6.6,7.0,5.8,7.0,6.0,6.8])
def dress():
    t=np.arange(PC)/PC; u=np.concatenate([LB[i]+LW[i]*t for i in range(NL)]); lob=np.repeat(np.arange(NL),PC); tt=np.tile(t,NL); a0=np.pi*2*u+0.32
    z=np.r_[476,474.6,472.4,470.6,461,449,438,430,425.4,423.2,422.0,420.6,418,412,404,394,382,367,350,334,318,304,291,279,269,263.2,262.0]
    G=[]; gat=np.where(np.arange(NC)%4==0,-1.0,np.where(np.arange(NC)%4==2,1.0,0.15)); jit=np.repeat(rng.uniform(.6,1.25,NC//4),4)
    for zz in z:
        s=smooth(424,262,zz); g=(0.42*smooth(424,330,zz)+0.68*smooth(332,268,zz)) if zz<424 else 0.
        sk=tt+0.10*np.sin(np.pi*tt)*np.where(lob%2,1,-1); prof=np.sin(np.pi*np.clip(sk,0,1))**0.72-0.62
        hz=zz+ (1.6*np.cos(2*np.pi*(u*3+.15))+1.1*np.sin(2*np.pi*u*5))*smooth(300,262,zz)-2.2*np.clip(np.sin(a0),0,1)*smooth(320,262,zz)
        P=dress_base(np.full(NC,zz),a0); c=np.array([0,5.]); n=norm(P[:,:2]-c); off=prof*LH[lob]*g*1.0
        gw=1.5*np.exp(-np.clip(422-zz,0,99)/19.)*(zz<=422)+1.35*np.exp(-np.clip(zz-422,0,99)/10.)*(zz>422); off=off+gat*jit*gw*(1-gauss(zz-422,.9)*.75)
        P[:,:2]+=n*off[:,None]; P[:,2]=hz; G.append(P)
    G=np.array(G)
    # rolled neckline, tucked in
    top=G[0].copy(); c=np.array([0,3.]); d=norm(top[:,:2]-c); r1=top.copy(); r1[:,:2]-=d*1.4; r1[:,2]+=.25; r2=top.copy(); r2[:,:2]-=d*3.2; r2[:,2]-=3.0
    # hem thickness and inner lining
    h=G[-1]; dh=norm(h[:,:2]-np.array([0,5.])); i1=h.copy(); i1[:,:2]-=dh*1.3; i1[:,2]+=.25; inn=[i1]
    for zz in (269,279,291,304,318,334,350): j=np.argmin(np.abs(z-zz)); q=G[j].copy(); q[:,:2]-=norm(q[:,:2]-np.array([0,5.]))*1.8; inn.append(q)
    rows=np.array([r2,r1,*G,*inn]); vv=np.r_[-.03,-.015,(476-z)/214.,1.012,*np.linspace(1.04,1.40,7)]      # the lining has the same rows as the outside, so both bend at the same places
    uu=np.r_[u,1.0]; m=grid(rows,closed_u=True,uv=np.stack(np.meshgrid(uu,vv),-1)); fix_side(m,np.array([0,5.]),lambda c:(c[:,2]>300)&(np.arange(len(c))<len(G)*NC)); m.name='Dress'; m.mat='dress'; m.size=(430,250); m.tag['rows']=len(rows); m.tag['z']=z
    # shoulder straps
    out=[m]
    pts=[(26.6,17.5,470),(28.6,15.5,477.5),(29.9,8.5,483.6),(30.0,-1,485.2),(29.0,-10,482.2),(26.4,-17.0,475.5),(24.0,-20.2,469.5)]; C=catmull(np.array(pts,float),18); T,N,B=frames(C,norm(C-np.array([10,2,455]))); sec=np.array([(-2.6,-.4),(2.6,-.4),(2.6,.5),(-2.6,.5)]); st=sweep(C,N,B,np.repeat(sec[None],18,0)); fix_orient(st); st.name='Dress_Strap_L'; st.mat='dress'; st.smooth_angle=50; st.size=(12,50); out+=[st,st.mirrored('Dress_Strap_R')]
    return out
def fix_side(m,ax,sel):
    n=corner_normals(m).mean(1); c=m.V[m.F].mean(1); k=sel(c); r=np.c_[c[:,:2]-ax,np.zeros(len(c))]
    if (n[k]*r[k]).sum(1).mean()<0: m.flip()
# ------------------------------------------------------------------ cardigan
CT=np.array([(508,54,12,-17),(498,55,21,-22),(485,56,29,-27),(470,57,35.5,-30),(450,58,39.5,-32),(430,59.2,43,-33.4),(410,60.8,47.2,-35),(380,63.6,53.4,-38.4),(355,66.4,59,-42.4),(340,68.6,62.4,-45.2),(331,69.6,64.2,-46.8),(326,68.0,63,-45.6),(318,67.6,62.8,-45.2),(306,67.6,62.8,-45.2)],float)[::-1]
_ct=[PchipInterpolator(CT[:,0],CT[:,k]) for k in (1,2,3)]
S0=np.array([40.,-3.,473.]); E0=np.array([87.5,-2.5,397.5]); C0=WR-FD*17.0; C1=WR+FD*0.8
def arm_param(P):
    """distance along the arm (0..1 at the cuff), axis point, segment dir"""
    A=[S0,E0,C0]; L1=np.linalg.norm(E0-S0); L2=np.linalg.norm(C0-E0); d1=(E0-S0)/L1; d2=(C0-E0)/L2
    t1=np.clip((P-S0)@d1,-3.0,L1); t2=np.clip((P-E0)@d2,0,1e9); q1=S0+t1[:,None]*d1; q2=E0+t2[:,None]*d2; r1=np.linalg.norm(P-q1,axis=1); r2=np.linalg.norm(P-q2,axis=1); u=r1<=r2
    s=np.where(u,t1,L1+t2)/(L1+L2); q=np.where(u[:,None],q1,q2); d=np.where(u[:,None],d1,d2); return s,q,d,np.where(u,r1,r2),L1+L2
RAD=PchipInterpolator([-.4,0,.12,.3,.52,.7,.86,.94,.985,1.02,1.3],[20,20.2,20.4,19.8,19.4,20.8,21.6,20.4,15.8,13.0,13.0])
def is_sleeve(P):
    Q=np.c_[np.abs(P[:,0]),P[:,1:]]; s,q,d,r,L=arm_param(Q); return ((r-RAD(np.clip(s,-.4,1.3)))<torso_d(Q)-0.3)&(s>.06)
def arm_angle(P,q,d):
    f=norm(np.array([0,1.,0])-d*(d[:,1:2])); o=np.cross(d,f); v=P-q; return np.arctan2((v*o).sum(1),(v*f).sum(1))   # 0 = forward
def torso_d(P):
    x,f,z=np.abs(P[:,0]),P[:,1],P[:,2]; zc=np.clip(z,306,508); w,ff,fb=[g(zc) for g in _ct]; cf=4.0; dep=np.where(f>=cf,ff-cf,cf-fb); p=2.35; k=((x/w)**p+(np.abs(f-cf)/dep)**p)**(1/p); d=(k-1)*np.minimum(w,dep)*0.9
    ztop=np.interp(x,[0,16,24,40,54,64,80],[503.5,502.5,500,493.6,486.5,474,440])-9.0*((f+3)/19.)**2; return smax(d,(z-ztop)*0.8,9.)
def folds(P,s,ang):
    """soft cloth folds on sleeves, more at the elbow bend and above the cuff"""
    inner=0.5+0.5*np.cos(ang-np.radians(150)); e=gauss(s-.53,.10)*(.35+.65*inner)*np.cos(2*np.pi*((s-.53)*6.5+.45*np.cos(ang-np.radians(60))))
    c=gauss(s-.86,.075)*np.cos(2*np.pi*((s-.86)*8.0+.38*np.sin(ang*2+.6)+.2*np.cos(ang))); u=gauss(s-.24,.10)*inner*np.cos(2*np.pi*((s-.24)*5+.6*np.cos(ang-np.radians(40)))); return 1.7*e+1.35*c+1.0*u
def card_sdf(P,wr=True):
    Q=P.copy(); Q[:,0]=np.abs(Q[:,0]); s,q,d,r,L=arm_param(Q); a=r-RAD(np.clip(s,-.4,1.3)); 
    if wr: a=a-folds(Q,s,arm_angle(Q,q,d))*smooth(.08,.2,s)
    t=torso_d(Q)
    if wr:   # hanging folds from the shoulders and blousing over the rib band
        x,f,z=Q[:,0],Q[:,1],Q[:,2]; t=t-0.9*smooth(470,400,z)*np.sin(x*.17+(f>4)*1.7+.012*z)*smooth(306,340,z)-0.9*gauss(z-338,9)*np.sin(np.arctan2(f-4,x)*11+.6)
    return smin(t,a,13.0)
def gap(z): return np.where(z<473,15.4+.168*(473-z),15.4+9.2*(np.clip((z-473)/27.,0,1.4))**1.5)
def cut_front(P):  # >0 keep
    x,f,z=np.abs(P[:,0]),P[:,1],P[:,2]; g=np.where(f>2,x-gap(z),30.); nk=(np.hypot(x/23.6,(f+0.8)/17.2)-1)*20; nk=np.where(z>452,nk,30.); return smin(g,nk,6.0)
def cut_hem(P): return P[:,2]-327.0
def cut_cuff(P): return -((P*[1,1,1]-C0)@FD)
def clip(V,F,val):
    """keep val>=0 part of a triangle mesh"""
    V=list(map(tuple,V)); val=list(val); cache={}; out=[]
    def mid(a,b):
        k=(min(a,b),max(a,b))
        if k not in cache:
            t=val[a]/(val[a]-val[b]); pa,pb=np.array(V[a]),np.array(V[b]); cache[k]=len(V); V.append(tuple(pa+(pb-pa)*t)); val.append(0.0)
        return cache[k]
    for t in F:
        s=[val[i]>=0 for i in t]; n=sum(s)
        if n==3: out.append(t)
        elif n==0: continue
        else:
            poly=[]
            for i in range(3):
                a,b=t[i],t[(i+1)%3]
                if s[i]: poly.append(a)
                if s[i]!=s[(i+1)%3]: poly.append(mid(a,b))
            for i in range(1,len(poly)-1): out.append([poly[0],poly[i],poly[i+1]])
    V=np.array(V); F=np.array(out); 
    # drop tiny slivers by welding close vertices
    k=np.round(V/0.05).astype(np.int64); _,ix,inv=np.unique(k,axis=0,return_index=True,return_inverse=True); inv=inv.ravel(); F=inv[F]; F=F[(F[:,0]!=F[:,1])&(F[:,1]!=F[:,2])&(F[:,0]!=F[:,2])]; u=np.unique(F); mp=-np.ones(len(ix),int); mp[u]=np.arange(len(u)); return V[ix][u],mp[F]
def grad(fn,P,h=.08): return np.stack([fn(P+np.eye(3)[i]*h)-fn(P-np.eye(3)[i]*h) for i in range(3)],1)/(2*h)
def newton(P,fns,it=8):
    for _ in range(it):
        for fn in fns:
            g=grad(fn,P); v=fn(P); P=P-g*(np.clip(v,-3,3)/np.maximum((g*g).sum(1),.05))[:,None]
    return P
def cardigan():
    from skimage.measure import marching_cubes
    h=2.0; lo=np.array([-4.,-54,300]); hi=np.array([150.,74,514]); ax=[np.arange(lo[i],hi[i]+h,h) for i in range(3)]; X=np.stack(np.meshgrid(*ax,indexing='ij'),-1).reshape(-1,3)
    D=np.concatenate([card_sdf(X[i:i+300000]) for i in range(0,len(X),300000)]).reshape([len(a) for a in ax]); v,f,_,_=marching_cubes(D,0,spacing=(h,)*3); v=v+lo
    for fn in (lambda P:P[:,0],cut_front,cut_hem,lambda P: np.where(P[:,0]>90,cut_cuff(P),30.)): v,f=clip(v,f,fn(v))
    # keep biggest component
    import scipy.sparse as sp; from scipy.sparse.csgraph import connected_components
    e=np.concatenate([f[:,[0,1]],f[:,[1,2]]]); nc,lb=connected_components(sp.csr_matrix((np.ones(len(e)),(e[:,0],e[:,1])),shape=(len(v),)*2),directed=False); big=np.argmax(np.bincount(lb[f[:,0]])); f=f[lb[f[:,0]]==big]; u=np.unique(f); mp=-np.ones(len(v),int); mp[u]=np.arange(len(u)); v=v[u]; f=mp[f]
    m=Mesh('Cardigan',v,np.c_[f,np.full(len(f),-1)],mat='cardigan'); q=quadriflow(m,2100,boundary=True); print('cardigan quads (half)',len(q.F),'from',len(f))
    # snap borders and relax on the cloth surface
    from facemesh import boundary_loops
    V=q.V; lab=np.zeros(len(V),int); 
    for L in boundary_loops(q.F):
        L=np.array(L); P=V[L]; vals=np.stack([np.abs(P[:,0]),np.abs(cut_front(P)),np.abs(cut_hem(P)),np.where(P[:,0]>90,np.abs(cut_cuff(P)),99.)],1); lab[L]=np.argmin(vals,1)+1
    sd=lambda P: card_sdf(P); fx=lambda P:P[:,0]
    c1=np.where(lab==1)[0]; corner=c1[np.argmax(V[c1,2])]
    def snap(V):
        V=V.copy()
        for k,fn in ((1,fx),(2,cut_front),(3,cut_hem),(4,cut_cuff)):
            I=np.where(lab==k)[0]
            if len(I): V[I]=newton(V[I],[sd,fn],6)
        I=np.where(lab==0)[0]; V[I]=newton(V[I],[sd],3); V[lab==1,0]=0; p=newton(V[[corner]],[sd,cut_front,fx],10)[0]; p[0]=0; V[corner]=p; return V
    nb=[set() for _ in V]
    for f_ in q.F:
        for i in range(4): nb[f_[i]].update((f_[(i+1)%4],f_[(i-1)%4]))
    nbl=[np.array([j for j in b if lab[i]==0 or lab[j]==lab[i]],int) for i,b in enumerate(nb)]
    V=snap(V)
    for _ in range(6): A=np.array([V[b].mean(0) if len(b)>1 else V[i] for i,b in enumerate(nbl)]); V=snap(0.5*V+0.5*A)
    q.V=V
    # mirror + weld at the back seam
    N=len(V); mid=lab==1; mp=np.arange(N)+N; mp[mid]=np.where(mid)[0]; V2=np.vstack([V,V*[-1,1,1]]); F2=np.vstack([q.F,mp[q.F][:,::-1]]); lab2=np.r_[lab,lab]; used=np.zeros(2*N,bool); used[F2]=True; k=np.cumsum(used)-1; V2=V2[used]; lab2=lab2[used]; F2=k[F2]
    m=Mesh('Cardigan',V2,F2,mat='cardigan'); n=corner_normals(m).mean(1); g=grad(lambda P: card_sdf(P,False),m.V[m.F].mean(1))
    if (n*g).sum(1).mean()<0: m.flip()
    # inner layer near the openings + rim
    vn=vertex_normals(m); front=m.V[lab2==2]; tr=cKDTree(front); d,_=tr.query(m.V); sl=is_sleeve(m.V-vertex_normals(m)*1.0); s_=arm_param(np.c_[np.abs(m.V[:,0]),m.V[:,1:]])[0]; near=~sl|(d<56)|(s_<.40); th=(2.2+2.4*smooth(5,24,d)*smooth(329,346,m.V[:,2]))[:,None]; fi=near[m.F].all(1); Fi=m.F[fi]; iv=np.unique(Fi); mpi=-np.ones(len(m.V),int); mpi[iv]=np.arange(len(iv))+len(m.V); Vin=m.V[iv]-vn[iv]*th[iv]; Fin=mpi[Fi][:,::-1]
    rim=[]
    for L in boundary_loops(m.F):
        for i in range(len(L)):
            a,b=L[i],L[(i+1)%len(L)]
            if lab2[a]==2 and lab2[b]==2 and mpi[a]>=0 and mpi[b]>=0: rim.append([b,a,mpi[a],mpi[b]])
    no=len(m.F); V3=np.vstack([m.V,Vin]); F3=np.vstack([m.F,Fin,np.array(rim)]); r=Mesh('Cardigan',V3,F3,mat='cardigan'); r.tag.update(nouter=no,ninner=len(Fin),inner_of=iv,nv=len(m.V)); r.smooth_angle=180; r.tag['lab']=np.r_[lab2,np.zeros(len(Vin),int)]; r.UV=card_uv(r); r.size=None; return r
def card_uv(m):
    """torso = cylinder islands, sleeves = tubes along the arm; UV stored in T units with an island id"""
    C=m.V[m.F].mean(1); P=m.V[m.F]; U=np.zeros((len(m.F),4,2)); isl=np.zeros(len(m.F),int)
    sd=np.where(C[:,0]>=0,1,-1); inner=np.zeros(len(m.F),bool); inner[m.tag['nouter']:]=True
    Q=m.V*[1,1,1]; th=np.arctan2(P[...,0],-(P[...,1]-4.0)); cth=np.arctan2(C[:,0],-(C[:,1]-4.0))[:,None]; th=cth+np.angle(np.exp(1j*(th-cth))); Rr=58.; U[...,0]=th*Rr; U[...,1]=P[...,2]+ np.hypot(P[...,0],0)*0
    # shoulders are nearly horizontal: stretch v by radial distance there
    rad=np.hypot(P[...,0],P[...,1]-4); U[...,1]=P[...,2]+smooth(470,500,P[...,2])*(-(rad-30))*.55
    arm=is_sleeve(C); arm[inner]=is_sleeve(C[inner]+(m.V[m.F[inner]].mean(1)-C[inner])); A=P[arm]; k=arm.sum(); X=A.reshape(-1,3)*[1,1,1]; sgn=np.repeat(sd[arm],4); X=np.c_[X[:,0]*sgn,X[:,1:]]; ss,qq,dd,rr,L=arm_param(X); an=arm_angle(X,qq,dd); XC=C[arm]*[1,1,1]; XC=np.c_[XC[:,0]*sd[arm],XC[:,1:]]; s2,q2,d2,r2,_=arm_param(XC); ac=arm_angle(XC,q2,d2); 
    off=np.radians(-160); f=lambda a: np.mod(a-off,2*np.pi); acf=f(ac)[:,None]; af=acf+np.angle(np.exp(1j*(an.reshape(-1,4)-ac[:,None]))); U[arm]=np.stack([af*21.0,ss.reshape(-1,4)*L],-1); isl[arm]=np.where(sd[arm]>0,1,2); isl[inner]+=3; m.tag['isl']=isl; return U
def bands():
    out=[]
    # ribbed hem band, open at the front
    n=66; zz=[330.0,327.4,325.2,322,317,312.4,310.4]; ofs=[-3.4,-1.6,-0.2,.5,.3,0,-.5]
    def section(z,o):
        w,ff,fb=[float(g(327.0)) for g in _ct]; w=w-1.0+o; ff=ff-1.0+o; fb=fb+1.0-o; x0=float(gap(z)); cf=4.; p=2.35
        fr=cf+(ff-cf)*(1-(x0/w)**p)**(1/p); a0=np.arctan2(fr-cf,x0); a=np.linspace(a0,a0-(2*a0+np.pi),2*n+1) if False else np.linspace(a0,-np.pi-a0,2*n+1); ca,sa=np.cos(a),np.sin(a); dep=np.where(sa>=0,ff-cf,cf-fb); r=((np.abs(ca)/w)**p+(np.abs(sa)/dep)**p)**(-1/p); return np.stack([r*ca,cf+r*sa,np.full(len(a),z)],1)
    O=np.array([resample(section(z,o),n) for z,o in zip(zz,ofs)]); I=np.array([resample(section(z,o-2.4),n) for z,o in zip(zz[::-1],ofs[::-1])]); ring=np.concatenate([O,I]); m=grid(ring.transpose(1,0,2),closed_u=True,cap0=ring[:,0].mean(0),cap1=ring[:,-1].mean(0)); fix_orient(m); m.name='Cardigan_Hem'; m.mat='rib'; m.smooth_angle=55; m.size=(40,330); out.append(m)
    # cuffs
    f=norm(np.array([0,1.,0])-FD*FD[1]); o=np.cross(FD,f); k=36; a=np.arange(k)/k*2*np.pi; prof=[(-3.0,11.0),(-1.2,12.6),(.6,13.3),(4,13.5),(10,13.0),(15.6,12.4),(17.0,11.9),(16.8,10.4),(12,10.2),(2,10.2)]
    G=np.array([C0+FD*s+(np.cos(a)[:,None]*f+np.sin(a)[:,None]*o)*r for s,r in prof]); m=grid(G,closed_u=True); c=C0+FD*8; n_=corner_normals(m).mean(1); cc=m.V[m.F].mean(1); q=(cc-C0)-((cc-C0)@FD)[:,None]*FD; kk=np.linalg.norm(q,axis=1)>11.8
    if (n_[kk]*q[kk]).sum(1).mean()<0: m.flip()
    m.name='Cardigan_Cuff_L'; m.mat='rib'; m.smooth_angle=60; m.size=(82,36); out+=[m,m.mirrored('Cardigan_Cuff_R')]; return out
def front_point(z,dist,off=0.,side=1):
    """point on the cardigan front, 'dist' in from the opening edge"""
    z=np.atleast_1d(np.asarray(z,float)); x=gap(z)+dist; P=np.stack([x,np.full_like(x,48.),z],1)
    for _ in range(25): g=card_sdf(P); P[:,1]-=np.clip(g,-4,4)*.8
    n=norm(grad(card_sdf,P)); P=P+n*off; P[:,0]*=side; n[:,0]*=side; return P,n
def buttons():
    out=[]
    for i,z in enumerate((463.,435.,406.,372.)):
        P,n=front_point(z,6.0,0.2); c,n=P[0],n[0]; e1=norm(np.cross([0,0,1.],n)); e2=np.cross(n,e1); k=20; a=np.arange(k)/k*2*np.pi; prof=[(3.1,-.4),(3.2,.6),(2.95,1.15),(2.4,1.2),(2.0,.85),(.9,.8)]; G=np.array([c+(np.cos(a)[:,None]*e1+np.sin(a)[:,None]*e2)*r+n*h for r,h in prof]); m=grid(G,closed_u=True,cap1=c+n*.78); fix_orient(m)
        q=corner_normals(m)[m.F[:,3]<0].mean(1).mean(0)
        if q@n<0: m.flip()
        out.append(m)
    b=join(out,'Cardigan_Buttons'); b.mat='button'; b.outline=.7; b.smooth_angle=60; b.size=(20,8); return [b]
def build(): return dress()+[cardigan()]+bands()+buttons()
if __name__=='__main__':
    ms=build(); pickle.dump(ms,open(OUT+'/outfit.pkl','wb')); print('outfit tris',sum(m.ntri() for m in ms))
