from core import *
import pickle, face2d as fd, facemesh as fm
from head import HEAD0, HS
def _strip(loopA,loopB,closed=True):
    """quads between two index loops of equal length"""
    n=len(loopA); r=range(n if closed else n-1)
    return np.array([[loopA[i],loopA[(i+1)%n],loopB[(i+1)%n],loopB[i]] for i in r])
# ------------------------------------------------------------------ eyeball: white, iris and highlight are concentric spheres, so turning the eye bone slides them under the lids
EYE_R=26.0
def _fit_eye():
    from scipy.optimize import least_squares
    E=fd.EYE_HOLE; g=np.linspace(0,1,7)[1:]; c=E.mean(0); P=np.vstack([c+(E-c)*k for k in g]); f=fm.front_f(P[:,0],P[:,1],0.0)
    def sph(p,Q): return p[1]+np.sqrt(np.maximum(EYE_R**2-(Q[:,0]-p[0])**2-(Q[:,1]-p[2])**2,1.0))
    r=least_squares(lambda p:sph(p,P)-(f-1.2),[12.,20.,0.]); p=r.x; p[1]-=max(0,(sph(p,P)-(f-1.0)).max())      # never closer than 1.0 to the lids
    return p,(f-sph(p,P))
EYE_C,_gap=_fit_eye()
def eye_f(x,z,off=0.0):
    """front surface of the eyeball (character's left side, x>0), off = distance above it"""
    x=np.asarray(x,float); z=np.asarray(z,float); R=EYE_R+off; return EYE_C[1]+np.sqrt(np.maximum(R*R-(x-EYE_C[0])**2-(z-EYE_C[2])**2,1.0))
def eye_plane(x,z,depth=0): return eye_f(x,z,0.0)
def head_points_uv(th,t):
    import head
    return head.head_points(np.asarray(th),np.array([t]))[0]
def build_face():
    q,eye,chain,bot,bth=pickle.load(open(OUT+'/qhalf.pkl','rb'))
    V=q.V; F=q.F; n=len(V)
    # --- eye socket wall (one row, tucked behind the lids)
    E=V[eye]; c=np.array([19.9,0,0.]); d=E-c; d[:,1]=0; inner=E+d*0.045
    zt=smooth(-6,8,E[:,2]); inner[:,1]=eye_plane(inner[:,0],inner[:,2],lerp(1.1,2.3,zt))-0.25
    V=np.vstack([V,inner]); Li=list(range(n,n+len(eye))); wall=_strip(eye,Li)[:, ::-1]
    F=np.vstack([F,wall]); part=np.r_[np.zeros(len(q.F),int),np.ones(len(wall),int)]
    # --- neck and upper chest: rings continuing from the throat border
    tt=np.r_[np.linspace(fm.TCUT,HS.t[18],15)[1:],np.linspace(HS.t[18],HS.T,8)[1:]]; prev=list(bot); ref=q.F[[k for k in range(len(q.F)) if bot[3] in q.F[k] and bot[4] in q.F[k]][0]].tolist()
    a,b=ref.index(bot[3]),ref.index(bot[4]); fwd=(b-a)%4==1
    for tv in tt:
        P=head_points_uv(bth,tv); P[[0,-1],0]=0; k0=len(V); V=np.vstack([V,P]); cur=list(range(k0,k0+len(P)))
        s_=np.array([[prev[i],cur[i],cur[i+1],prev[i+1]][::-1] if not fwd else [prev[i+1],prev[i],cur[i],cur[i+1]] for i in range(len(prev)-1)]); F=np.vstack([F,s_]); part=np.r_[part,np.full(len(s_),2)]; prev=cur
    # mirror & weld on x=0
    m=np.abs(V[:,0])<1e-6; mp=np.arange(len(V))+len(V); mp[m]=np.where(m)[0]
    V2=np.vstack([V,V*[-1,1,1]]); F2=np.vstack([F,mp[F][:,::-1]]); part=np.r_[part,part]
    used=np.zeros(len(V2),bool); used[F2]=True; k=np.cumsum(used)-1; V2=V2[used]; F2=k[F2]
    face=Mesh('Body_Head',V2,F2,mat='skin'); 
    # orientation check with the vertex furthest forward
    cn=corner_normals(face); i=np.argmax(face.V[face.F].mean(1)[:,1]); 
    if cn[i].mean(0)[1]<0: face.flip()
    face.tag['part']=part
    return face
def surf_strip(top,low,rows,off_fn,name,mat):
    """band between two (x,z) curves laid on the face, off_fn(s,r)->offset from the skin"""
    n=len(top); r=np.linspace(0,1,rows); P=np.zeros((rows,n,2)); 
    for j,a in enumerate(r): P[j]=top*(1-a)+low*a
    s=np.linspace(0,1,n); O=off_fn(np.broadcast_to(s,(rows,n)),np.broadcast_to(r[:,None],(rows,n)))
    return P,O
def solid_band(top,low,rows,off_fn,back,name,mat):
    P,O=surf_strip(top,low,rows,off_fn,name,mat); A=fm.front_point(P[...,0],P[...,1],0.0*O) if False else None
    base=fm.front_f(P[...,0],P[...,1]); X=np.stack([P[...,0],base+O,P[...,1]],-1)
    B=np.stack([P[...,0],base-back,P[...,1]],-1)
    ring=np.concatenate([X,B[::-1]],0); m=grid(ring.transpose(1,0,2),closed_u=True,cap0=ring[:,0].mean(0),cap1=ring[:,-1].mean(0)); fix_orient(m); m.name=name; m.mat=mat; return m
def spike(root,tip,w,off0,off1,name,bend=0.0,n=6,k=6):
    """little tapered lash flick, (x,z) root/tip"""
    root=np.asarray(root,float);tip=np.asarray(tip,float); t=np.linspace(0,1,n)[:,None]; d=tip-root; pn=np.array([-d[1],d[0]]); C=root+d*t+pn*bend*np.sin(np.pi*t)*0.5
    f=fm.front_f(C[:,0],C[:,1])+lerp(off0,off1,t[:,0]); P=np.stack([C[:,0],f,C[:,1]],1); r=w*(1-t[:,0]**1.4)+0.03
    m=tube(P,r,k,up=(0,1,0),flat=0.7); fix_orient(m); m.name=name; return m
# ------------------------------------------------------------------ lash strip: a wide band along the upper lid carrying painted, soft-edged lashes
LV=np.array([-1.6,-.6,.3,1.1,1.9,2.8,3.9,5.2,6.4]); LN=46
def lid_frame(curve,n=LN,end=None,ext=(1.2,0.7)):
    """points and outward normals along a lid curve (inner -> outer), extended a little past both corners. end = angle of the last normal in degrees"""
    C=resample(np.asarray(curve,float),200); t0=norm(C[0]-C[6]); t1=norm(C[-1]-C[-7]); C=np.vstack([C[0]+t0*ext[0],C,C[-1]+t1*ext[1]]); C=resample(C,n); T=np.gradient(C,axis=0); a=np.unwrap(np.arctan2(T[:,1],T[:,0]))
    for _ in range(3): a[1:-1]=.25*a[:-2]+.5*a[1:-1]+.25*a[2:]
    a=a+np.pi/2
    if end is not None: u=np.linspace(0,1,n); e=np.radians(end); a=lerp(a,e,smooth(.74,1.0,u))
    return C,np.stack([np.cos(a),np.sin(a)],1)
def lash_xz(curve,end=None,kappa=1.0,thick=1.0,n=LN,neg=1.0):
    C,N=lid_frame(curve,n,end); v=np.where(LV<0,LV*neg,np.where(LV<2.4,LV*thick,2.4*thick+(LV-2.4)*kappa)); u=np.linspace(0,1,n); k=lerp(1.0,1.0,u); return C[None]+N[None]*(v[:,None,None]*k[None,:,None])
def lay(P,off,c=None): return np.stack([P[...,0],fm.front_f(P[...,0],P[...,1],c)+off,P[...,1]],-1)
def strip_mesh(P,off,name,mat):
    X=lay(P,off); r,n=P.shape[:2]; uv=np.stack(np.meshgrid(np.linspace(0,1,n),np.linspace(0,1,r)),-1); m=grid(X,uv=uv); 
    if corner_normals(m)[...,1].mean()<0: m.flip()
    m.name=name; m.mat=mat; m.tag['grid']=(r,n); return m
FOLD=np.array([(11.1,9.1),(13.2,10.35),(16.2,11.5),(19.8,12.15),(23.6,12.0),(27.2,11.2)])
MARK=np.array([(17.7,-8.42),(18.9,-8.62),(20.2,-8.70),(21.5,-8.62),(22.6,-8.42)])
def band_xz(curve,w,n,rows=3):
    C=catmull(np.asarray(curve,float),n); T=norm(np.gradient(C,axis=0)); N=np.stack([-T[:,1],T[:,0]],1); return C[None]+N[None]*(np.linspace(-w,w,rows)[:,None,None])
def eye_parts():
    out=[]
    # white
    E=fd.EYE_HOLE; c=np.array([20.3,-0.3]); nr,na=7,44; ol=resample(np.vstack([E,E[:1]]),na+1)[:-1]
    rr=np.linspace(0,1.16,nr)[1:]; P=np.array([c+(ol-c)*r for r in rr]); X=np.stack([P[...,0],eye_f(P[...,0],P[...,1]),P[...,1]],-1)
    uv=np.stack([(P[...,0]-4)/34,(P[...,1]+15)/30],-1); uv=np.concatenate([uv,uv[:,:1]],1)
    m=grid(X,closed_u=True,uv=uv,cap0=np.array([c[0],eye_f(*c),c[1]])); t=m.F[:,3]<0; m.UV[t,2]=[(c[0]-4)/34,(c[1]+15)/30]
    if corner_normals(m)[...,1].mean()<0: m.flip()
    m.name='Eye_White_L'; m.mat='eyewhite'; out.append(m)
    # iris and highlight ride on slightly larger spheres
    def disc(ctr,R,rad,na,off,name,mat):
        a=np.arange(na)/na*2*np.pi; rad=np.asarray(rad,float); P=np.stack([ctr[0]+np.outer(rad,np.cos(a))*R[0],ctr[1]+np.outer(rad,np.sin(a))*R[1]],-1); X=np.stack([P[...,0],eye_f(P[...,0],P[...,1],off),P[...,1]],-1)
        uv=np.stack([.5+.5*np.outer(rad,np.cos(a)),.5+.5*np.outer(rad,np.sin(a))],-1); uv=np.concatenate([uv,uv[:,:1]],1); m=grid(X,closed_u=True,uv=uv,cap0=np.array([ctr[0],eye_f(ctr[0],ctr[1],off),ctr[1]])); t=m.F[:,3]<0; m.UV[t,2]=[.5,.5]
        if corner_normals(m)[...,1].mean()<0: m.flip()
        m.name=name; m.mat=mat; return m
    out.append(disc(fd.IRIS_C,fd.IRIS_R,[.22,.44,.64,.82,.94,1.0],40,0.28,'Eye_Iris_L','iris'))
    out.append(disc(fd.IRIS_C+[.55,4.0],(.88,1.02),[.5,1.0],18,0.50,'Eye_Light_L','light'))
    up=fd.curve(fd.EYE_UP,90)[::-1]
    m=strip_mesh(lash_xz(up),0.34,'Eye_Lash_L','lash'); out.append(m)
    out.append(strip_mesh(band_xz(FOLD,.9,18),0.22,'Eye_Fold_L','lash')); out.append(strip_mesh(band_xz(MARK,.8,9),0.22,'Eye_LowerLash_L','lash'))
    b=catmull(fd.BROW,20); w=0.46*np.sin(np.pi*np.linspace(0.05,0.985,20))**0.6+0.05; nrm=norm(np.stack([-np.gradient(b[:,1]),np.gradient(b[:,0])],1))
    out.append(solid_band(b+nrm*w[:,None],b-nrm*w[:,None],3,lambda s,r:0.30+0.12*np.sin(np.pi*r),0.3,'Brow_L','brow'))
    return out
def curve_T(p,n,already=False):
    p=np.asarray(p,float); return catmull(p if already else fd.px(*p),n)
def mouth_part():
    """cavity behind the lips; colours come from a front-projected texture"""
    H=np.vstack([fd.MOUTH_HALF,(fd.MOUTH_HALF*[-1,1])[::-1][1:-1]]); H=resample(np.vstack([H,H[:1]]),49)[:-1]
    f=fm.front_f(H[:,0],H[:,1]); c=np.array([0,-28.5]); rings=[]
    for s,d in ((1.0,0.0),(1.02,0.9),(1.03,2.6),(0.97,4.4),(0.72,5.6),(0.36,6.1)):
        p=c+(H-c)*s; base=f if s>.9 else lerp(f.mean(),f,s); rings.append(np.stack([p[:,0],base-d,p[:,1]],1))
    X=np.array(rings); cen=np.array([0,f.mean()-6.2,-28.5]); 
    uvp=lambda P: np.stack([(P[...,0]+12)/24,(P[...,2]+38)/18],-1); uv=uvp(X); uv=np.concatenate([uv,uv[:,:1]],1)
    m=grid(X,closed_u=True,uv=uv,cap1=cen); t=m.F[:,3]<0; m.UV[t,2]=uvp(cen)
    # should face the viewer (towards +f on the back wall)
    n=corner_normals(m); 
    if n[t][...,1].mean()<0: m.flip()
    m.name='Mouth_Inner'; m.mat='mouth'; m.outline=0
    # tongue
    a=np.linspace(0,2*np.pi,20,endpoint=False); rr=np.array([0.25,.5,.72,.9,1.0]); 
    return [m]
def ear():
    """ear dish: helix rim, inner fold, bowl, lobe. local (u back, v up, w outward)"""
    nr,na=17,40; a=np.arange(na)/na*2*np.pi
    # outline (u forward+, v up) traced from side sheet, T units, centre of the ear = 0
    pts=np.array([(5.6,1.0),(6.0,5.5),(4.6,10.2),(0.5,13.4),(-4.6,12.4),(-8.2,8.0),(-9.0,2.0),(-7.4,-3.8),(-4.2,-8.6),(-0.6,-12.6),(2.8,-13.2),(4.6,-10.2),(5.0,-6.0),(5.2,-2.5)])
    ol=catmull(pts,na,True); ctr=np.array([-0.6,0.6]); rad=np.linspace(0,1,nr)[1:]
    U=np.zeros((nr-1,na,3))
    for j,r in enumerate(rad):
        p=ctr+(ol-ctr)*r; ang=np.arctan2(p[:,1]-ctr[1],p[:,0]-ctr[0]); back=smooth(-0.4,0.9,-np.cos(ang)+0.35*np.sin(ang)) # 1 along the free edge
        lobe=smooth(-7,-10,p[:,1]); 
        h=2.2+2.0*r**2                                             # dish opening outward
        h+=1.5*gauss(r-0.90,0.075)*np.maximum(back,.25)*(1-lobe)     # helix
        h-=1.1*gauss(r-0.74,0.07)*back*(1-lobe)                      # scapha groove
        h+=1.0*gauss(r-0.56,0.09)*back*(1-lobe)                      # antihelix
        h-=2.6*gauss(np.hypot((p[:,0]-0.6)/3.4,(p[:,1]+1.4)/4.6),0.62)   # bowl
        h+=1.0*gauss(np.hypot((p[:,0]-4.6)/1.6,(p[:,1]+0.6)/2.4),0.6)    # tragus
        h+=0.7*lobe*(1-r)
        h-=3.4*smooth(.58,1.0,r)*smooth(.10,.80,np.cos(ang))          # the front edge sinks into the cheek instead of lying on it
        U[j]=np.stack([p[:,0],p[:,1],h],1)
    front=U; edge=U[-1].copy(); 
    rows=[*front]; e1=edge.copy(); e1[:,:2]=ctr+(ol-ctr)*1.015; e1[:,2]-=0.55; e2=edge.copy(); e2[:,:2]=ctr+(ol-ctr)*0.96; e2[:,2]-=1.5; e3=edge.copy(); e3[:,:2]=ctr+(ol-ctr)*0.7; e3[:,2]=0.6; e4=edge.copy(); e4[:,:2]=ctr+(ol-ctr)*0.45; e4[:,2]=-3.5
    X=np.array(rows+[e1,e2,e3,e4]); cen=np.array([ctr[0],ctr[1],1.0]); d=np.hypot((ctr[0]-.6)/3.4,(ctr[1]+1.4)/4.6); cen[2]=2.2-2.6*gauss(d,.62)
    m=grid(X,closed_u=True,cap0=cen); t_=m.F[:,3]<0; m.UV[t_,:3,1]=.012        # keep the pole inside its own island
    # place: local u -> forward, v -> up, w -> outward (+x); swing the back edge away from the skull, small tilt
    L=m.V.copy(); R=rot((0,0,1),30)@rot((0,1,0),-6)@rot((1,0,0),-8)
    W=np.stack([L[:,2],L[:,0],L[:,1]],1); W[:,1]-=5.0; W=W@R.T; W[:,1]+=5.0
    m.V=W*[1,1,1.0]+np.array([36.6,3.0,-4.6]); m.V[:,0]-=.35+1.15*smooth(4,-13,m.V[:,2]); fix_orient(m)      # the lobe follows the slimmer jaw, so its front edge stays inside the cheek
    m.name='Body_Ear_L'; m.mat='skin'; m.tag['earlocal']=L; return m
def build():
    out=[build_face()]; L=eye_parts(); out+=L+[p.mirrored(p.name[:-1]+'R') for p in L]
    e=ear(); out+=[e,e.mirrored('Body_Ear_R')]; out+=mouth_part()
    for p in out:
        if p.name.startswith(('Eye','Mouth','Brow')): p.outline=0
    for p in out: p.V=p.V+HEAD0
    return out
