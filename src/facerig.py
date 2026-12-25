"""Face object: reference mesh (features traced from the concept), neutral base with closed mouth, and all expression shapes.
Every shape is a smooth 2D warp in the front view, lifted back on to the analytic face surface."""
from core import *
import pickle, face2d as fd, facemesh as fm, face_parts as fp
from head import HEAD0, HS
C=lambda pts,n=90: catmull(np.asarray(pts,float),n)
# ------------------------------------------------------------------ target curves (character's left side, x>0)
UP_R=resample(fd.EYE_HOLE[59:][::-1] if False else np.vstack([curve_ for curve_ in [fd.curve(fd.EYE_UP,90)[::-1]]]),90)   # inner -> outer
LOW_R=fd.curve(fd.EYE_LOW,90)                                                                                       # inner -> outer
BLINK=C([(10.9,-3.0),(14.4,-5.0),(19.4,-6.2),(24.8,-5.8),(29.0,-4.4),(31.9,-2.9)])
ESMILE=C([(10.8,-4.9),(13.5,-2.1),(17.3,-.1),(21.4,.5),(25.6,-.45),(29.1,-2.7),(31.7,-5.1)])
def _shift(curve,f): u=np.linspace(0,1,len(curve))[:,None]; return curve+np.c_[0*u,f(u)]
_b=lambda u: np.sin(np.pi*u)**0.8
#            upper lid, lower lid, closed, lash: (end angle, flick scale, thickness), fold: (dz inner, dz outer, tucked)
EYES={
 'Blink':(BLINK,BLINK,True,(-14,.14,.70),(-4.6,-5.0,True)),
 'Eye_Smile':(ESMILE,ESMILE,True,(-34,.24,.76),(-3.2,-3.6,True)),
 # partly open eyes: the drawn lash line keeps its shape and only slides up or down ('move', dz)
 'Eye_Half':(UP_R+[0,-4.0],_shift(LOW_R,lambda u:.5*_b(u)),False,('move',-4.0,1.0),(-3.2,-3.2,False)),
 'Eye_Wide':(UP_R+[0,1.1],_shift(LOW_R,lambda u:-.45*_b(u)),False,('move',1.1,1.0),(1.0,1.0,False)),
 'Eye_Gentle':(UP_R+[0,-.8],_shift(LOW_R,lambda u:2.3*_b(u)),False,('move',-.8,1.0),(-.6,-.6,False)),
}
# mouth: (lower lip centre->corner, upper lip corner->centre, chin (dx,dz), forward push)
def closed(cz,corner,mid=None,gap=0.17,pw=3):
    w,wz=corner; mid=mid or [(w*0.35,lerp(cz,wz,0.10)),(w*0.72,lerp(cz,wz,0.48))]
    L=C([(0,cz),*mid,(w,wz)]); s=np.linspace(0,1,90); g=gap*(1-s**pw)
    return L-np.c_[0*g,g],(L+np.c_[0*g,g])[::-1]
DR=fm.head.DROP
MOUTHS={
 'Neutral':(*closed(-26.35,(6.7,-25.45),[(2.4,-26.3),(4.8,-25.98)],0.27),DR,0.0),
 'Mouth_SmileOpen':(fd.curve(fd.MOUTH_LOW,90),fd.curve(fd.MOUTH_TOP,90),0.0,0.0),
 'Mouth_Smile':(*closed(-27.2,(8.9,-24.0),[(3.0,-26.95),(6.4,-25.85)],0.32),DR+.1,0.0),
 'Mouth_Sad':(*closed(-25.35,(5.7,-27.55),[(1.5,-25.49),(3.0,-25.91),(4.5,-26.68)],0.31,9),DR+.1,0.0),
 'Mouth_Pout':(*closed(-25.5,(3.5,-26.6),[(1.3,-25.65),(2.5,-26.05)],0.30),DR+.2,0.9),
 'Mouth_Cat':(*closed(-25.7,(7.3,-24.8),[(1.1,-26.25),(2.7,-27.2),(4.4,-27.1),(6.0,-26.1)],0.30),DR,0.0),
 'Mouth_A':(C([(0,-34.0),(2.6,-33.8),(4.9,-32.4),(6.2,-29.6),(6.5,-26.8),(6.1,-24.7)]),C([(6.1,-24.7),(4.6,-23.6),(2.3,-23.1),(0,-23.0)]),1.0,0.0),
 'Mouth_I':(C([(0,-28.5),(3.0,-28.4),(6.0,-27.6),(8.0,-26.1),(8.7,-24.6)]),C([(8.7,-24.6),(6.8,-24.4),(3.5,-24.35),(0,-24.35)]),2.6,0.0),
 'Mouth_U':(C([(0,-28.0),(1.2,-27.8),(2.2,-27.0),(2.6,-25.9)]),C([(2.6,-25.9),(2.2,-24.8),(1.2,-24.1),(0,-23.95)]),2.7,1.3),
 'Mouth_E':(C([(0,-30.4),(2.8,-30.2),(5.3,-29.0),(7.0,-26.9),(7.4,-24.9)]),C([(7.4,-24.9),(5.9,-24.0),(3.0,-23.6),(0,-23.55)]),1.9,0.0),
 'Mouth_O':(C([(0,-31.4),(2.0,-31.0),(3.55,-29.4),(4.2,-27.4),(4.0,-25.7)]),C([(4.0,-25.7),(3.2,-24.1),(1.75,-23.3),(0,-23.1)]),1.6,0.8),
}
#            tongue centre z, rx, rz, depth | teeth lower edge z, height, half width
_hid=(-27.6,3.0,.6,6.2,-19.2,2.6,5.2)
INNER={
 'Neutral':_hid,'Mouth_SmileOpen':(-30.6,8.35,8.7,1.5,-19.2,2.6,5.2),'Mouth_Smile':_hid,'Mouth_Sad':_hid,'Mouth_Pout':_hid,'Mouth_Cat':_hid,
 'Mouth_A':(-33.4,5.7,4.4,2.2,-24.7,3.0,6.8),'Mouth_I':(-29.6,5.4,1.6,3.4,-28.0,4.4,9.0),'Mouth_U':(-29.2,2.6,1.6,3.6,-19.2,2.6,3.0),'Mouth_E':(-30.4,6.2,2.7,2.4,-25.7,3.0,7.6),'Mouth_O':(-31.5,3.6,2.6,2.6,-19.2,2.6,4.0)}
BROWS={ # inner -> outer control points
 'Brow_Up':[(11.1,30.4),(15,31.2),(18.8,30.7),(22.2,29.4),(24.8,27.6)],
 'Brow_Down':[(11.0,21.6),(15,21.9),(18.8,21.5),(22.4,20.4),(25.2,18.8)],
 'Brow_Angry':[(9.8,15.0),(13.9,17.5),(18.3,20.2),(22.6,22.3),(26.1,22.9)],
 'Brow_Sad':[(11.0,25.6),(14.8,25.2),(18.8,23.0),(22.6,20.0),(25.6,17.0)],
}
# ------------------------------------------------------------------ helpers
def wend(r,R):
    q=np.clip(r/R,0,1); return (1-q)**4*(4*q+1)
class RBF:
    def __init__(s,X,D,R):
        s.X=np.asarray(X,float); s.R=R; d=np.linalg.norm(s.X[:,None]-s.X[None],axis=2); A=wend(d,R)+np.eye(len(s.X))*2e-4; s.W=np.linalg.solve(A,np.asarray(D,float))
    def __call__(s,P):
        P=np.asarray(P,float); return wend(np.linalg.norm(P[:,None]-s.X[None],axis=2),s.R)@s.W
def frac(curve): 
    l=np.r_[0,np.cumsum(np.linalg.norm(np.diff(curve,axis=0),axis=1))]; return l/l[-1]
def at(curve,u): 
    f=frac(curve); return np.stack([np.interp(u,f,curve[:,k]) for k in (0,1)],-1)
def project(curve,P):
    """(fraction, distance) of the nearest curve point"""
    a=curve[:-1];b=curve[1:];d=b-a; f=frac(curve); U=[];D=[]
    for p in P:
        t=np.clip(((p-a)*d).sum(1)/np.maximum((d*d).sum(1),1e-12),0,1); c=a+t[:,None]*d; r=((c-p)**2).sum(1); k=np.argmin(r); U.append(f[k]+t[k]*(f[k+1]-f[k])); D.append(np.sqrt(r[k]))
    return np.array(U),np.array(D)
F=lambda x,z: fm.front_f(x,z)      # follows fm.CUR, the current jaw position
class FaceRig:
    def __init__(s):
        s.build_skin(); s.build_eyes(); s.build_mouth(); s.build_ears(); s.make_shapes()
    # ---- skin
    def build_skin(s):
        q,eye,chain,bot,bth=pickle.load(open(OUT+'/qhalf.pkl','rb'))
        V=q.V.copy(); Fq=q.F.copy(); n=len(V)
        # socket wall
        E=V[eye]; c=np.array([19.9,0,0.]); d=E-c; d[:,1]=0; inner=E+d*0.045; zt=smooth(-6,8,E[:,2]); inner[:,1]=fp.eye_f(inner[:,0],inner[:,2])-0.15
        V=np.vstack([V,inner]); Li=list(range(n,n+len(eye))); wall=fp._strip(eye,Li)[:, ::-1]; Fq=np.vstack([Fq,wall]); part=np.r_[np.zeros(len(q.F),int),np.ones(len(wall),int)]
        # neck rings
        tt=np.r_[np.linspace(fm.TCUT,HS.t[18],15)[1:],np.linspace(HS.t[18],HS.T,8)[1:]]; prev=list(bot)
        D={}; 
        for f in q.F:
            for i in range(4): D[(int(f[i]),int(f[(i+1)%4]))]=1
        fwd=(bot[3],bot[4]) in D
        for tv in tt:
            P=fp.head_points_uv(bth,tv); P[[0,-1],0]=0; k0=len(V); V=np.vstack([V,P]); cur=list(range(k0,k0+len(P)))
            s_=np.array([[prev[i+1],prev[i],cur[i],cur[i+1]] if fwd else [prev[i],prev[i+1],cur[i+1],cur[i]] for i in range(len(prev)-1)]); Fq=np.vstack([Fq,s_]); part=np.r_[part,np.full(len(s_),2)]; prev=cur
        # mirror + weld
        m=np.abs(V[:,0])<1e-6; N=len(V); mp=np.arange(N)+N; mp[m]=np.where(m)[0]
        V2=np.vstack([V,V*[-1,1,1]]); F2=np.vstack([Fq,mp[Fq][:,::-1]]); part=np.r_[part,part]
        used=np.zeros(len(V2),bool); used[F2]=True; k=np.cumsum(used)-1; V2=V2[used]; F2=k[F2]
        m0=Mesh('Face_Skin',V2,F2,mat='skin')
        cn=corner_normals(m0); i=np.argmax(m0.V[m0.F].mean(1)[:,1]); 
        if cn[i].mean(0)[1]<0: m0.flip()
        m0.tag['part']=part; s.skin=m0
        s.eyeL=k[np.array(eye)]; s.eyeR=k[mp[np.array(eye)]]; s.wallL=k[np.array(Li)]; s.wallR=k[mp[np.array(Li)]]
        ch=np.array(chain); loop=np.r_[ch,mp[ch[::-1][1:-1]]]; s.mouth=k[loop]; s.nch=len(chain)      # bottom centre -> left corner -> top centre -> right corner
        s.VC=fm.head.closed_of(m0.V); s.X0=m0.V[:,[0,2]]; s.front=(m0.V[:,1]>14)&(m0.V[:,2]>-60)&(m0.V[:,2]<46)&(part_vertex(m0,part)!=2)
        s.base_f=np.zeros(len(m0.V)); s.base_f[s.front]=F(m0.V[s.front,0],m0.V[s.front,2]); s.res=np.where(s.front,m0.V[:,1]-s.base_f,0)
        s.res[np.abs(s.res)<0.02]=0
        nn=vertex_normals(m0); nn=nn*np.sign(nn[np.argmax(m0.V[:,1]),1]); s.fw=smooth(0.25,0.5,nn[:,1])
        ow=np.ones(len(m0.V)); 
        for idx in (s.eyeL,s.eyeR,s.wallL,s.wallR,s.mouth): ow[idx]=0
        
        eye_=np.r_[s.eyeL,s.eyeR,s.wallL,s.wallR]
        def rings(seed,lv):
            on=np.zeros(len(m0.V),bool); on[seed]=True; r=np.ones(len(m0.V)); r[on]=0
            for v in lv: nw=np.zeros(len(m0.V),bool); nw[m0.F[on[m0.F].any(1)].ravel()]=True; nw&=~on; r[nw]=v; on|=nw
            return r
        ow=np.minimum(rings(eye_,(0.0,0.0,0.45)),rings(s.mouth,(0.45,0.85)))
        m0.ow=ow
        # neighbour matrix for smoothing displacement fields
        import scipy.sparse as sp
        f=m0.F; e=np.concatenate([f[:,[0,1]],f[:,[1,2]],f[:,[2,3]],f[:,[3,0]]]); e=np.vstack([e,e[:,::-1]]); A=sp.csr_matrix((np.ones(len(e)),(e[:,0],e[:,1])),shape=(len(m0.V),)*2); A.data[:]=1
        # do not let the hidden socket wall pull on the lids
        s.A=A; s.deg=np.asarray(A.sum(1)).ravel(); s.fixed=np.zeros(len(m0.V),bool); s.fixed[np.r_[s.eyeL,s.eyeR,s.wallL,s.wallR,s.mouth]]=True
    def relax(s,V,it=24,base=None):
        """harmonic-ish clean up of a warped skin so quads never fold over"""
        B=s.skin.V if base is None else base; D=V-B; act=(np.abs(D).max(1)>1e-5)
        for _ in range(3): act=act|(s.A@act.astype(float)>0)
        act&=~s.fixed; X=B[:,[0,2]]; bf=np.zeros(len(B)); bf[s.front]=F(X[s.front,0],X[s.front,1]); res=np.where(s.front,B[:,1]-bf,0)
        for _ in range(it): D[act]=0.5*D[act]+0.5*((s.A@D)/s.deg[:,None])[act]
        D[np.abs(s.X0[:,0])<1e-6,0]=0; Q=B+D; I=np.where(s.front&act)[0]
        Q[I,1]=lerp(Q[I,1],F(Q[I,0],Q[I,2])+res[I]*(1-smooth(.5,3.5,np.linalg.norm(D[I][:,[0,2]],axis=1))),s.fw[I]); return Q
    # ---- eyes
    def build_eyes(s):
        L=fp.eye_parts(); s.eye_parts=L
        s.lash_param={}
        ext0=UP_R[0]-(UP_R[4]-UP_R[0])/np.linalg.norm(UP_R[4]-UP_R[0])*3; # inner extension
        s.UPX=np.vstack([ext0,UP_R])
    # ---- mouth interior
    def build_mouth(s):
        b=s.skin.V[s.mouth]; n=len(b); s.nring=6; X=np.zeros((s.nring,n,3))
        uvw=np.zeros((s.nring,n+1,2)); uvw[...,0]=np.linspace(0,1,n+1)[None]; uvw[...,1]=np.array([.05,.14,.22,.45,.58,.66])[:,None]      # stays clear of the island edge, so far-away views never pick up the teeth next to it
        m=grid(X,closed_u=True,uv=uvw,cap1=np.zeros(3)); t=m.F[:,3]<0; m.UV[t,0]=(m.UV[t,1]+m.UV[t,2])/2; m.name='Face_MouthInner'; m.mat='mouth'; s.minner=m
        # tongue: dome, 7 rings x 20
        nr,na=6,20; a=np.arange(na)/na*2*np.pi; r=np.linspace(0,1,nr)[1:]; s.tg=(r,a); uv=np.stack([.5+.5*np.outer(r,np.cos(a)),.5+.5*np.outer(r,np.sin(a))],-1); uv=np.concatenate([uv,uv[:,:1]],1)
        t=grid(np.zeros((nr-1,na,3)),closed_u=True,uv=uv,cap0=np.zeros(3)); f=t.F[:,3]<0; t.UV[f,2]=[.5,.5]; t.name='Face_Tongue'; t.mat='tongue'; s.tongue=t
        nx,nz=15,3; s.tt=(np.linspace(-1,1,nx),np.linspace(0,1,nz)); th=grid(np.zeros((nz,nx,3))); th.name='Face_Teeth'; th.mat='teeth'; s.teeth=th
    def mouth_inner_pos(s,b,key):
        n=len(b); nc=s.nch; half=np.arange(n)
        # opposite point: mirror the loop upper<->lower at the same x
        up=np.r_[np.arange(nc)]; xz=b[:,[0,2]]
        ic=int(np.argmax(xz[:nc,0])); 
        low=[*range(ic,-1,-1)]; low=[*[(n-k)%n for k in range(ic,0,-1)],0,*range(1,ic+1)]        # right corner..centre..left corner along the lower lip
        top=[i for i in range(n) if i not in low[1:-1]]
        lx=xz[low]; tx=xz[top]; lo=np.argsort(lx[:,0]); to=np.argsort(tx[:,0])
        zl=np.interp(xz[:,0],lx[lo,0],lx[lo,1]); zt=np.interp(xz[:,0],tx[to,0],tx[to,1]); cl=INNER[key][4]>-22 and key not in('Mouth_SmileOpen','Mouth_O','Mouth_U'); mid=np.stack([xz[:,0]*(1.0 if cl else 0.985),(zl+zt)/2],1)
        v=mid-xz; L=np.linalg.norm(v,axis=1); cen=np.array([0,(zl.min()+zt.max())/2]); inw=norm(cen-xz)*(0.0 if cl else 0.35)+norm(v+1e-9)*0.65; inw=norm(inw)      # on a closed line the rim folds straight in; leaning towards the centre would cross the other lip
        lw=np.minimum(0.52,0.92*L); r1=xz+inw*lw[:,None]; f0=b[:,1]
        def P(q,dep): return np.stack([q[:,0],F(q[:,0],q[:,1])-dep,q[:,1]],1)
        rings=[b,P(r1,0.12),P(r1,1.0)]; w=np.array([1.10,1.12]); q=cen+(xz-cen)*w; q=np.where((L>0.6)[:,None],q,r1); rings.append(P(q,3.0)); q=cen+(xz-cen)*0.85; rings.append(P(q,5.6)); q=cen+(xz-cen)*0.4; rings.append(P(q,6.6))
        ce=np.array([[0,cen[1]]]); return np.vstack([np.concatenate(rings),P(ce,6.9)])
    def tongue_pos(s,key):
        cz,rx,rz,dep=INNER[key][:4]; r,a=s.tg; p=2.6; ca,sa=np.cos(a),np.sin(a); k=(np.abs(ca)**p+np.abs(sa)**p)**(-1/p)
        x=np.outer(r,ca*k)*rx; z=cz+np.outer(r,sa*k)*rz; d=dep+1.9*(r[:,None]**2.2)*np.ones_like(x); x=np.r_[x.ravel(),0]; z=np.r_[z.ravel(),cz]; d=np.r_[d.ravel(),dep]
        return np.stack([x,F(np.clip(x,-12,12),np.clip(z,-41,-18))-d,z],1)
    def teeth_pos(s,key):
        ze,h,w=INNER[key][4:]; u,v=s.tt; U,Vv=np.meshgrid(u,v); x=U*w; z=ze+h*(1-Vv)-0.25*np.abs(U)**3; hid=ze>-22; d=1.25+0.0*x+1.2*U**2+(1.2 if hid else 0); return np.stack([x,F(x,z)-d,z],-1).reshape(-1,3)
    def build_ears(s):
        e=fp.ear(); e.name='Face_Ear_L'; s.ears=[e,e.mirrored('Face_Ear_R')]
    # ---- shapes
    def warp(s,rbf,side=0,win=None,ref=None):
        """apply rbf(x,z)->(dx,dz,df) on the skin; returns full vertex array"""
        V=s.skin.V.copy(); I=np.where(s.front)[0]; P=s.X0[I]; Q=P.copy()
        D=np.zeros((len(I),3)); 
        for sd in ((1,-1) if side==0 else (side,)):
            Pm=P*[sd,1]; w=win(Pm); k=w>1e-4; d=np.zeros((len(I),3)); 
            if k.any(): d[k]=rbf(Pm[k])*w[k][:,None]
            d[:,0]*=sd; D+=d
        mv=np.abs(D).max(1)>1e-5; X=P+D[:,:2]; V[I[mv],0]=X[mv,0]; V[I[mv],2]=X[mv,1]; V[I[mv],1]=lerp(s.skin.V[I[mv],1],F(X[mv,0],X[mv,1])+s.res[I[mv]],s.fw[I[mv]])+D[mv,2]; return V
    def eye_shape(s,name,side=0):
        """returns dict part->positions"""
        up,low,closed_,(end,kap,th),(f0,f1,tuck)=EYES[name]
        E=s.skin.V[s.eyeL][:,[0,2]]; uu,du=project(UP_R,E); ul,dl=project(LOW_R,E); isup=du<dl
        T=np.where(isup[:,None],at(up,uu),at(low,ul)); move=kap if end=='move' else None
        if move is not None:      # the lid edge slides straight down; where it would pass the lower lid the eye is simply shut there
            q=E[isup]+[0,move]; q[:,1]=np.maximum(q[:,1],np.interp(q[:,0],low[:,0],low[:,1])+.04); T[isup]=q
        D=np.zeros((len(E),3)); D[:,:2]=T-E
        if closed_:
            t=norm(np.gradient(up,axis=0)); nn=np.stack([-t[:,1],t[:,0]],1); f=frac(up); N=np.stack([np.interp(np.where(isup,uu,ul),f,nn[:,k]) for k in (0,1)],1); taper=np.sin(np.pi*np.clip(np.where(isup,uu,ul),0.02,0.98))**0.4
            D[:,:2]+=N*(np.where(isup,-0.45,0.15)*taper)[:,None]; D[:,2]=np.where(isup,0.25,-0.05)*taper
        rb=RBF(E,D,21.0); win=lambda P: smooth(1.0,8.0,P[:,0])*smooth(-22,-14,P[:,1])*(1-smooth(20,30,P[:,1]))
        out={'Face_Skin':s.relax(s.warp(rb,side,win))}
        for sd,wl,el in ((1,s.wallL,s.eyeL),(-1,s.wallR,s.eyeR)):        # wall vertices follow their lid
            if side in (0,sd): out['Face_Skin'][wl]=s.skin.V[wl]+(out['Face_Skin'][el]-s.skin.V[el])
        for p in s.eye_parts:
            if p.name=='Eye_Lash_L' and move is not None: V=fp.lay(p.V[:,[0,2]]+[0,move],0.34+(.75*smooth(31.0,35.5,p.V[:,0]) if move<0 else 0))
            elif p.name=='Eye_Lash_L': V=fp.lay(fp.lash_xz(up,end,kap,th,neg=.30 if closed_ else 1.0),0.34+(0.25 if closed_ else 0)).reshape(-1,3)
            elif p.name=='Eye_Fold_L':
                P=p.V[:,[0,2]].copy(); u=smooth(9,28,P[:,0]); P[:,1]+=lerp(f0,f1,u); V=fp.lay(P,0.22-(1.6 if tuck else 0))
            elif p.name=='Eye_LowerLash_L':
                P=p.V[:,[0,2]]; Q=P+rb(P)[:,:2]; V=fp.lay(Q,0.22-(1.4 if closed_ else 0))
            elif p.name=='Eye_Light_L' and not closed_ and side==0:
                for nm,xo in (('Eye_Light_L',0.),('Eye_Light_R',-1.75)):
                    P=p.V[:,[0,2]]+[xo,0]; X_=np.linspace(P[:,0].min(),P[:,0].max(),9); top=np.interp(X_,up[:,0],up[:,1]).min()-1.25; dz=np.clip(top-P[:,1].max(),-2.7,0); Q=np.stack([P[:,0],fp.eye_f(P[:,0],P[:,1]+dz,.50),P[:,1]+dz],1); out[nm]=Q*([1,1,1] if xo==0 else [-1,1,1])
                continue
            else: continue
            if side in (0,1): out[p.name]=V
            if side in (0,-1): out[p.name[:-1]+'R']=V*[-1,1,1]
        return out
    def mouth_targets(s,key):
        low,top,chin,push=MOUTHS[key]; b=s.skin.V[s.mouth][:,[0,2]]; lr=fd.curve(fd.MOUTH_LOW,90); tr=fd.curve(fd.MOUTH_TOP,90); Pm=np.abs(b*[1,0])+b*[0,1]
        ul,dl=project(lr,Pm); ut,dt=project(tr,Pm); islow=dl<=dt; T=np.where(islow[:,None],at(low,ul),at(top,ut)); T[:,0]*=np.where(b[:,0]<-1e-6,-1,1); T[np.abs(b[:,0])<1e-6,0]=0
        if INNER[key][4]>-22 and key not in('Mouth_SmileOpen','Mouth_O','Mouth_U'):      # a closed line: upper and lower lip have different vertices, so keep the two polylines from crossing near the ends
            cor=np.array([T[:,0].argmin(),T[:,0].argmax()]); w=np.abs(T[:,0]).max(); lo=np.setdiff1d(np.where(islow)[0],cor); up=np.setdiff1d(np.where(~islow)[0],cor); e=lambda x: .16*(1-(np.abs(x)/w)**8)
            srt=lambda I: (lambda J: J[np.argsort(T[J,0])])(np.r_[I,cor])
            for _ in range(5):
                J=srt(up); T[lo,1]=np.minimum(T[lo,1],np.interp(T[lo,0],T[J,0],T[J,1])-e(T[lo,0])); J=srt(lo); T[up,1]=np.maximum(T[up,1],np.interp(T[up,0],T[J,0],T[J,1])+e(T[up,0]))
        return b,T,chin,push
    def jaw(s,c): return s.skin.V+(fm.head.opened(s.VC,DR-c)-fm.head.opened(s.VC,DR))      # whole skin with the jaw raised by c
    def mouth_shape(s,key):
        b,T,c,push=s.mouth_targets(key); fm.CUR=c; B=s.jaw(c); M=B[s.mouth]
        D=np.zeros((len(M),3)); D[:,:2]=T-M[:,[0,2]]; zn=-15.6; zb=-43.1+c        # lips travel on top of the jaw motion; nose and chin tip stay put
        X=np.vstack([M[:,[0,2]],[[0,zn],[4,zn-.4],[-4,zn-.4]]]); DD=np.vstack([D,np.zeros((3,3))]); rb=RBF(X,DD,19.0)
        win=lambda P: (1-smooth(zn-3.6,zn,P[:,1]))*(1-smooth(19,29,np.abs(P[:,0])))*smooth(zb+1.2,zb+7.5,P[:,1])
        I=np.where(s.front)[0]; P=B[I][:,[0,2]]; w=win(P); k=w>1e-4; dd=np.zeros((len(I),3)); dd[k]=rb(P[k])*w[k][:,None]; bf=F(P[:,0],P[:,1]); res=B[I,1]-bf
        mv=np.abs(dd).max(1)>1e-5; Q=P+dd[:,:2]; V=B.copy(); J=I[mv]; V[J,0]=Q[mv,0]; V[J,2]=Q[mv,1]; V[J,1]=lerp(B[J,1],F(Q[mv,0],Q[mv,1])+res[mv]*(1-smooth(.5,3.5,np.linalg.norm(dd[mv,:2],axis=1))),s.fw[J]); V[np.abs(s.X0[:,0])<1e-6,0]=0
        V=s.relax(V,base=B); V[s.mouth]=np.stack([T[:,0],F(T[:,0],T[:,1]),T[:,1]],1)
        lift={'Mouth_Smile':1.0,'Mouth_SmileOpen':.75,'Mouth_Cat':.6}.get(key,0)
        if lift:
            xx,ff,zz=V.T; ax_=np.abs(xx); w=.85*lift*gauss(zz+17.0,5.2)*gauss(ax_-22.0,7.5)*smooth(8,26,ff)*smooth(-10.0,-15.0,zz)*s.front; V=V+np.stack([np.sign(xx)*.45*w,.70*w,.55*w],1)      # a smile lifts the cheeks
        if push: V[:,1]+=push*gauss(V[:,0],5.5)*gauss(V[:,2]+26.0,4.2)*s.front
        if INNER[key][4]>-22 and key not in('Mouth_SmileOpen','Mouth_O','Mouth_U'):      # soft lips on closed shapes
            zc=np.interp(np.abs(V[:,0]),MOUTHS[key][0][:,0],MOUTHS[key][0][:,1]); z=V[:,2]-zc; w=gauss(V[:,0],5.0)*s.front; V[:,1]+=w*(0.42*gauss(z-1.7,1.0)-0.30*gauss(z,0.7)+0.45*gauss(z+2.0,1.2)-0.30*gauss(z+5.2,1.8))
            hold=gauss(V[:,0]*0+np.abs(V[:,0])-MOUTHS[key][0][-1,0]-1.4,1.5)*gauss(z*0+V[:,2]-MOUTHS[key][0][-1,1],1.8)*s.front; V[:,1]-=(0.55 if key=='Mouth_Smile' else 0.25)*hold      # little dimple beside the corner
        out={'Face_Skin':V}; bn=V[s.mouth]; out['Face_MouthInner']=s.mouth_inner_pos(bn,key); out['Face_Tongue']=s.tongue_pos(key); out['Face_Teeth']=s.teeth_pos(key); fm.CUR=0.0; return out
    def puff(s,V,front=1.0):
        """full, round cheeks, as a delta on the resting face"""
        x,f,z=V.T; ax=np.abs(x); w=gauss(z+20.0,6.5)*gauss(ax-21.0,8.5)*smooth(8,26,f)*smooth(-10.0,-15.5,z)*front; return np.stack([np.sign(x)*1.6*w,1.6*w,0*w],1)
    def brow_shape(s,pts):
        p=[q for q in s.eye_parts if q.name=='Brow_L'][0]; ref=fd.curve(fd.BROW,18) if False else catmull(fd.BROW,60); cv=C(pts,60); P=p.V[:,[0,2]]; u,_=project(ref,P); c0=at(ref,u); 
        def fr(cv): h=.05; t=norm(at(cv,np.clip(u+h,0,1))-at(cv,np.clip(u-h,0,1))); return t,np.stack([-t[:,1],t[:,0]],1)
        t0,n0=fr(ref); d=P-c0; a=(d*t0).sum(1); b=(d*n0).sum(1); t1,n1=fr(cv); Q=at(cv,u)+a[:,None]*t1+b[:,None]*n1; V=np.stack([Q[:,0],F(Q[:,0],Q[:,1])+p.V[:,1]-F(P[:,0],P[:,1]),Q[:,1]],1); return {'Brow_L':V,'Brow_R':V*[-1,1,1]}
    def make_shapes(s):
        parts=[s.skin]
        for p in s.eye_parts: parts+= [p,p.mirrored(p.name[:-1]+'R')]
        r=[p for p in parts if p.name=='Eye_Light_R'][0]; x=-r.V[:,0]-1.75; r.V[:,1]=fp.eye_f(x,r.V[:,2],.50); r.V[:,0]=-x      # the light comes from one side, so the highlight is not mirrored
        neutral=s.mouth_shape('Neutral')
        s.minner.V=neutral['Face_MouthInner'].copy(); s.tongue.V=neutral['Face_Tongue'].copy(); s.teeth.V=neutral['Face_Teeth'].copy()
        X=np.stack(np.meshgrid(np.linspace(-20,17,30),np.linspace(8.6,16.4,6)),-1); s.fringe=fp.strip_mesh(X,0.16,'Face_Fringe','fringe')
        parts+= [s.minner,s.tongue,s.teeth,s.fringe,*s.ears]
        s.parts={p.name:p for p in parts}; R=s.skin.V.copy(); s.ref_skin=R
        s.shapes={}
        for k in MOUTHS:
            if k!='Neutral': s.shapes[k]={n:v-neutral[n] for n,v in s.mouth_shape(k).items()}
        s.rest=neutral['Face_Skin']; s.shapes['Cheek_Puff']={'Face_Skin':s.puff(s.rest,s.front),**{n:s.puff(neutral[n]) for n in ('Face_MouthInner','Face_Tongue','Face_Teeth')}}      # the inside of the mouth goes along, so no gap opens at the lips
        for name in EYES:
            for sd,suf in ((0,''),(1,'_L'),(-1,'_R')):
                if sd and name not in('Blink','Eye_Smile'): continue
                o=s.eye_shape(name,sd); s.shapes[name+suf]={n:v-(R if n=='Face_Skin' else s.parts[n].V) for n,v in o.items()}
        for k,p in BROWS.items(): s.shapes[k]={n:v-s.parts[n].V for n,v in s.brow_shape(p).items()}
        # iris size
        d={}
        for sd,mx in (('L',1),('R',-1)):
            V=s.parts['Eye_Iris_'+sd].V; Q=V.copy(); Q[:,0]=mx*(fd.IRIS_C[0]+(mx*V[:,0]-fd.IRIS_C[0])*.80); Q[:,2]=fd.IRIS_C[1]+(V[:,2]-fd.IRIS_C[1])*.80; Q[:,1]=fp.eye_f(mx*Q[:,0],Q[:,2],0.28); d['Eye_Iris_'+sd]=Q-V
        s.shapes['Iris_Small']=d
        s.skin.V=neutral['Face_Skin'].copy()
        CH=s.shapes['Cheek_Puff']; BASE=0.5      # round cheeks belong to the resting face; the shape key adds more on top
        # orientation of interior patches
        for m in (s.teeth,):
            if corner_normals(m)[...,1].mean()<0: m.flip()
        for m in (s.tongue,):
            v=m.V.copy(); m.V=s.tongue_pos('Mouth_SmileOpen'); 
            if corner_normals(m)[...,1].mean()<0: m.flip()
            m.V=v
        m=s.minner; v=m.V.copy(); m.V=v+s.shapes['Mouth_SmileOpen']['Face_MouthInner']; t=m.F[:,3]<0
        if corner_normals(m)[t][...,1].mean()<0: m.flip()
        m.V=v
        for n,d in CH.items(): s.parts[n].V=s.parts[n].V+BASE*d
    def posed(s,weights):
        """list of meshes with shape weights applied (world coordinates)"""
        out=[]
        for n,p in s.parts.items():
            q=p.copy(); 
            for k,w in weights.items():
                d=s.shapes[k].get(n); 
                if d is not None: q.V=q.V+d*w
            q.V=q.V+HEAD0; q.outline=1.0 if n in('Face_Skin','Face_Ear_L','Face_Ear_R') else 0; out.append(q)
        return out
def part_vertex(m,part):
    r=np.zeros(len(m.V),int); 
    for p in (2,1): r[m.F[part==p].ravel()]=p
    r[m.F[part==0].ravel()]=0; return r
PRESETS={'neutral':{},'concept':{'Mouth_SmileOpen':1},'joy':{'Mouth_SmileOpen':1,'Eye_Smile':1,'Brow_Up':.5},'smile':{'Mouth_Smile':1,'Eye_Gentle':.7},'angry':{'Eye_Half':.3,'Brow_Angry':1,'Mouth_Sad':1},'sad':{'Eye_Half':.4,'Brow_Sad':1,'Mouth_Sad':.8},
 'surprised':{'Eye_Wide':1,'Iris_Small':.7,'Mouth_O':.9,'Brow_Up':1},'sulky':{'Eye_Half':.55,'Mouth_Pout':1,'Brow_Angry':.6,'Cheek_Puff':1},'wink':{'Blink_L':1,'Mouth_SmileOpen':1},'blink':{'Blink':1},'cat':{'Mouth_Cat':1,'Eye_Gentle':.6},
 'A':{'Mouth_A':1},'I':{'Mouth_I':1},'U':{'Mouth_U':1},'E':{'Mouth_E':1},'O':{'Mouth_O':1}}
FMAT={'skin':dict(color=0xfbdccb,shade=[.93,.76,.73],soft=.12,th=.0,line=0x5a2f2a),'eyewhite':dict(color=0xe9e7ec,unlit=True),'iris':dict(color=0x2a2a30,unlit=True),'lash':dict(color=0x17141a,unlit=True),'brow':dict(color=0x17141a,unlit=True),'mouth':dict(color=0x3a1a20,unlit=True),'tongue':dict(color=0xbd7072,unlit=True),'teeth':dict(color=0xf6f1ef,unlit=True)}
if __name__=='__main__':
    import facerig
    pickle.dump(facerig.FaceRig(),open(OUT+'/facerig.pkl','wb')); print('face rig ok')
