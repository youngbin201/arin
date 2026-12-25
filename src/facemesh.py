from core import *
import bpy
import head, face2d as fd
from scipy.spatial import cKDTree
HS=head.HS
def dense(nth=220,nt=420):
    th=np.linspace(0,np.pi,nth); t=np.linspace(0,HS.T,nt); return th,t,head.head_points(th,t)
TH,TT,DP=dense()
DPC=head.head_points_closed(TH,TT)      # the resting face on the same grid
class Surf:
    """bilinear lookup on the dense half head"""
    def __call__(s,uv):
        uv=np.asarray(uv,float); a=np.clip(uv[...,0]/np.pi*(len(TH)-1),0,len(TH)-1.0001); b=np.clip(uv[...,1]/HS.T*(len(TT)-1),0,len(TT)-1.0001)
        i=a.astype(int);j=b.astype(int);u=(a-i)[...,None];v=(b-j)[...,None]
        return (DP[j,i]*(1-u)+DP[j,i+1]*u)*(1-v)+(DP[j+1,i]*(1-u)+DP[j+1,i+1]*u)*v
S=Surf()
TCUT=HS.t[14]   # the remeshed part stops at the throat; neck and chest continue as clean rings
_front=(DP[...,1]>10)&(DP[...,2]<45)&(np.arange(len(TT))[:,None]<int(len(TT)*0.72))
_JI=np.argwhere(_front); _tree=cKDTree(DP[_front][:,[0,2]])
def invert(xz):
    """front projection (x,z) -> (theta,t)"""
    xz=np.atleast_2d(np.asarray(xz,float)); 
    d,k=_tree.query(xz,k=8); f=DP[_front][:,1][k]; best=np.argmax(f-4*d,axis=1); ji=_JI[k[np.arange(len(k)),best]]
    uv=np.stack([TH[ji[:,1]],TT[ji[:,0]]],1)
    for _ in range(12):
        p=S(uv); e=xz-p[:,[0,2]]; h=1e-3
        ju=(S(uv+[h,0])-S(uv-[h,0]))[:,[0,2]]/(2*h); jv=(S(uv+[0,h*20])-S(uv-[0,h*20]))[:,[0,2]]/(40*h)
        det=ju[:,0]*jv[:,1]-ju[:,1]*jv[:,0]; det=np.where(np.abs(det)<1e-6,1e-6,det)
        du=(e[:,0]*jv[:,1]-e[:,1]*jv[:,0])/det; dv=(ju[:,0]*e[:,1]-ju[:,1]*e[:,0])/det
        uv=uv+np.clip(np.stack([du,dv],1),[-.05,-1.5],[.05,1.5])*0.9; uv[:,0]=np.clip(uv[:,0],0,np.pi)
    return uv
_HM={}
CUR=0.0      # how far the jaw is raised from the wide-open reference (head.DROP = mouth closed)
def _heightmap(c):
    c=round(float(c),3)
    if c not in _HM:
        from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator, RectBivariateSpline
        from scipy.ndimage import gaussian_filter
        D=head.opened(DPC,head.DROP-c); du=np.gradient(D,axis=1); dv=np.gradient(D,axis=0); n=norm(np.cross(du,dv)); n*=np.sign(n[len(TT)//3,2,1])
        k=(n[...,1]>0.12)&(D[...,1]>0)&(D[...,2]>-47)&(D[...,2]<62)&(np.arange(len(TT))[:,None]<=np.searchsorted(TT,HS.t[12]))   # stop at the chin edge: the throat behind it would fold the map
        P=D[k]; P2=np.vstack([P,P[P[:,0]<8]*[-1,1,1]]); xs=np.arange(-6,46.01,0.25); zs=np.arange(-47,60.01,0.25); X,Z=np.meshgrid(xs,zs,indexing='ij')
        f=LinearNDInterpolator(P2[:,[0,2]],P2[:,1])(X,Z); g=NearestNDInterpolator(P2[:,[0,2]],P2[:,1])(X,Z); f=np.where(np.isnan(f),g,f); f=gaussian_filter(f,1.2)
        _HM[c]=RectBivariateSpline(xs,zs,f,kx=3,ky=3)
    return _HM[c]
def front_f(x,z,c=None):
    x=np.abs(np.asarray(x,float)); z=np.asarray(z,float); x,z=np.broadcast_arrays(x,z); return _heightmap(CUR if c is None else c).ev(np.clip(x,0,45.9).ravel(),np.clip(z,-46.9,59.9).ravel()).reshape(x.shape)
def front_f_old(x,z):
    """forward coordinate of the face surface at front-projected x,z (any sign of x)"""
    x=np.asarray(x,float); z=np.asarray(z,float); return S(invert(np.stack([np.abs(x).ravel(),z.ravel()],1)))[:,1].reshape(x.shape)
def front_point(x,z,off=0.):
    x=np.asarray(x,float); z=np.asarray(z,float); sx=np.where(x<0,-1.,1.)
    uv=invert(np.stack([np.abs(x).ravel(),z.ravel()],1)); p=S(uv)
    if np.any(off):
        h=.004; a=S(uv+[h,0])-S(uv-[h,0]); b=S(uv+[0,.4])-S(uv-[0,.4]); n=norm(np.cross(a,b)); n*=np.sign(n[:,1:2])
        p=p+n*np.broadcast_to(np.asarray(off,float).ravel()[:,None] if np.ndim(off) else off,(len(p),1))
    p[:,0]*=sx.ravel(); return p.reshape(x.shape+(3,))
def stretch(P):
    """inflate the face so that uniform quads end up denser around the features"""
    x,f,z=P[...,0],P[...,1],P[...,2]
    w=smooth(5,40,f)*smooth(-72,-54,z)*(1-smooth(12,45,z)); c=np.array([0,20.,-12.]); return c+(P-c)*(1+0.75*w)[...,None]
def build(faces=2600):
    from mathutils.geometry import delaunay_2d_cdt
    from mathutils.bvhtree import BVHTree
    sc=np.array([40.,1.0]) # make parameter space roughly isotropic for the CDT
    eye=resample(np.vstack([fd.EYE_HOLE,fd.EYE_HOLE[:1]]),90,closed=False)[:-1]; mouth=resample(fd.MOUTH_HALF,64)
    euv=invert(eye); muv=invert(mouth); muv[0,0]=muv[-1,0]=0
    th=np.linspace(0,np.pi,100); t=np.r_[np.linspace(0,TCUT,130)]
    G=np.stack(np.meshgrid(th,t),-1).reshape(-1,2)
    from matplotlib.path import Path
    pe=Path(euv*sc); mpoly=np.vstack([muv,[[ -1,muv[-1,1]],[-1,muv[0,1]]]]); pm=Path(mpoly*sc)
    keep=~pe.contains_points(G*sc,radius=0)&~pm.contains_points(G*sc)
    G=G[keep]
    # drop grid points too close to the outlines
    tr=cKDTree(np.vstack([euv,muv])*sc); d,_=tr.query(G*sc); G=G[(d>0.55)|(G[:,0]<1e-9)&(d>0.25)]
    pts=np.vstack([euv,muv,G]); ne,nm=len(euv),len(muv)
    edges=[(i,(i+1)%ne) for i in range(ne)]+[(ne+i,ne+i+1) for i in range(nm-1)]
    vv,ee,ff,*_=delaunay_2d_cdt([tuple(p) for p in pts*sc],edges,[],0,1e-6)
    vv=np.array([tuple(v) for v in vv])/sc; ff=np.array([f for f in ff if len(f)==3])
    cen=vv[ff].mean(1); bad=pe.contains_points(cen*sc)|pm.contains_points(cen*sc); ff=ff[~bad]
    P=S(vv); P[vv[:,0]<1e-9,0]=0; P[vv[:,0]>np.pi-1e-9,0]=0
    m=Mesh('half',P,np.c_[ff,np.full(len(ff),-1)])
    # close the crown with the pole
    top=np.argsort(vv[vv[:,1]<1e-9][:,0]); ti=np.where(vv[:,1]<1e-9)[0][top]; pole=len(P); m.V=np.vstack([m.V,HS.pole]); 
    m.F=np.vstack([m.F,[[ti[i],ti[i+1],pole,-1] for i in range(len(ti)-1)]]); m.UV=np.zeros((len(m.F),4,2))
    # consistent orientation from parameter space
    vv2d=np.vstack([vv,[[np.pi/2,-5]]]); tri=m.F[:,:3]; a2=vv2d[tri]; ar=np.cross(np.c_[a2[:,1]-a2[:,0],np.zeros(len(tri))],np.c_[a2[:,2]-a2[:,0],np.zeros(len(tri))])[:,2]
    s=ar<0; m.F[s,:3]=m.F[s][:,[1,0,2]]
    k=np.argmax(m.V[tri].mean(1)[:,1]); t0=m.F[k,:3]; nn=np.cross(m.V[t0[1]]-m.V[t0[0]],m.V[t0[2]]-m.V[t0[0]])
    if nn[1]<0: m.F[:,:3]=m.F[:,[1,0,2]]
    used=np.zeros(len(m.V),bool); used[m.F[:,:3]]=True; print('unused verts',(~used).sum())
    mp=np.cumsum(used)-1; m.V=m.V[used]; m.F[:,:3]=mp[m.F[:,:3]]; vv2=np.vstack([vv,[[np.pi/2,0]]])[used]
    ea=np.sort(np.concatenate([m.F[:,[0,1]],m.F[:,[1,2]],m.F[:,[2,0]]]),1); u,cn=np.unique(ea,axis=0,return_counts=True); print('input edges >2:',(cn>2).sum(),'boundary',(cn==1).sum())
    base=m.copy(); st=m.copy(); st.V=stretch(m.V)
    q=quadriflow(st,faces,sym=False,boundary=True,seed=1)
    print('quads',len(q.F),'tris in result',(q.F[:,3]<0).sum())
    # pull back
    bvh=BVHTree.FromPolygons([tuple(v) for v in st.V],[tuple(f[:3]) for f in st.F.tolist()])
    out=np.zeros_like(q.V); uvs=np.zeros((len(q.V),2))
    for i,v in enumerate(q.V):
        loc,nn,fi,dist=bvh.find_nearest(tuple(v)); tri=st.F[fi,:3]; A,B,C=st.V[tri]; 
        v0,v1,v2=B-A,C-A,np.array(loc)-A; d00,d01,d11,d20,d21=v0@v0,v0@v1,v1@v1,v2@v0,v2@v1; den=d00*d11-d01*d01
        b=(d11*d20-d01*d21)/den; c=(d00*d21-d01*d20)/den; w=np.array([1-b-c,b,c]); out[i]=w@base.V[tri]; uvs[i]=w@vv2[tri]
    q.V=out
    return q,uvs,base

def boundary_loops(F):
    """ordered boundary loops of an oriented quad/tri mesh (follows face winding)"""
    E={}
    for f in F:
        k=4 if f[3]>=0 else 3
        for i in range(k): E[(f[i],f[(i+1)%k])]=1
    nxt={}
    for (a,b) in E:
        if (b,a) not in E: nxt[a]=b
    loops=[]
    while nxt:
        s0=next(iter(nxt)); L=[s0]; c=nxt.pop(s0)
        while c!=s0 and c in nxt: L.append(c); c=nxt.pop(c)
        loops.append(L)
    return loops
def closest_on(poly,p,closed):
    Q=np.vstack([poly,poly[:1]]) if closed else poly
    a=Q[:-1];b=Q[1:]; d=b-a; t=np.clip(((p-a)*d).sum(1)/np.maximum((d*d).sum(1),1e-12),0,1); c=a+t[:,None]*d; k=np.argmin(((c-p)**2).sum(1)); return c[k],np.sqrt(((c[k]-p)**2).sum())
def cleanup(q,uv,it=14):
    """snap the borders to the traced outlines, relax the interior, reproject on the smooth surface"""
    from mathutils.bvhtree import BVHTree
    nv=len(q.V); fixed=np.zeros(nv,bool); mid=np.zeros(nv,bool); eye=[];mouth=[]
    loops=boundary_loops(q.F); V=q.V
    eyeP=fd.EYE_HOLE; mP=fd.MOUTH_HALF
    for L in loops:
        c=V[L].mean(0); 
        if len(L)<60 and c[0]>8 and abs(c[2])<8: 
            eye=L
        else: main=L
    lab={}
    for i in main:
        x,f,z=V[i]; cp,d=closest_on(mP,np.array([x,z]),False)
        lab[i]='m' if (x>.3 and f>30 and -39.5<z<-20) else 'c'      # the only border away from the centre line on the front is the mouth
    inn=[lab[i]=='m' for i in main]
    for k,on in enumerate(inn):                                      # plus the two centre-line points it starts and ends on
        if on:
            for j in (k-1,(k+1)%len(main)):
                if not inn[j]: lab[main[j]]='m'
    run=[k for k,i in enumerate(main) if lab[i]=='c' and V[i][0]>0.6 and V[i][2]<-25 and V[i][1]<32]
    run=sorted(run); br=[j for j in range(1,len(run)) if run[j]-run[j-1]>1]
    if br: run=run[br[0]:]+run[:br[0]]
    run=[(run[0]-1)%len(main)]+run+[(run[-1]+1)%len(main)]
    bot=[main[k] for k in run]
    if V[bot[0],1]<V[bot[-1],1]: bot=bot[::-1]
    for i in bot: lab[i]='b'
    # eye border: keep order, distribute along the outline by arclength
    ang=lambda P: np.unwrap(np.arctan2(P[:,1]-0.0,P[:,0]-20.5))
    E2=V[eye][:,[0,2]]; pr=[]
    Q=np.vstack([eyeP,eyeP[:1]]); sl=np.r_[0,np.cumsum(np.linalg.norm(np.diff(Q,axis=0),axis=1))]
    s0=[]
    for p in E2:
        a=Q[:-1];b=Q[1:];d=b-a;t=np.clip(((p-a)*d).sum(1)/np.maximum((d*d).sum(1),1e-12),0,1);c=a+t[:,None]*d;k=np.argmin(((c-p)**2).sum(1)); s0.append(sl[k]+t[k]*(sl[k+1]-sl[k]))
    s0=np.array(s0); per=sl[-1]; dirn=np.sign(np.median((np.diff(s0)+per/2)%per-per/2)); 
    n=len(eye); tgt=(s0[0]+dirn*np.arange(n)*per/n); off=np.median(((s0-tgt)+per/2)%per-per/2); tgt=0.5*tgt+0.5*(tgt+((s0-tgt-off+per/2)%per-per/2))+off
    ex=np.stack([np.interp(tgt%per,sl,Q[:,k]) for k in (0,1)],1); uv[eye]=invert(ex); fixed[eye]=True
    mi=[i for i in main if lab[i]=='m']
    # mouth chain ordering bottom centre -> corner -> top centre
    k0=[main.index(i) for i in mi]; seq=sorted(k0); br=[j for j in range(1,len(seq)) if seq[j]-seq[j-1]>1]; 
    if br: seq=seq[br[0]:]+seq[:br[0]]
    chain=[main[j] for j in seq]
    if V[chain[0],2]>V[chain[-1],2]: chain=chain[::-1]
    Qm=mP; sm=np.r_[0,np.cumsum(np.linalg.norm(np.diff(Qm,axis=0),axis=1))]; corner=sm[np.argmax(Qm[:,0]+0.35*Qm[:,1])]
    pc=np.array([closest_on(Qm,V[i][[0,2]],False)[0] for i in chain]); 
    ss=np.array([sm[np.argmin(((Qm-p)**2).sum(1))] for p in pc]); ss[0]=0; ss[-1]=sm[-1]
    ic=int(np.argmin(np.abs(ss-corner))); m=len(chain); tg=np.r_[np.linspace(0,corner,ic+1),np.linspace(corner,sm[-1],m-ic)[1:]]
    mx=np.stack([np.interp(tg,sm,Qm[:,k]) for k in (0,1)],1); uv[chain]=invert(mx); fixed[chain]=True
    for i in chain: lab[i]='m'
    for i in (chain[0],chain[-1]): uv[i,0]=0.0
    for i in main:
        if lab[i]=='c': mid[i]=True
        if lab[i]=='b': fixed[i]=True; uv[i,1]=TCUT
    ring=S(np.stack([np.linspace(0,np.pi,400),np.full(400,TCUT)],1)); rl=np.r_[0,np.cumsum(np.linalg.norm(np.diff(ring,axis=0),axis=1))]
    want=np.linspace(0,rl[-1],len(bot)); uv[bot,0]=np.interp(want,rl,np.linspace(0,np.pi,400)); uv[bot[0],0]=0; uv[bot[-1],0]=np.pi
    P=S(uv); P[[bot[0],bot[-1]],0]=0; back=mid&(V[:,1]<5)&(V[:,2]<66)|mid&(V[:,1]<-5)
    P[mid,0]=0; q.V=P
    nb=[set() for _ in range(nv)]
    for f in q.F:
        for a,b in ((0,1),(1,2),(2,3),(3,0)): nb[f[a]].add(f[b]); nb[f[b]].add(f[a])
    nbm=[[j for j in nb[i] if (mid[j] or (fixed[j] and abs(P[j,0])<1e-6))] if mid[i] else list(nb[i]) for i in range(nv)]
    # dense surface for reprojection
    dn=len(TH); quad=np.stack(np.meshgrid(np.arange(len(TT)-1),np.arange(dn-1),indexing='ij'),-1).reshape(-1,2)
    idx=lambda j,i:j*dn+i
    DF=np.stack([idx(quad[:,0],quad[:,1]),idx(quad[:,0],quad[:,1]+1),idx(quad[:,0]+1,quad[:,1]+1),idx(quad[:,0]+1,quad[:,1])],1)
    DV=DP.reshape(-1,3); topc=np.arange(dn-1); DV2=np.vstack([DV,HS.pole]); polys=[tuple(f) for f in DF.tolist()]+[(int(i),int(i)+1,len(DV)) for i in topc]
    tcen=np.r_[TT[quad[:,0]],np.zeros(len(topc))]; polys=[p for p,tc in zip(polys,tcen) if tc<=TCUT+0.5]
    bvh=BVHTree.FromPolygons([tuple(v) for v in DV2],polys)
    mv=np.where(~fixed)[0]
    for k in range(it):
        N=q.V.copy()
        for i in mv:
            J=nbm[i]
            if J: N[i]=0.45*q.V[i]+0.55*q.V[J].mean(0)
        for i in mv:
            loc=bvh.find_nearest(tuple(N[i]))[0]; N[i]=loc
            if mid[i]: N[i,0]=0
        q.V=N
    q.V[mid,0]=0; q.V[[chain[0],chain[-1]],0]=0
    q.V[[bot[0],bot[-1]],0]=0; return q,eye,chain,bot,uv[bot,0]
def smooth_normals(P,k=0.0):
    pass
if __name__=='__main__':
    import pickle
    q,uv,base=build(3300); q,eye,chain,bot,bth=cleanup(q,uv); pickle.dump((q,eye,chain,bot,bth),open(OUT+'/qhalf.pkl','wb'))
    e=np.sort(np.concatenate([q.F[:,[0,1]],q.F[:,[1,2]],q.F[:,[2,3]],q.F[:,[3,0]]]),1); u,c=np.unique(e,axis=0,return_counts=True); b=u[c==1]; print('boundary edges',len(b),'nonmanifold',(c>2).sum(),'eye',len(eye),'mouth',len(chain),'bottom',len(bot))
