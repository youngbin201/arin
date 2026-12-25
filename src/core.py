"""Shared geometry helpers. Units: T (1 T = 1px of the turnaround sheet).
Axes while modelling: x = character's left, f = forward, z = up."""
import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator, interp1d
from paths import OUT

def lerp(a,b,t): return a+(b-a)*t
def smooth(e0,e1,x):
    t=np.clip((np.asarray(x,float)-e0)/(e1-e0),0,1); return t*t*(3-2*t)
def gauss(x,s): return np.exp(-0.5*(np.asarray(x,float)/s)**2)
def norm(v,axis=-1):
    v=np.asarray(v,float); return v/np.maximum(np.linalg.norm(v,axis=axis,keepdims=True),1e-12)

class Mesh:
    """polygon soup with shared verts. F: (m,4) ints, -1 in last slot for triangles. UV: (m,4,2) in island space."""
    def __init__(s,name,V,F,UV=None,mat='skin',size=None,smooth_angle=180.,**kw):
        s.name=name; s.V=np.asarray(V,float); s.F=np.asarray(F,int)
        s.UV=np.zeros((len(s.F),4,2)) if UV is None else np.asarray(UV,float)
        s.mat=mat; s.size=size; s.smooth_angle=smooth_angle
        s.outline=1.0; s.paint=None; s.tag=kw
        s.custom_normals=None; s.ow=None
    def copy(s):
        import copy; m=copy.copy(s); m.V=s.V.copy(); m.F=s.F.copy(); m.UV=s.UV.copy(); m.tag=dict(s.tag); return m
    def tris(s):
        F=s.F; q=F[:,3]>=0
        t=[F[:,[0,1,2]], F[q][:,[0,2,3]]]
        return np.concatenate(t)
    def ntri(s): return len(s.F)+int((s.F[:,3]>=0).sum())
    def flip(s):
        q=s.F[:,3]>=0
        F=s.F.copy(); U=s.UV.copy()
        F[q]=s.F[q][:,::-1]; U[q]=s.UV[q][:,::-1]
        F[~q,:3]=s.F[~q,:3][:,::-1]; U[~q,:3]=s.UV[~q,:3][:,::-1]
        s.F=F; s.UV=U; 
        if s.custom_normals is not None: s.custom_normals=-s.custom_normals
        return s
    def mirrored(s,name=None):
        m=s.copy(); m.V[:,0]*=-1; m.flip()
        if m.custom_normals is not None: m.custom_normals=-m.custom_normals; m.custom_normals[:,0]*=-1
        if name: m.name=name
        return m

def join(ms,name=None):
    V=[];F=[];U=[];o=0
    for m in ms:
        f=m.F.copy(); f[f>=0]+=o; V.append(m.V);F.append(f);U.append(m.UV);o+=len(m.V)
    r=Mesh(name or ms[0].name,np.concatenate(V),np.concatenate(F),np.concatenate(U),ms[0].mat,ms[0].size,ms[0].smooth_angle)
    r.outline=ms[0].outline; r.paint=ms[0].paint; r.tag=dict(ms[0].tag)
    return r

def grid(P,closed_u=False,closed_v=False,uv=None,flip=False,cap0=None,cap1=None):
    """P (nv,nu,3). Returns V,F,UV with uv in 0..1 (u across nu, v across nv). caps: 'fan' puts a pole."""
    P=np.asarray(P,float); nv,nu=P.shape[:2]
    V=P.reshape(-1,3)
    iu=np.arange(nu if closed_u else nu-1); iv=np.arange(nv if closed_v else nv-1)
    J,I=np.meshgrid(iv,iu,indexing='ij'); J=J.ravel(); I=I.ravel()
    I1=(I+1)%nu; J1=(J+1)%nv
    F=np.stack([J*nu+I,J*nu+I1,J1*nu+I1,J1*nu+I],1)
    du=1.0/(nu if closed_u else nu-1); dv=1.0/(nv if closed_v else nv-1)
    if uv is None:
        U=np.stack([np.stack([I*du,J*dv],1),np.stack([(I+1)*du,J*dv],1),np.stack([(I+1)*du,(J+1)*dv],1),np.stack([I*du,(J+1)*dv],1)],1)
    else:
        uv=np.asarray(uv) # (nv(+1),nu(+1),2)
        U=np.stack([uv[J,I],uv[J,I+1 if closed_u else I1],uv[J+1 if closed_v else J1,I+1 if closed_u else I1],uv[J+1 if closed_v else J1,I]],1)
    V=[V];Fs=[F];Us=[U];n=nv*nu
    def fan(row,center,rev,vcoord):
        nonlocal n
        V.append(np.asarray(center,float)[None]); c=n; n+=1
        a=row*nu+np.arange(nu if closed_u else nu-1); b=row*nu+(np.arange(nu if closed_u else nu-1)+1)%nu
        f=np.stack([a,b,np.full_like(a,c),np.full_like(a,-1)],1)
        k=np.arange(len(a)); 
        uu=np.stack([np.stack([k*du,np.full(len(k),vcoord)],1),np.stack([(k+1)*du,np.full(len(k),vcoord)],1),np.stack([(k+.5)*du,np.full(len(k),vcoord)],1),np.zeros((len(k),2))],1)
        if uv is not None:   # caps inherit the ring's own layout, pole at its centroid
            q=np.asarray(uv,float)[row]; cq=q[:-1].mean(0) if closed_u else q.mean(0); uu=np.stack([q[k],q[k+1],np.broadcast_to(cq,(len(k),2)),np.zeros((len(k),2))],1)
        if rev: f[:,:3]=f[:,[1,0,2]]; uu[:,:3]=uu[:,[1,0,2]]
        Fs.append(f);Us.append(uu)
    if cap0 is not None: fan(0,cap0,True,0.0)
    if cap1 is not None: fan(nv-1,cap1,False,1.0)
    V=np.concatenate(V);F=np.concatenate(Fs);U=np.concatenate(Us)
    m=Mesh('g',V,F,U)
    if flip: m.flip()
    return m

def catmull(P,n,closed=False,per_seg=False):
    """Smooth interpolating curve through points, n samples, chord-length C2 spline."""
    P=np.asarray(P,float)
    if closed: P=np.vstack([P,P[:1]])
    d=np.r_[0,np.cumsum(np.maximum(np.linalg.norm(np.diff(P,axis=0),axis=1)**0.5,1e-6))]
    if len(P)==2:
        t=np.linspace(0,1,n)[:,None]; return P[0]*(1-t)+P[1]*t
    cs=CubicSpline(d,P,bc_type='periodic' if closed else 'natural')
    fine=cs(np.linspace(0,d[-1],max(400,n*8)))
    return resample(fine,n,closed)

def resample(P,n,closed=False):
    s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(P,axis=0),axis=1))]
    q=np.linspace(0,s[-1],n+1)[:-1] if closed else np.linspace(0,s[-1],n)
    return np.stack([np.interp(q,s,P[:,k]) for k in range(P.shape[1])],1)

def tangents(P,closed=False):
    if closed: T=np.roll(P,-1,0)-np.roll(P,1,0)
    else: T=np.gradient(P,axis=0)
    return norm(T)

def frames(P,up,closed=False):
    """frame per point: T tangent, N ~ 'up' made perpendicular, B = T x N. up: (3,) or (n,3)"""
    T=tangents(P,closed); up=np.broadcast_to(np.asarray(up,float),P.shape)
    N=norm(up-(up*T).sum(1,keepdims=True)*T); B=np.cross(T,N)
    return T,N,B

def transport(P,n0):
    """parallel transport frames"""
    T=tangents(P); N=np.zeros_like(P); n=np.asarray(n0,float); n=norm(n-(n@T[0])*T[0]); N[0]=n
    for i in range(1,len(P)):
        v=N[i-1]; a=np.cross(T[i-1],T[i]); s=np.linalg.norm(a); c=T[i-1]@T[i]
        if s>1e-9:
            k=a/s; v=v*c+np.cross(k,v)*s+k*(k@v)*(1-c)
        N[i]=norm(v-(v@T[i])*T[i])
    return T,N,np.cross(T,N)

def sweep(P,N,B,section,closed_path=False,cap=True,uvw=None):
    """section: (n,k,2) offsets in (B,N) or function i->(k,2)."""
    Q=P[:,None,:]+section[:,:,0:1]*B[:,None,:]+section[:,:,1:2]*N[:,None,:]
    c0=Q[0].mean(0) if cap and not closed_path else None; c1=Q[-1].mean(0) if cap and not closed_path else None
    return grid(Q,closed_u=True,closed_v=closed_path,cap0=c0,cap1=c1)

def tube(P,r,k=8,up=(0,0,1),closed=False,flat=1.0,cap=True):
    P=np.asarray(P,float); r=np.broadcast_to(np.asarray(r,float),(len(P),))
    if closed: T,N,B=frames(P,up,True)
    else: 
        a=np.asarray(up,float); T=tangents(P)
        if abs(T[0]@norm(a))>.95: a=np.array([1.,0.3,0.1])
        T,N,B=transport(P,a)
    th=np.arange(k)/k*2*np.pi
    sec=np.stack([np.cos(th),np.sin(th)*flat],1)[None]*r[:,None,None]
    return sweep(P,N,B,sec,closed_path=closed,cap=cap)

def fix_orient(m):
    """make closed mesh face outward using signed volume"""
    t=m.tris(); a,b,c=m.V[t[:,0]],m.V[t[:,1]],m.V[t[:,2]]
    vol=np.einsum('ij,ij->i',a,np.cross(b,c)).sum()
    if vol<0: m.flip()
    return m

def weld_map(V,eps=1e-4):
    k=np.round(V/eps).astype(np.int64); _,idx,inv=np.unique(k,axis=0,return_index=True,return_inverse=True); return idx,inv.ravel()

def corner_normals(m,angle=None):
    """per-corner normals (m,4,3), smooth across positions with crease angle"""
    angle=m.smooth_angle if angle is None else angle
    F=m.F; V=m.V; q=F[:,3]>=0
    a=V[F[:,0]];b=V[F[:,1]];c=V[F[:,2]];d=np.where(q[:,None],V[F[:,3]],V[F[:,0]])
    fn=np.cross(c-a,np.where(q[:,None],d-b,c-b)); fn[~q]=np.cross(b-a,c-a)[~q]
    un=norm(fn)
    _,inv=weld_map(V); nw=inv.max()+1
    k=np.where(q,4,3)
    ci=np.repeat(np.arange(len(F)),4).reshape(-1,4)
    # angle weights
    P=np.stack([a,b,c,d],1); W=np.zeros((len(F),4))
    for j in range(4):
        pr=np.where(q,(j-1)%4,(j-1)%3 if j<3 else 0); nx=np.where(q,(j+1)%4,(j+1)%3 if j<3 else 0)
        e0=norm(P[np.arange(len(F)),pr]-P[:,j]); e1=norm(P[np.arange(len(F)),nx]-P[:,j])
        W[:,j]=np.arccos(np.clip((e0*e1).sum(1),-1,1))
    W[~q,3]=0
    N=np.zeros((len(F),4,3))
    G=inv[np.where(F>=0,F,F[:,[0,0,0,0]])]
    if angle>=179:
        acc=np.zeros((nw,3))
        for j in range(4): np.add.at(acc,G[:,j],un*W[:,j:j+1])
        N=norm(acc[G]); return N
    # crease aware
    order=np.argsort(G.ravel()); g=G.ravel()[order]; fidx=(np.arange(G.size)//4)[order]; w=W.ravel()[order]
    st=np.searchsorted(g,np.arange(nw)); en=np.searchsorted(g,np.arange(nw),side='right')
    cosT=np.cos(np.radians(angle)); out=np.zeros((G.size,3))
    for s,e in zip(st,en):
        fi=fidx[s:e]; nn=un[fi]; C=nn@nn.T>=cosT
        out[order[s:e]]=(C*w[s:e][None])@nn
    return norm(out).reshape(-1,4,3)

def vertex_normals(m):
    N=corner_normals(m,180); out=np.zeros_like(m.V); 
    ok=m.F>=0; out[m.F[ok]]=N[ok]; return out

# ---------- bpy bridge ----------
def to_bpy(m,name=None):
    import bpy
    me=bpy.data.meshes.new(name or m.name)
    faces=[tuple(f[:4]) if f[3]>=0 else tuple(f[:3]) for f in m.F.tolist()]
    V=np.stack([m.V[:,0],-m.V[:,1],m.V[:,2]],1) # f -> -y : handedness flips, so reverse the winding
    me.from_pydata(V.tolist(),[],[f[::-1] for f in faces]); 
    uvl=me.uv_layers.new(name='UVMap')
    flat=[]
    for f,u in zip(m.F,m.UV):
        uu=u if f[3]>=0 else u[:3]; flat.append(uu[::-1])
    uvl.data.foreach_set('uv',np.concatenate(flat).astype(np.float32).ravel())
    me.update()
    ob=bpy.data.objects.new(name or m.name,me); bpy.context.scene.collection.objects.link(ob); return ob

def from_bpy(ob,like=None,evaluated=False,name=None,mat='skin'):
    import bpy
    if evaluated: 
        dg=bpy.context.evaluated_depsgraph_get(); me=ob.evaluated_get(dg).to_mesh()
    else: me=ob.data
    V=np.zeros(len(me.vertices)*3,np.float32); me.vertices.foreach_get('co',V); V=V.reshape(-1,3).astype(float)
    V=np.stack([V[:,0],-V[:,1],V[:,2]],1)
    uv=None
    if me.uv_layers.active is not None:
        uv=np.zeros(len(me.loops)*2,np.float32); me.uv_layers.active.data.foreach_get('uv',uv); uv=uv.reshape(-1,2)
    F=[];U=[]
    for p in me.polygons:
        vi=list(p.vertices)[::-1]; li=list(p.loop_indices)[::-1]
        if len(vi)==3: F.append(vi+[-1]); U.append([*(uv[li] if uv is not None else np.zeros((3,2))),[0,0]])
        elif len(vi)==4: F.append(vi); U.append(uv[li] if uv is not None else np.zeros((4,2)))
        else:
            for k in range(1,len(vi)-1):
                F.append([vi[0],vi[k],vi[k+1],-1]); U.append([*(uv[[li[0],li[k],li[k+1]]] if uv is not None else np.zeros((3,2))),[0,0]])
    m=Mesh(name or ob.name,V,np.array(F),np.array([np.asarray(x) for x in U]),mat)
    if like is not None: 
        m.mat=like.mat;m.size=like.size;m.smooth_angle=like.smooth_angle;m.outline=like.outline;m.paint=like.paint;m.tag=dict(like.tag);m.name=like.name
    return m

def bpy_reset():
    import bpy
    bpy.ops.wm.read_factory_settings(use_empty=True)

def activate(ob):
    import bpy
    for o in bpy.context.selected_objects: o.select_set(False)
    bpy.context.view_layer.objects.active=ob; ob.select_set(True)

def subsurf(m,levels=1,uv_smooth='PRESERVE_BOUNDARIES'):
    import bpy
    ob=to_bpy(m); activate(ob)
    d=ob.modifiers.new('s','SUBSURF'); d.levels=levels; d.render_levels=levels; d.uv_smooth=uv_smooth
    bpy.ops.object.modifier_apply(modifier='s')
    r=from_bpy(ob,like=m); bpy.data.objects.remove(ob); return r

def quadriflow(m,faces,sym=False,boundary=True,sharp=False,seed=0):
    import bpy
    ob=to_bpy(m); activate(ob)
    bpy.ops.object.quadriflow_remesh(mode='FACES',target_faces=int(faces),use_mesh_symmetry=sym,use_preserve_boundary=boundary,use_preserve_sharp=sharp,seed=seed)
    r=from_bpy(ob,like=m); bpy.data.objects.remove(ob); return r

def voxel_sdf_mesh(sdf,lo,hi,h):
    """marching cubes of a vectorised sdf(P)->d on a grid"""
    from skimage.measure import marching_cubes
    ax=[np.arange(lo[i],hi[i]+h,h) for i in range(3)]
    X,Y,Z=np.meshgrid(*ax,indexing='ij'); P=np.stack([X,Y,Z],-1).reshape(-1,3)
    D=np.concatenate([sdf(P[i:i+400000]) for i in range(0,len(P),400000)]).reshape(X.shape)
    v,f,_,_=marching_cubes(D,0.0,spacing=(h,h,h)); v=v+np.array(lo)
    m=Mesh('sdf',v,np.c_[f,np.full(len(f),-1)]); return fix_orient(m)

# ---------- sdf ops ----------
def smin(a,b,k):
    h=np.clip(0.5+0.5*(b-a)/k,0,1); return b*(1-h)+a*h-k*h*(1-h)
def smax(a,b,k): return -smin(-a,-b,k)
def sd_capsule(P,a,b,r1,r2):
    a=np.asarray(a,float);b=np.asarray(b,float);ba=b-a; t=np.clip(((P-a)@ba)/(ba@ba),0,1)
    return np.linalg.norm(P-a-t[:,None]*ba,axis=1)-(r1+(r2-r1)*t)
def sd_ellipsoid(P,c,r,R=None):
    q=P-np.asarray(c,float)
    if R is not None: q=q@np.asarray(R)  # columns = local axes
    r=np.asarray(r,float); k0=np.linalg.norm(q/r,axis=1); k1=np.linalg.norm(q/(r*r),axis=1)
    return k0*(k0-1)/np.maximum(k1,1e-9)
def sd_box(P,c,h,R=None,rad=0.):
    q=P-np.asarray(c,float)
    if R is not None: q=q@np.asarray(R)
    d=np.abs(q)-(np.asarray(h,float)-rad)
    return np.linalg.norm(np.maximum(d,0),axis=1)+np.minimum(d.max(1),0)-rad
def rot(axis,deg):
    a=norm(np.asarray(axis,float)); t=np.radians(deg); K=np.array([[0,-a[2],a[1]],[a[2],0,-a[0]],[-a[1],a[0],0]])
    return np.eye(3)+np.sin(t)*K+(1-np.cos(t))*K@K
