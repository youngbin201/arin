"""Red randoseru: body, curved flap, piping, straps, handle, buckles, hook, crime-prevention buzzer charm."""
import bpy, pickle
from core import *
import outfit as of
PF=-46.0      # plane of the back plate
def box(x0,x1,f0,f1,z0,z1,r=2.,seg=2,name='Bag',mat='red'):
    import bmesh
    bm=bmesh.new(); bmesh.ops.create_cube(bm,size=1.0); 
    for v in bm.verts: v.co.x=x0+(v.co.x+.5)*(x1-x0); v.co.y=f0+(v.co.y+.5)*(f1-f0); v.co.z=z0+(v.co.z+.5)*(z1-z0)
    bmesh.ops.bevel(bm,geom=bm.edges[:]+bm.verts[:],offset=r,segments=seg,profile=.5,affect='EDGES'); bm.verts.index_update()
    V=np.array([v.co[:] for v in bm.verts]); F=[]
    for f in bm.faces:
        i=[v.index for v in f.verts]
        if len(i)==3: F.append(i+[-1])
        elif len(i)==4: F.append(i)
        else: F+=[[i[0],i[k],i[k+1],-1] for k in range(1,len(i)-1)]
    bm.free(); m=Mesh(name,V,np.array(F),mat=mat); m.smooth_angle=42; fix_orient(m); boxuv(m); return m
def boxuv(m):
    """planar projection per dominant axis, in T units; island id = axis/sign"""
    P=m.V[np.where(m.F>=0,m.F,m.F[:,[0]])]; n=np.cross(P[:,2]-P[:,0],np.where((m.F[:,3]>=0)[:,None],P[:,3]-P[:,1],P[:,2]-P[:,1])); ax=np.argmax(np.abs(n),1); sg=np.sign(n[np.arange(len(n)),ax]); U=np.zeros((len(m.F),4,2))
    for a,(i,j) in enumerate(((1,2),(0,2),(0,1))): k=ax==a; U[k]=P[k][:,:,[i,j]]
    m.UV=U; m.tag['isl']=(ax*2+(sg>0)).astype(int); m.size=None
def mark(m,**k): m.tag.update(k); return m
FLAP=np.array([(PF+2.5,473),(PF+1.2,480),(PF-5,486.5),(PF-15,490.5),(PF-28,491),(PF-41,484.5),(PF-51.5,470),(PF-59,448),(PF-63.5,420),(PF-64.5,392),(PF-62.5,366),(PF-58.5,346.5)],float)
HWX=54.5
def flap():
    C=catmull(FLAP,44); T=tangents(np.c_[np.zeros(len(C)),C]); N=np.stack([np.zeros(len(C)),-T[:,2],T[:,1]],1); N=-N if N[20][1]>0 else N   # outward (away from the back)
    s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(C,axis=0),axis=1))]; L=s[-1]; r=9.0
    xs=np.array([-1,-.985,-.95,-.88,-.78,-.6,-.35,-.12,.12,.35,.6,.78,.88,.95,.985,1.])
    def half(q): d=np.clip((q-(L-r))/r,0,1); return HWX-r*(1-np.sqrt(np.clip(1-d*d,0,1)))
    def layer(off,shr):
        G=np.zeros((len(C),len(xs),3))
        for j in range(len(C)):
            w=half(s[j])-shr; b=1.3*(1-xs**2)*smooth(0,30,s[j]); G[j]=np.stack([xs*w,C[j,0]+N[j,1]*(off+b),C[j,1]+N[j,2]*(off+b)],1)
        return G
    A=layer(1.6,0.0); B=layer(-1.6,.6); uv=np.stack([np.broadcast_to(xs*HWX,(len(C),len(xs))),np.broadcast_to(s[:,None],(len(C),len(xs)))],-1)
    a=grid(A,uv=uv); n=corner_normals(a)[len(a.F)//2].mean(0)
    if n[1]>0: a.flip()
    b=grid(B,uv=uv); n=corner_normals(b)[len(b.F)//2].mean(0)
    if n[1]<0: b.flip()
    a.name='Bag_Flap'; a.mat='red'; a.size=None; a.tag.update(kind='flap',L=L); a.UV=a.UV; b.name='Bag_FlapLining'; b.mat='lining'; b.size=None; b.tag.update(kind='plain')
    # piping round the three free edges
    e=[]; 
    for j in range(len(C)): e.append((-half(s[j]),*(C[j]+0)))
    e2=[(half(s[j]),*C[j]) for j in range(len(C))]; bot=[(x*half(L),*C[-1]) for x in np.linspace(-1,1,12)[1:-1]]; path=resample(np.array(e+bot+e2[::-1]),96); p=tube(path,2.05,7,up=(1,0,0)); fix_orient(p); p.name='Bag_Piping'; p.mat='red2'; p.size=None; p.UV=p.UV*[13,300]; p.tag['kind']='plain'
    return [a,b,p],C,N,s,L
def surf_flap(C,N,s,x,q,off):
    f=np.interp(q,s,C[:,0]); z=np.interp(q,s,C[:,1]); n=np.array([0,np.interp(q,s,N[:,1]),np.interp(q,s,N[:,2])]); b=1.3*(1-(x/HWX)**2); return np.array([x,f,z])+n*(1.6+b+off),n
def dome(c,n,r,h,name='Bag_Stud',mat='metal',k=14):
    n=norm(n); e1=norm(np.cross(n,[1.,0,.1])); e2=np.cross(n,e1); a=np.arange(k)/k*2*np.pi; prof=[(1.12,-.35),(1.12,.12),(1.0,.3),(.86,.55),(.62,.85),(.32,.98)]; G=np.array([c+(np.cos(a)[:,None]*e1+np.sin(a)[:,None]*e2)*r*p+n*h*q for p,q in prof]); m=grid(G,closed_u=True,cap1=c+n*h); 
    if corner_normals(m)[m.F[:,3]<0].mean((0,1))@n<0: m.flip()
    m.name=name; m.mat=mat; m.smooth_angle=60; m.size=None; m.UV=m.UV*[r*6,r*2]; m.tag['kind']='plain'; return m
def ribbon(P,up,W,th,name,mat,n=None,bevel=.35,closed=False,crown=0.0):
    """leather strap: rounded rectangular section swept along P. UV u across (T), v along (T)"""
    n=n or len(P); C=resample(np.asarray(P,float),n) if not closed else np.asarray(P,float); u=np.linspace(0,1,len(C)); W=np.interp(u,np.linspace(0,1,len(np.atleast_1d(W))),np.atleast_1d(W)); T,N,B=frames(C,up if np.ndim(up)==1 else np.stack([np.interp(u,np.linspace(0,1,len(up)),np.asarray(up)[:,k]) for k in range(3)],1),closed)
    b=bevel; S=[]; base=np.array([(-1,-1),(-.5,-1),(.5,-1),(1,-1),(1,1),(.55,1),(0,1),(-.55,1),(-1,1)],float)
    for w in W: q=base*[w/2,th/2]; q[4:9,1]+=crown*(1-(q[4:9,0]/(w/2))**2); S.append(q)
    S=np.array(S); m=sweep(C,N,B,S,closed_path=closed,cap=not closed); fix_orient(m); L=np.r_[0,np.cumsum(np.linalg.norm(np.diff(C,axis=0),axis=1))]; k=base.shape[0]
    per=np.r_[0,np.cumsum(np.linalg.norm(np.diff(np.vstack([S[len(S)//2],S[len(S)//2][:1]]),axis=0),axis=1))]
    U=grid(np.zeros((len(C),k,3)),closed_u=True,closed_v=closed,cap0=None if closed else np.zeros(3),cap1=None if closed else np.zeros(3)).UV; uu=np.interp(U[...,0]*k,np.arange(k+1),per); vv=U[...,1]*L[-1]; 
    m2=np.stack([uu,vv],-1); 
    # keep the winding of UVs in step with fix_orient
    ref=sweep(C,N,B,S,closed_path=closed,cap=not closed); 
    if not np.array_equal(ref.F,m.F): q=m2.copy(); isq=ref.F[:,3]>=0; q[isq]=m2[isq][:,::-1]; q[~isq,:3]=m2[~isq,:3][:,::-1]; m2=q
    m.UV=m2; m.name=name; m.mat=mat; m.smooth_angle=48; m.size=None; m.tag.update(kind='strap',W=W.max(),L=L[-1],per=per,path=C,T=T,N=N,B=B); return m
def on_cardigan(P,off):
    P=np.array(P,float); 
    for _ in range(14): g=of.grad(of.card_sdf,P); v=of.card_sdf(P)-off; P=P-g*(np.clip(v,-4,4)/np.maximum((g*g).sum(1),.05))[:,None]
    return P
def strap():
    mid=np.array([(31,-22,499),(37,-6,499),(43,12,492),(48,26,476),(51.5,33,456),(54,36,436),(57.5,34,414),(62,26,394),(66,12,379),(67.5,-4,369),(65,-20,361)],float); M=on_cardigan(catmull(mid,60),2.0)
    # relax so the band stays taut
    for _ in range(12): M[1:-1]=.5*M[1:-1]+.25*(M[:-2]+M[2:]); M=on_cardigan(M,2.0)
    full=np.vstack([[(23,PF+1.5,474),(24.5,PF+3.0,484),(27,PF+11,493.5)],M,[(58.5,-36,354.5),(50.5,PF+1.5,349.5),(46,PF-3,347)]]); C=catmull(full[np.r_[0:3,3:len(full)-3:4,len(full)-3:len(full)]],110)
    g=of.grad(of.card_sdf,C); up=norm(g); up[:6]=norm(np.linspace(0,1,6)[:,None]*up[6]+np.linspace(1,0,6)[:,None]*np.array([0.1,.6,.8])); 
    for _ in range(10): up[1:-1]=norm(up[:-2]+up[1:-1]*2+up[2:])
    q=np.linspace(0,1,110); W=np.interp(q,[0,.06,.16,.30,.46,.58,.64,.74,1],[17,18.5,19.5,18.6,16.4,14.0,11.6,10.6,10.6]); k=int(.63*110)
    a=ribbon(C[:k+1],up[:k+1],W[:k+1],3.0,'Bag_Strap_L','red',k+1,crown=.45); lo=ribbon(C[k-3:]-up[k-3:]*.4,up[k-3:],10.4,2.0,'Bag_StrapLow_L','red',36); out=[mark(a,kind='strap',stitch=True),mark(lo,kind='strap',stitch=True,holes=True)]
    # buckle: rounded rectangular frame + prong, leather keeper
    c=C[k]; T,N,B=frames(C,up); t,n_,b=T[k],N[k],B[k]; fr=[]; w,h=7.6,4.6
    for sx,sy in ((1,-1),(1,1),(-1,1),(-1,-1)): fr.append(c+n_*2.6+b*w*sx+t*h*sy)
    fr=resample(np.array(fr+[fr[0]]),29)[:-1]; fr=np.array([.25*fr[i-1]+.5*fr[i]+.25*fr[(i+1)%28] for i in range(28)]); bk=tube(fr,1.0,6,up=n_,closed=True); fix_orient(bk); pr=tube(np.array([c+n_*3.0-t*h,c+n_*4.3,c+n_*3.0+t*h]),.75,6,up=n_); fix_orient(pr); B_=join([bk,pr],'Bag_Buckle_L'); B_.mat='metal'; B_.size=None; B_.tag['kind']='plain'; B_.UV=B_.UV*[6,20]; out.append(B_)
    for j in (k+9,k+17):
        c=C[j]; t,n_,b=T[j],N[j],B[j]; lp=[c+n_*2.0+b*6.2,c+n_*2.3,c+n_*2.0-b*6.2,c-b*6.6-n_*.3,c-n_*1.8-b*5.4,c-n_*1.8+b*5.4,c+b*6.6-n_*.3]; P=catmull(np.array(lp),20,True); r=ribbon(P,norm(P-c),3.2,.9,'Bag_Keeper_L','red2',closed=True); r.tag['kind']='plain'; out.append(r)
    # ring holder with rivet high on the strap
    j=int(.345*110); c=C[j]; t,n_,b=T[j],N[j],B[j]; tab=ribbon(np.array([c+n_*2.3-t*6.5,c+n_*2.9-t*3,c+n_*2.9+t*2,c+n_*3.1+t*5.5]),n_,[6.4,7.0,6.4,5.6],1.3,'Bag_RingTab_L','red2',9); tab.tag['kind']='plain'; out.append(tab); out.append(dome(c+n_*3.5-t*3.2,n_,1.9,1.1,'Bag_Rivet_L'))
    a_=np.arange(18)/18*2*np.pi; rc=c+n_*3.4+t*7.4; R=rc+(np.cos(a_)[:,None]*b*3.3+np.sin(a_)[:,None]*t*3.0); rg=tube(R,.72,6,up=n_,closed=True); fix_orient(rg); rg.name='Bag_Ring_L'; rg.mat='metal'; rg.size=None; rg.UV=rg.UV*[4,18]; rg.tag['kind']='plain'; out.append(rg)
    return out,(rc+t*2.6,t,n_,b,C,T,N,B)
def charm(anchor):
    """snap hook + yellow personal alarm + pull cord, hanging in front of the left strap"""
    p,t,n,b,C,T,N,B=anchor; out=[]; d=norm(np.array([0.10,0.04,-1.])); 
    def lay(q,off=0.): 
        j=np.argmin(np.linalg.norm(C-q,axis=1)); return q
    base=np.array(p); 
    # follow the strap downwards, just proud of it
    j0=int(np.argmin(np.linalg.norm(C-base,axis=1))); L=np.r_[0,np.cumsum(np.linalg.norm(np.diff(C,axis=0),axis=1))]; at=lambda dist,off: np.array([np.interp(L[j0]+dist,L,C[:,k]) for k in range(3)])+norm(np.array([np.interp(L[j0]+dist,L,N[:,k]) for k in range(3)]))*off
    hk=[at(-1.5,3.4),at(1.5,4.4)+b*2.0,at(5.5,4.4)+b*2.3,at(8.5,4.2)+b*.7,at(9.6,4.2),at(8.5,4.2)-b*.7,at(5.5,4.4)-b*2.2,at(1.5,4.4)-b*1.8]; h=tube(catmull(np.array(hk),26,True),.7,6,up=n,closed=True); fix_orient(h); sw=tube(np.array([at(9.4,4.2),at(11,4.2),at(12.4,4.2),at(13.6,4.1),at(15,4.0)]),np.array([.8,1.5,1.0,1.4,.6]),8,up=n); fix_orient(sw); H=join([h,sw],'Charm_Hook'); H.mat='metal'; H.size=None; H.UV=H.UV*[5,30]; H.tag['kind']='plain'; out.append(H)
    c=at(23.2,4.9); tt=norm(at(26,4.9)-at(20,4.9)); nn=norm(at(23.2,8)-at(23.2,0)); bb=np.cross(tt,nn); nu,nv=22,11; a=np.arange(nu)/nu*2*np.pi; ph=np.linspace(0,np.pi,nv)[1:-1]
    G=np.array([c+tt*(-np.cos(q))*8.6+ (np.cos(a)[:,None]*bb*6.4+np.sin(a)[:,None]*nn*3.1)*np.sin(q)**.72 for q in ph]); m=grid(G,closed_u=True,cap0=c-tt*8.6,cap1=c+tt*8.6); fix_orient(m); m.name='Charm_Alarm'; m.mat='alarm'; m.size=None; m.UV=m.UV*[34,26]; m.tag.update(kind='alarm',c=c,t=tt,n=nn,b=bb); out.append(m)
    out.append(dome(c-tt*1.6+nn*2.9,nn,2.3,1.0,'Charm_Button','alarm2'))
    cd=tube(np.array([at(31.5,4.6),at(34,4.3),at(37,4.0)]),.45,5,up=n); fix_orient(cd); cd.name='Charm_Cord'; cd.mat='metal'; cd.size=None; cd.UV=cd.UV*[3,6]; cd.tag['kind']='plain'; out.append(cd)
    ta=tube(np.array([at(36.6,4.0),at(39,3.9)+b*.2,at(43,3.8)+b*.4,at(47,3.6)-b*.3,at(49,3.5)-b*.7]),np.array([.9,1.25,1.35,1.5,.6]),7,up=n); fix_orient(ta); ta.name='Charm_Tassel'; ta.mat='alarm2'; ta.size=None; ta.UV=ta.UV*[8,12]; ta.tag['kind']='plain'; out.append(ta); return out
def build():
    out=[]; (fl,C,N,s,L)=flap(); out+=fl
    out.append(mark(box(-49.5,49.5,PF-46,PF,349,474,3.0,2,'Bag_Body','red'),kind='body')); out.append(mark(box(-46.5,46.5,PF-55,PF-45,351,444,3.0,2,'Bag_Pocket','red2'),kind='pocket'))
    # body roof following the flap curve so the side view closes
    rf=np.array([(PF-1,472),(PF-6,478.5),(PF-16,483),(PF-28,482),(PF-38,476),(PF-45,466)]); R=catmull(rf,14); xs=np.linspace(-48.5,48.5,3); up=np.array([[(x,*r) for x in xs] for r in R]); lo=up.copy(); lo[...,2]=462; ring=np.concatenate([up,lo[:,::-1]],1); m=grid(ring,closed_u=True,cap0=ring[0].mean(0),cap1=ring[-1].mean(0)); fix_orient(m); m.name='Bag_Roof'; m.mat='red'; m.smooth_angle=40; boxuv(m); m.tag['kind']='body'; out.append(m)
    out.append(mark(box(-46,46,PF-.5,PF+4.2,356,470,2.0,2,'Bag_BackPad','lining'),kind='pad'))
    for sx in (1,-1):
        q=L-13.0; p,n=surf_flap(C,N,s,30.*sx,q,-.2); out.append(dome(p,n,3.3,1.9,'Bag_Stud'))
    # leather tongue and lock under the bag
    tg=np.array([(0,*C[-1]),(0,PF-55,342.6),(0,PF-46,343.2),(0,PF-38,344.5)]); tg[0,1]-=1; m=ribbon(catmull(tg,12),np.array([0,-.6,-1.]),[26,25,23,21],1.8,'Bag_Tongue','red2'); m.tag['kind']='plain'; out.append(m); out.append(mark(box(-9,9,PF-39,PF-27,342.4,349.5,1.4,2,'Bag_Lock','metal'),kind='plain'))
    # handle
    H=np.array([(-20,PF+1.5,474),(-19.4,PF+3.6,484),(-15,PF+6.5,492.5),(-6.5,PF+8,497),(6.5,PF+8,497),(15,PF+6.5,492.5),(19.4,PF+3.6,484),(20,PF+1.5,474)],float); m=ribbon(catmull(H,26),norm(catmull(H,26)-np.array([0,PF+4,468])),[6.2,6.0,5.4,5.4,6.0,6.2],2.6,'Bag_Handle','red',crown=.5); m.tag['kind']='plain'; out.append(m)
    st,an=strap(); out+=st+[m.mirrored(m.name[:-1]+'R') for m in st]; out+=charm(an)
    # side fittings
    side=[]
    P=np.array([(50.4,PF-56,438),(50.9,PF-40,438),(50.9,PF-20,438),(50.4,PF-2,438)],float); m=ribbon(P,np.array([1.,0,0]),7.4,1.6,'Bag_SideBelt_L','red2',10); m.tag['kind']='plain'; side.append(m)
    side+= [dome(np.array([51.6,PF-37,438]),np.array([1.,0,0]),2.0,1.1,'Bag_Rivet2_L'),dome(np.array([51.6,PF-9,438]),np.array([1.,0,0]),2.0,1.1,'Bag_Rivet2_L')]
    lp=ribbon(np.array([(52.0,PF-37,441),(52.9,PF-37,434),(52.6,PF-37,428.5),(51.0,PF-37,427)],float),np.array([1.,0,0]),6.4,1.2,'Bag_HookTab_L','red2',7); lp.tag['kind']='plain'; side.append(lp)
    hk=catmull(np.array([(52.6,PF-37,430),(52.9,PF-34.4,426),(52.9,PF-32.8,420),(52.8,PF-34.4,415),(52.8,PF-37,413.4),(52.8,PF-39.6,415),(52.9,PF-41.2,420),(52.9,PF-39.6,426)],float),24,True); h=tube(hk,.95,6,up=(1,0,0),closed=True); fix_orient(h); h.name='Bag_Hook_L'; h.mat='metal'; h.size=None; h.UV=h.UV*[6,34]; h.tag['kind']='plain'; side.append(h)
    out+=side+[m.mirrored(m.name[:-1]+'R') for m in side]; return out
BM={'red':dict(color=0xb12b35,shade=[.70,.58,.62],soft=.10,spec=.16,specPow=22,specColor=0xffb8b0,line=0x3a1014),'red2':dict(color=0xa3252f,shade=[.70,.58,.62],spec=.12,specPow=22,specColor=0xffb8b0,line=0x3a1014),'lining':dict(color=0xe9ddc9,shade=[.82,.78,.76],line=0x3a2a20),'metal':dict(color=0xb9c0c8,shade=[.62,.64,.70],spec=.5,specPow=30,line=0x2a2a30),'alarm':dict(color=0xf0d060,shade=[.84,.70,.5],spec=.2,line=0x4d3a14),'alarm2':dict(color=0xf6e08a,shade=[.84,.70,.5],line=0x4d3a14)}
OM={'skin':dict(color=0xfbdccb,shade=[.93,.76,.73],soft=.12,th=.0,line=0x5a2f2a),'sock':dict(color=0xece8e4,shade=[.86,.83,.82],line=0x4a4040),'shoe':dict(color=0xf6f3ef,shade=[.86,.83,.82],line=0x4a4040),'sole':dict(color=0xefebe6,shade=[.84,.81,.80],line=0x4a4040),'lace':dict(color=0xfbf9f6,shade=[.86,.83,.82],line=0x4a4040),'shorts':dict(color=0xf3dfae,shade=[.85,.78,.7]),
     'dress':dict(color=0xfbe2a0,shade=[.86,.76,.62],soft=.12,line=0x5d4624),'cardigan':dict(color=0xf3f0ec,shade=[.85,.82,.81],soft=.12,line=0x4a4040),'rib':dict(color=0xefece8,shade=[.85,.82,.81],line=0x4a4040),'button':dict(color=0xf2efec,shade=[.8,.78,.78],line=0x4a4040)}
HM={'hair':dict(color=0x26252c,shade=[.55,.55,.62],soft=.10,th=.05,line=0x0c0b0e),'pom':dict(color=0xf0c55a,shade=[.84,.66,.50],line=0x6b4a1c),'clip':dict(color=0xf6dc52,shade=[.85,.72,.5],line=0x6b4a1c)}
if __name__=='__main__':
    ms=build(); pickle.dump(ms,open(OUT+'/bag.pkl','wb')); print('bag tris',sum(m.ntri() for m in ms)); print(sorted({(m.name,m.ntri()) for m in ms}))
