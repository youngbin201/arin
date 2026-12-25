"""Collect every part, match the concept art's proportions, compute painted occlusion, lay out UVs."""
import bpy, pickle, sys, time
from core import *
import facerig, hair, face2d as fd, facemesh as fm, body, bag, outfit
from facerig import FaceRig
from head import HEAD0
LM=np.array([(-40,-40),(0,0),(50,51.5),(84,93),(190,200.5),(259,275.5),(310,335.5),(347,369),(422,440.5),(470,482),(499,505.5),(520,523),(560,556)],float)
WZ=PchipInterpolator(LM[:,0],LM[:,1])
HS_=0.935; EYEZ=559.0
def head_tf(P): return np.stack([P[...,0]*HS_,3+(P[...,1]-3)*HS_,EYEZ+(P[...,2]-554)*HS_],-1)
def body_tf(P): Q=np.array(P,float); Q[...,2]=WZ(Q[...,2]); return Q
DH=float(WZ(body.WR[2])-body.WR[2])
def hand_tf(P): return np.asarray(P,float)+np.array([0,0,DH])
DC=float(WZ(outfit.C0[2]+6)-(outfit.C0[2]+6))
BAGUP=11.0
def bag_tf(P): return np.asarray(P,float)+np.array([0,0,BAGUP])
def strap_tf(P):
    P=np.asarray(P,float); w=smooth(-34,-47,P[...,1])[...,None]; return body_tf(P)*(1-w)+bag_tf(P)*w
def tf_for(name):
    if name=='Face_Skin': 
        def f(P): w=smooth(484,506,P[...,2])[...,None]; return body_tf(P)*(1-w)+head_tf(P)*w
        return f
    if name.startswith(('Face_','Eye_','Brow_','Hair_','Acc_')): return head_tf
    if name.startswith('Body_Hand'): return hand_tf
    if name.startswith('Cardigan_Cuff'): return lambda P: np.asarray(P,float)+np.array([0,0,DC])
    if name.startswith(('Bag_Strap','Bag_Keeper','Bag_Buckle','Bag_RingTab','Bag_Rivet_','Bag_Ring_')): return strap_tf
    if name.startswith('Bag_'): return bag_tf
    return body_tf
GROUP=lambda n: ('Face' if n.startswith(('Eye_','Brow_','Face_Mouth','Face_Tongue','Face_Teeth','Face_Fringe')) else 'Skin' if n.startswith(('Face_','Body_Leg','Body_Hand')) else 'Hair' if n.startswith('Hair_') else 'Bag' if n.startswith(('Bag_','Charm_','Acc_')) else 'Cloth')
# ------------------------------------------------------------------ UVs that need more than the build-time parameters
def face_uv(m,ref):
    """meridian/arc unwrap of head+neck+chest, dense on the face, seam at the back of the head"""
    TH,TT,DP=fm.TH,fm.TT,fm.DP; Q=ref.copy(); Q[:,0]=np.abs(Q[:,0]); from scipy.spatial import cKDTree
    tr=cKDTree(DP.reshape(-1,3)); _,k=tr.query(Q); j,i=np.unravel_index(k,DP.shape[:2]); i0=np.clip(i,1,len(TH)-2); j0=np.clip(j,1,len(TT)-2)
    ju=(DP[j0,i0+1]-DP[j0,i0-1])/2; jv=(DP[j0+1,i0]-DP[j0-1,i0])/2; e=Q-DP[j0,i0]; a=(ju*ju).sum(1);b=(ju*jv).sum(1);c=(jv*jv).sum(1);p=(e*ju).sum(1);q=(e*jv).sum(1); det=np.maximum(a*c-b*b,1e-9); du=np.clip((c*p-b*q)/det,-1.5,1.5); dv=np.clip((a*q-b*p)/det,-1.5,1.5)
    th=np.interp(i0+du,np.arange(len(TH)),TH); t=np.interp(j0+dv,np.arange(len(TT)),TT)
    dth=np.linspace(0,np.pi,500); dens=np.interp(np.degrees(dth),[0,95,115,180],[1,1,.32,.22])*np.interp(np.degrees(dth),[0,30,60,90,180],[48,46,42,38,38]); gu=np.r_[0,np.cumsum((dens[1:]+dens[:-1])/2*np.diff(dth))]
    zt=DP[:,0,2]; tz=np.interp(np.arange(len(TT)),np.arange(len(TT)),TT); d2=np.interp(tz,[0,18,45,62,fm.TCUT-4,fm.TCUT+14,TT[-1]],[.18,.20,.45,1.0,1.0,.72,.55]); gv=np.r_[0,np.cumsum((d2[1:]+d2[:-1])/2*np.diff(tz))]
    U=np.interp(th,dth,gu); W=np.interp(t,tz,gv); cen=m.V[m.F].mean(1)[:,0]; s=np.where(cen>=0,1.,-1.)[:,None]; uv=np.stack([U[m.F]*s,W[m.F]],-1); m.UV=uv; m.size=None; m.tag['isl']=np.zeros(len(m.F),int); m.tag['wall']=m.tag['part']==1; m.tag['param']=(gu,np.degrees(dth),gv,tz); return m
def smart_uv(m,angle=66):
    ob=to_bpy(m); activate(ob); bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.select_all(action='SELECT'); bpy.ops.uv.smart_project(angle_limit=np.radians(angle),island_margin=0.02,area_weight=0.6); bpy.ops.object.mode_set(mode='OBJECT'); r=from_bpy(ob,like=m); bpy.data.objects.remove(ob)
    A=np.linalg.norm(np.cross(m.V[m.F[:,1]]-m.V[m.F[:,0]],m.V[m.F[:,2]]-m.V[m.F[:,0]]),axis=1).sum(); r.size=(np.sqrt(A)*1.18,)*2; return r
def collect():
    r=pickle.load(open(OUT+'/facerig.pkl','rb')); ms=[]
    for n,p in r.parts.items():
        q=p.copy(); q.pre=(r.ref_skin if n=='Face_Skin' else p.V)+HEAD0
        if n=='Face_Skin': face_uv(q,r.ref_skin)
        q.keys={k:d[n]*HS_ for k,d in r.shapes.items() if n in d}; q.V=q.V+HEAD0; q.outline=1.0 if n in('Face_Skin','Face_Ear_L','Face_Ear_R') else 0; ms.append(q)
    for lst in (hair.build(),pickle.load(open(OUT+'/body.pkl','rb')),pickle.load(open(OUT+'/outfit.pkl','rb')),pickle.load(open(OUT+'/bag.pkl','rb'))):
        for m in lst: m.pre=m.V.copy(); m.keys={}; ms.append(m)
    # unwrap the hand once and mirror it
    hl=[m for m in ms if m.name=='Body_Hand_L'][0]; loc=hl.tag['local']; h2=smart_uv(hl); h2.pre=h2.V.copy(); h2.keys={}; h2.tag['local']=loc; h2.name='Body_Hand_L'; hr=h2.mirrored('Body_Hand_R'); hr.pre=hr.V.copy(); hr.keys={}; sh=[m for m in ms if m.name=='Body_Shorts'][0]; s2=smart_uv(sh); s2.pre=s2.V.copy(); s2.keys={}
    ms=[m for m in ms if m.name not in('Body_Hand_L','Body_Hand_R','Body_Shorts')]+[h2,hr,s2]
    # default UV sizes for swept hair
    for m in ms:
        if m.name.startswith('Hair_') and m.size is None and 'ulen' in m.tag: m.size=(max(2.6*m.tag['wid'],2.0),m.tag['ulen'])
        if m.name=='Hair_Under': m.size=(60,14)
        if m.name=='Hair_Cap': m.size=m.tag['size']
        if m.name.startswith('Acc_Pom'):
            d=norm(m.V-m.V.mean(0)); f=m.F[:,:3]; u=np.arctan2(d[:,0],d[:,1])/(2*np.pi); uu=u[f]; c=uu[:,:1]; uu=c+(uu-c+.5)%1-.5; m.UV[:,:3,0]=uu; m.UV[:,:3,1]=(np.arcsin(np.clip(d[:,2],-1,1))/np.pi+.5)[f]; m.size=(58,30)
        if m.name=='Acc_HairTie': m.size=(13,40)
        if m.name=='Acc_HairClip': m.size=(6,50)
        m.V=tf_for(m.name)(m.V)
        m.group=GROUP(m.name)
    # duplicate names (several locks share one) get numbers
    cnt={}
    for m in ms:
        if sum(1 for q in ms if q.name==m.name)>1: cnt[m.name]=cnt.get(m.name,0)+1; m.uid=f'{m.name}_{cnt[m.name]:02d}'
        else: m.uid=m.name
    return ms,r
def occlusion(ms,rays=22,maxd=26.0):
    from mathutils.bvhtree import BVHTree
    def tree(skip):
        V=[];F=[];o=0
        for m in ms:
            if m.name.startswith(skip): continue
            V.append(m.V);F.append(np.where(m.tris()>=0,m.tris(),0)+o);o+=len(m.V)
        return BVHTree.FromPolygons(np.concatenate(V).tolist(),np.concatenate(F).tolist())
    base=('Eye_','Brow_','Face_M','Face_T','Face_Fr','Hair_Stray','Charm_'); worn,bare=tree(base),tree(base+('Bag_',))     # the bag can be taken off, so it leaves no painted shade on the clothes
    g=np.random.default_rng(1); k=np.arange(rays)+.5; ph=np.pi*(1+5**.5)*k; r=np.sqrt(k/rays); D=np.stack([r*np.cos(ph),r*np.sin(ph),np.sqrt(1-r*r)],1)
    for m in ms:
        md=9.0 if m.name.startswith('Shoe') else 11.0 if m.name.startswith('Sock') else maxd
        n=vertex_normals(m); a=np.where(np.abs(n[:,2:3])<.9,[[0,0,1.]],[[1.,0,0]]); t=norm(np.cross(n,a)); b=np.cross(n,t); O=m.V+n*0.55; occ=np.zeros(len(m.V))
        if m.group=='Face': m.ao=occ; continue
        bvh=worn if m.name.startswith('Bag_') else bare
        for i in range(len(m.V)):
            R=D[:,:1]*t[i]+D[:,1:2]*b[i]+D[:,2:]*n[i]; s=0.
            for d in R:
                h=bvh.ray_cast(O[i],d,md)
                if h[0] is not None: s+=1-(h[3]/md)
            occ[i]=s/rays
        m.ao=occ
if __name__=='__main__':
    t=time.time(); ms,r=collect(); print('parts',len(ms),'tris',sum(m.ntri() for m in ms),round(time.time()-t,1)); 
    occlusion(ms); print('ao',round(time.time()-t,1))
    pickle.dump(ms,open(OUT+'/parts.pkl','wb'))
