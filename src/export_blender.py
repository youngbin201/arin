"""Build the Blender scene: joined objects, shape keys, armature, weights; export GLB/FBX; save a toon-ready .blend"""
import bpy, sys, os, pickle, math, shutil
from mathutils import Vector, Matrix
from core import *
import facerig, facemesh as fm, face2d as fd
from facerig import FaceRig
import rig
from assemble import HEAD0, HS_
NAME='RandoseruGirl'; SC=0.002
TEXDIR=f'{OUT}/textures'; os.makedirs(TEXDIR,exist_ok=True)
OBJ=[('Face',lambda n:n.startswith(('Face_','Eye_','Brow_'))),('Body',lambda n:n.startswith('Body_')),('Hair',lambda n:n.startswith('Hair_')),('HairAccessory',lambda n:n.startswith('Acc_')),('Dress',lambda n:n.startswith('Dress')),('Cardigan',lambda n:n.startswith('Cardigan')),('Footwear',lambda n:n.startswith(('Sock','Shoe'))),('Randoseru',lambda n:n.startswith(('Bag_','Charm_')))]
KEYS=['Mouth_SmileOpen','Mouth_Smile','Mouth_Sad','Mouth_Pout','Mouth_Cat','Mouth_A','Mouth_I','Mouth_U','Mouth_E','Mouth_O','Cheek_Puff','Blink','Blink_L','Blink_R','Eye_Smile','Eye_Smile_L','Eye_Smile_R','Eye_Gentle','Eye_Half','Eye_Wide','Iris_Small','Brow_Up','Brow_Down','Brow_Angry','Brow_Sad']
def tob(P): P=np.asarray(P,float); return np.stack([P[...,0],-P[...,1],P[...,2]],-1)*SC
def face_normals(m,ref):
    """calm, slightly forward-facing normals for the face so cel shading stays clean in every expression"""
    from scipy.ndimage import gaussian_filter
    n=vertex_normals(m); x,f,z=ref[:,0],ref[:,1],ref[:,2]; hs=np.arange(0,45,.5); zs=np.arange(-46,56,.5); X,Z=np.meshgrid(hs,zs,indexing='ij'); H=fm.front_f(X,Z); H=np.concatenate([H[1:][::-1],H]); H=gaussian_filter(H,5.0); gx=np.gradient(H,.5,axis=0); gz=np.gradient(H,.5,axis=1); from scipy.interpolate import RegularGridInterpolator as RI; ax=np.r_[-hs[1:][::-1],hs]; p=np.stack([np.clip(x,-44,44),np.clip(z,-45.5,55)],1); q=norm(np.stack([-RI((ax,zs),gx)(p),np.ones(len(p)),-RI((ax,zs),gz)(p)],1))
    q=norm(q*[.80,1,.62]+[0,.0,.05]); w=(smooth(10,27,f)*smooth(-45.5,-40,z)*(1-smooth(40,52,z))*smooth(-.05,.30,n[:,1]))[:,None]; return norm(n*(1-w)+q*w)
def outline_weight(m):
    if m.ow is not None: return m.ow
    w=np.full(len(m.V),1.0 if m.outline>0 else 0.0)
    if m.name.startswith(('Bag_Strap','Bag_RingTab')):      # 9 points per section, the first four face the cloth
        n=len(m.V)//9*9; w[:n][np.arange(n)%9<4]=0; w[n:]=0
    if 'Ear' in m.name: return w*smooth(4.6,2.2,m.tag['earlocal'][:,0])           # no line where the ear grows out of the cheek
    if m.name.startswith('Bag_Keeper'): w[:]=np.where(np.arange(len(w))%9<4,0,.6)
    if m.name=='Bag_BackPad': w[:]=0
    if m.name=='Cardigan':                                  # lining: only the rim keeps a line; none inside the armpit fold
        import outfit; Q=np.c_[np.abs(m.pre[:,0]),m.pre[:,1:]]; s,q,d,r,L=outfit.arm_param(Q); j=np.maximum(np.abs(r-outfit.RAD(np.clip(s,-.4,1.3))),np.abs(outfit.torso_d(Q))); w*=1-(1-smooth(5,13,j))*smooth(470,456,Q[:,2])
        no,ni=m.tag['nouter'],m.tag['ninner']; w[m.tag['nv']:]=0; w[np.unique(m.F[no+ni:])]=1
    return w
def load():
    ms=pickle.load(open(f'{OUT}/painted.pkl','rb')); r=pickle.load(open(f'{OUT}/facerig.pkl','rb')); return ms,r
def make_images(res,jpg=False):
    im={}
    import cv2
    for g in ('Skin','Face','Hair','Cloth','Bag'):
        a=cv2.imread(f'{OUT}/T_{g}.png',cv2.IMREAD_UNCHANGED); r=min(res,a.shape[0]); 
        if r<a.shape[0]: a=cv2.resize(a,(r,r),interpolation=cv2.INTER_AREA)
        e='.jpg' if jpg and g!='Face' else '.png'; p=f'{TEXDIR}/T_{g}{e}'; cv2.imwrite(p,a,[cv2.IMWRITE_JPEG_QUALITY,92] if e=='.jpg' else []); i=bpy.data.images.load(p,check_existing=False); i.name=f'T_{g}'; im[g]=i
    return im
def principled(g,img,alpha=False):
    mt=bpy.data.materials.new(f'M_{g}'); mt.use_nodes=True; nt=mt.node_tree; b=next(n for n in nt.nodes if n.type=='BSDF_PRINCIPLED'); t=nt.nodes.new('ShaderNodeTexImage'); t.image=img; t.location=(-400,200); nt.links.new(t.outputs['Color'],b.inputs['Base Color']); b.inputs['Roughness'].default_value=.55 if g in('Hair','Bag') else .85; b.inputs['Metallic'].default_value=0; mt.use_backface_culling=g!='Cloth'
    if alpha: nt.links.new(t.outputs['Alpha'],b.inputs['Alpha']); mt.surface_render_method='BLENDED'
    return mt
def matkey(m): return 'FaceSkin' if m.name in('Face_Skin','Face_Ear_L','Face_Ear_R') else {'lash':'Lash','fringe':'Lash'}.get(m.mat,m.group)      # face: own slot, so its shadows can be switched off; the soft lash drawing needs alpha blending
def build(res=4096,jpg=False):
    bpy_reset(); sc=bpy.context.scene; sc.unit_settings.system='METRIC'; ms,r=load(); im=make_images(res,jpg); mats={g:principled(g,i) for g,i in im.items()}; mats['Lash']=principled('Lash',im['Face'],True); mats['FaceSkin']=principled('FaceSkin',im['Skin'])
    # ---------------- armature
    ad=bpy.data.armatures.new(f'{NAME}_Rig'); ao=bpy.data.objects.new(f'{NAME}_Rig',ad); sc.collection.objects.link(ao); activate(ao); bpy.ops.object.mode_set(mode='EDIT')
    import body
    Zh=tob(body.HF[:,2]*np.sign(1))/SC
    for n,(a,b,p) in rig.BONES.items():
        e=ad.edit_bones.new(n); e.head=Vector(tob(a)); e.tail=Vector(tob(b)); 
        if (e.tail-e.head).length<.002: e.tail=e.head+Vector((0,0,.01))
        if p: e.parent=ad.edit_bones[p]; e.use_connect=(e.head-ad.edit_bones[p].tail).length<1e-4 and not n.startswith(('Skirt','Bag'))
        side=1 if n.startswith('Left') else -1
        if any(k in n for k in('Index','Middle','Ring','Little')) or n.endswith('Hand'): e.align_roll(Vector((Zh[0]*side,Zh[1],Zh[2])))
        elif 'Thumb' in n: e.align_roll(Vector((Zh[0]*side*.5,-.8,Zh[2]*.5)))
        elif n.endswith(('Foot','Toes')): e.align_roll(Vector((0,0,1)))
        elif n.startswith(('Hair','Skirt')): c=e.head.copy(); c.z=0; e.align_roll(c if c.length>1e-4 else Vector((0,-1,0)))
        elif n in('Bag',) or n.endswith('Eye'): e.align_roll(Vector((0,0,1)))
        else: e.align_roll(Vector((0,-1,0)))
    bpy.ops.object.mode_set(mode='OBJECT'); ao.show_in_front=True; ad.display_type='STICK'
    for cname,fn in (('Body',lambda n: not n.startswith(('Hair','Skirt','Bag')) and not any(k in n for k in('Thumb','Index','Middle','Ring','Little'))),('Fingers',lambda n:any(k in n for k in('Thumb','Index','Middle','Ring','Little'))),('Secondary',lambda n:n.startswith(('Hair','Skirt','Bag')))):
        c=ad.collections.new(cname); [c.assign(b) for b in ad.bones if fn(b.name)]
    objs=[]; ref=r.ref_skin
    for oname,sel in OBJ:
        lst=[m for m in ms if sel(m.name)]; V=[];F=[];U=[];MI=[];o=0; groups=[]; W=[]; K={k:[] for k in KEYS}; NN=[]; cust=oname=='Face'; OWv=[]
        for m in lst: 
            if matkey(m) not in groups: groups.append(matkey(m))
        for m in lst:
            V.append(tob(m.V)); f=m.F.copy(); f[f>=0]+=o; F.append(f); U.append(m.UV); MI.append(np.full(len(f),groups.index(matkey(m)))); W.append(rig.pack(rig.weights(m,ms),len(m.V))); 
            for k in KEYS: K[k].append(tob(m.keys[k]) if k in m.keys else np.zeros((len(m.V),3)))
            n=face_normals(m,ref) if m.name=='Face_Skin' else vertex_normals(m); NN.append(np.stack([n[:,0],-n[:,1],n[:,2]],1)); OWv.append(outline_weight(m)); o+=len(m.V)
        V=np.concatenate(V);F=np.concatenate(F);U=np.concatenate(U);MI=np.concatenate(MI);NN=np.concatenate(NN); OWv=np.concatenate(OWv)
        me=bpy.data.meshes.new(oname); tri=F[:,3]<0; faces=[tuple(f[:3][::-1]) if t else tuple(f[::-1]) for f,t in zip(F.tolist(),tri)]; me.from_pydata(V.tolist(),[],faces); uv=me.uv_layers.new(name='UVMap'); flat=np.concatenate([u[:3][::-1] if t else u[::-1] for u,t in zip(U,tri)]); uv.data.foreach_set('uv',flat.astype(np.float32).ravel())
        for g in groups: me.materials.append(mats[g])
        me.polygons.foreach_set('material_index',MI.astype(np.int32)); me.polygons.foreach_set('use_smooth',np.ones(len(F),bool)); me.update()
        # hard edges where a part asked for them
        o0=0; sharp=[]
        for m in lst:
            if m.smooth_angle<170: sharp.append((o0,o0+len(m.V),m.smooth_angle))
            o0+=len(m.V)
        if sharp:
            import bmesh
            bm=bmesh.new(); bm.from_mesh(me); 
            for e in bm.edges:
                i=e.verts[0].index
                for a,b,an in sharp:
                    if a<=i<b:
                        if len(e.link_faces)==2 and e.calc_face_angle(0)>math.radians(an): e.smooth=False
                        break
            bm.to_mesh(me); bm.free()
        if cust: 
            ln=np.zeros((len(me.loops),3)); vi=np.zeros(len(me.loops),np.int32); me.loops.foreach_get('vertex_index',vi); ln=NN[vi]; me.normals_split_custom_set([tuple(n) for n in ln])
        ob=bpy.data.objects.new(oname,me); sc.collection.objects.link(ob); objs.append(ob)
        # weights
        o0=0; vg={}
        for (names,B),m in zip(W,lst):
            for j,nm in enumerate(names):
                w=B[:,j]; idx=np.where(w>0)[0]
                if not len(idx): continue
                g=vg.get(nm) or ob.vertex_groups.new(name=nm); vg[nm]=g
                q=np.round(w[idx],3)
                for val in np.unique(q): g.add((idx[q==val]+o0).tolist(),float(val),'REPLACE')
            o0+=len(m.V)
        at=me.attributes.new('_OUTLINE','FLOAT','POINT'); at.data.foreach_set('value',OWv.astype(np.float32)); go=ob.vertex_groups.new(name='OutlineWidth'); q=np.round(OWv,2); [go.add(np.where(q==v)[0].tolist(),float(v),'REPLACE') for v in np.unique(q) if v>0]
        md=ob.modifiers.new('Armature','ARMATURE'); md.object=ao; ob.parent=ao
        if cust:
            ob.shape_key_add(name='Basis',from_mix=False)
            for k in KEYS:
                D=np.concatenate(K[k]); 
                if np.abs(D).max()<1e-7: continue
                sk=ob.shape_key_add(name=k,from_mix=False); sk.data.foreach_set('co',(V+D).astype(np.float32).ravel()); sk.value=0; sk.slider_min=0; sk.slider_max=1
        print(oname,'tris',sum(len(p.vertices)-2 for p in me.polygons),'verts',len(me.vertices),'groups',groups)
    return ao,objs,mats,im
def export_glb(ao,objs,path,fmt='AUTO',quality=92):
    for o in bpy.context.selected_objects: o.select_set(False)
    ao.select_set(True); [o.select_set(True) for o in objs]; bpy.context.view_layer.objects.active=ao
    # the helper group must not be exported as a bone weight
    for o in objs:
        g=o.vertex_groups.get('OutlineWidth'); 
    bpy.ops.export_scene.gltf(filepath=path,export_format='GLB',use_selection=True,export_yup=True,export_skins=True,export_morph=True,export_morph_normal=False,export_normals=True,export_tangents=False,export_materials='EXPORT',export_image_format=fmt,export_image_quality=quality,export_jpeg_quality=quality,export_animations=False,export_apply=False,export_def_bones=False,export_all_influences=False,export_attributes=True)
if __name__=='__main__':
    res=int(sys.argv[1]) if len(sys.argv)>1 else 2048; web=sys.argv[3:4]==['JPEG']
    if web: TEXDIR=f'{OUT}/textures_web'; os.makedirs(TEXDIR,exist_ok=True)
    ao,objs,mats,im=build(res,web); p=sys.argv[2] if len(sys.argv)>2 else f'{OUT}/{NAME}.glb'; export_glb(ao,objs,p); print(os.path.getsize(p)/1e6,'MB')
