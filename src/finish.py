"""완성 모델 내보내기: GLB, FBX(텍스처 포함), 툰 재질과 외곽선이 세팅된 blend"""
import bpy, sys, os, shutil, math
from mathutils import Vector, Matrix
import export_blender as X
from core import activate
from paths import EXPORT, TEXTURES
LOOK={'M_FaceSkin':dict(unlit=True,line='#5a2f2a'),'M_Skin':dict(shade=(.95,.82,.79),soft=.14,th=.06,line='#5a2f2a'),'M_Face':dict(unlit=True),'M_Lash':dict(unlit=True,alpha=True),'M_Hair':dict(shade=(.66,.66,.74),soft=.10,th=.02,line='#0c0b0e'),
 'M_Cloth':dict(shade=(.89,.84,.79),soft=.10,th=.16,line='#4a3a2c'),'M_Bag':dict(shade=(.74,.62,.62),soft=.10,th=.04,line='#3a1014')}
def lin(h): h=h.lstrip('#'); c=[int(h[i:i+2],16)/255 for i in (0,2,4)]; return tuple(((v+.055)/1.055)**2.4 if v>.04045 else v/12.92 for v in c)+(1.,)
def s2l(c): return tuple(v**2.2 for v in c)+(1.,)
def toon(mt,cfg,sun):
    nt=mt.node_tree; N=nt.nodes; L=nt.links; out=next(n for n in N if n.type=='OUTPUT_MATERIAL'); tex=next(n for n in N if n.type=='TEX_IMAGE'); em=N.new('ShaderNodeEmission'); em.location=(500,320); em.label='Toon'
    if cfg.get('unlit'): L.new(tex.outputs['Color'],em.inputs['Color'])
    else:
        g=N.new('ShaderNodeNewGeometry'); g.location=(-420,620); v=N.new('ShaderNodeCombineXYZ'); v.location=(-420,440); v.label='Toon light direction (follows ToonLight)'
        for i in range(3):
            d=v.inputs[i].driver_add('default_value').driver; d.type='SCRIPTED'; var=d.variables.new(); var.name='m'; var.type='SINGLE_PROP'; var.targets[0].id=sun; var.targets[0].data_path=f'matrix_world[2][{i}]'; d.expression='m'
        dot=N.new('ShaderNodeVectorMath'); dot.operation='DOT_PRODUCT'; dot.location=(-200,560); L.new(g.outputs['Normal'],dot.inputs[0]); L.new(v.outputs[0],dot.inputs[1])
        mr=N.new('ShaderNodeMapRange'); mr.interpolation_type='SMOOTHSTEP'; mr.location=(0,560); mr.label='Shadow edge'; L.new(dot.outputs['Value'],mr.inputs['Value']); mr.inputs['From Min'].default_value=cfg['th']-cfg['soft']; mr.inputs['From Max'].default_value=cfg['th']+cfg['soft']
        mu=N.new('ShaderNodeMix'); mu.data_type='RGBA'; mu.blend_type='MULTIPLY'; mu.location=(60,300); mu.label='Shadow colour'; mu.inputs[0].default_value=1; L.new(tex.outputs['Color'],mu.inputs[6]); mu.inputs[7].default_value=s2l(cfg['shade'])
        mx=N.new('ShaderNodeMix'); mx.data_type='RGBA'; mx.location=(280,380); L.new(mr.outputs[0],mx.inputs[0]); L.new(mu.outputs[2],mx.inputs[6]); L.new(tex.outputs['Color'],mx.inputs[7]); L.new(mx.outputs[2],em.inputs['Color'])
    if cfg.get('alpha'):
        tr=N.new('ShaderNodeBsdfTransparent'); tr.location=(500,180); mix=N.new('ShaderNodeMixShader'); mix.location=(700,280); L.new(tex.outputs['Alpha'],mix.inputs[0]); L.new(tr.outputs[0],mix.inputs[1]); L.new(em.outputs[0],mix.inputs[2]); L.new(mix.outputs[0],out.inputs['Surface'])
    else: L.new(em.outputs[0],out.inputs['Surface'])          # the Principled node stays in the file, just unplugged
def line_mat(name,col):
    m=bpy.data.materials.new(name); m.use_nodes=True; N=m.node_tree.nodes; L=m.node_tree.links; N.clear(); o=N.new('ShaderNodeOutputMaterial'); o.location=(500,0); e=N.new('ShaderNodeEmission'); e.location=(0,100); e.inputs['Color'].default_value=lin(col); t=N.new('ShaderNodeBsdfTransparent'); t.location=(0,-60); g=N.new('ShaderNodeNewGeometry'); g.location=(0,320); x=N.new('ShaderNodeMixShader'); x.location=(260,60); L.new(g.outputs['Backfacing'],x.inputs[0]); L.new(e.outputs[0],x.inputs[1]); L.new(t.outputs[0],x.inputs[2]); L.new(x.outputs[0],o.inputs['Surface']); m.use_backface_culling=True
    return m
def outline_tree():
    """inverted-hull outline as a geometry node modifier: width in metres, scaled by the OutlineWidth vertex group"""
    t=bpy.data.node_groups.new('ToonOutline','GeometryNodeTree'); f=t.interface; f.new_socket('Geometry',in_out='INPUT',socket_type='NodeSocketGeometry'); w=f.new_socket('Width',in_out='INPUT',socket_type='NodeSocketFloat'); w.default_value=.0012; w.min_value=0; w.max_value=.01; w.subtype='DISTANCE'; f.new_socket('Material',in_out='INPUT',socket_type='NodeSocketMaterial'); f.new_socket('Geometry',in_out='OUTPUT',socket_type='NodeSocketGeometry')
    N=t.nodes; L=t.links; new=lambda k,x,y: (lambda n:(setattr(n,'location',(x,y)),n)[1])(N.new(k)); gi=new('NodeGroupInput',-700,0); go=new('NodeGroupOutput',900,0); at=new('GeometryNodeInputNamedAttribute',-700,-260); at.data_type='FLOAT'; at.inputs['Name'].default_value='OutlineWidth'
    cmp=new('FunctionNodeCompare',-460,-200); cmp.data_type='FLOAT'; cmp.operation='LESS_EQUAL'; sep=new('GeometryNodeDeleteGeometry',-240,120); sep.domain='POINT'; sep.mode='ALL';      # drop every face that touches a zero-width point: a shell lying exactly on the skin would punch holes in the render
    no=new('GeometryNodeInputNormal',-460,-420); mul=new('ShaderNodeMath',-460,-560); mul.operation='MULTIPLY'; sc=new('ShaderNodeVectorMath',-240,-380); sc.operation='SCALE'; sp=new('GeometryNodeSetPosition',0,100); fl=new('GeometryNodeFlipFaces',200,100); sm=new('GeometryNodeSetMaterial',400,100); jn=new('GeometryNodeJoinGeometry',660,0)
    val=next(o for o in at.outputs if o.enabled and o.name=='Attribute'); A=[i for i in cmp.inputs if i.enabled]; L.new(val,A[0]); A[1].default_value=.02; L.new(gi.outputs['Geometry'],sep.inputs['Geometry']); L.new(cmp.outputs[0],sep.inputs['Selection']); L.new(val,mul.inputs[0]); L.new(gi.outputs['Width'],mul.inputs[1]); L.new((no.outputs.get('True Normal') or no.outputs[0]),sc.inputs[0]); L.new(mul.outputs[0],sc.inputs['Scale']); L.new(sep.outputs[0],sp.inputs['Geometry']); L.new(sc.outputs[0],sp.inputs['Offset']); L.new(sp.outputs[0],fl.inputs[0]); L.new(fl.outputs[0],sm.inputs['Geometry']); L.new(gi.outputs['Material'],sm.inputs['Material']); L.new(sm.outputs[0],jn.inputs[0]); L.new(gi.outputs['Geometry'],jn.inputs[0]); L.new(jn.outputs[0],go.inputs[0]); return t
def fbx(ao,objs,path):
    for o in bpy.context.selected_objects: o.select_set(False)
    ao.select_set(True); [o.select_set(True) for o in objs]; bpy.context.view_layer.objects.active=ao
    bpy.ops.export_scene.fbx(filepath=path,use_selection=True,object_types={'ARMATURE','MESH'},apply_scale_options='FBX_SCALE_ALL',axis_forward='-Z',axis_up='Y',use_mesh_modifiers=False,mesh_smooth_type='OFF',use_tspace=False,add_leaf_bones=False,primary_bone_axis='Y',secondary_bone_axis='X',use_armature_deform_only=False,bake_anim=False,path_mode='COPY',embed_textures=True)
if __name__=='__main__':
    D=EXPORT; X.TEXDIR=TEXTURES
    ao,objs,mats,im=X.build(4096)
    # ---- blend
    sun=bpy.data.objects.new('ToonLight',bpy.data.lights.new('ToonLight','SUN')); bpy.context.scene.collection.objects.link(sun); az,el=math.radians(34),math.radians(46); d=Vector((math.sin(az)*math.cos(el),-math.cos(az)*math.cos(el),math.sin(el))); sun.rotation_euler=d.to_track_quat('Z','Y').to_euler(); sun.location=d*2.2+Vector((0,0,.6))
    X.export_glb(ao,objs,f'{D}/character.glb'); 
    keep={}
    for o in objs:                                       # FBX without the mask group and the web-only attribute
        g=o.vertex_groups['OutlineWidth']; keep[o.name]=[(v.index,e.weight) for v in o.data.vertices for e in v.groups if e.group==g.index]; o.vertex_groups.remove(g); [o.data.attributes.remove(o.data.attributes[k]) for k in ('_OUTLINE',)]
    fbx(ao,objs,f'{D}/character.fbx')
    full=os.path.join(D,'').encode(); raw=open(f'{D}/character.fbx','rb').read(); open(f'{D}/character.fbx','wb').write(raw.replace(full,(b'./'*len(full))[:len(full)-1]+b'/'))      # 만든 컴퓨터의 폴더 경로 대신 상대 경로
    for o in objs:
        g=o.vertex_groups.new(name='OutlineWidth'); by={}
        for i,w in keep[o.name]: by.setdefault(round(w,3),[]).append(i)
        for w,i in by.items(): g.add(i,w,'REPLACE')
    for n,m in ((m.name,m) for m in mats.values()): toon(m,LOOK[n],sun)
    lines={n:line_mat('Line_'+n[2:],c['line']) for n,c in LOOK.items() if 'line' in c}; tree=outline_tree()
    for o in objs:
        s=o.modifiers.new('Outline','NODES'); s.node_group=tree; ids={i.name:i.identifier for i in tree.interface.items_tree if i.in_out=='INPUT'}; q=s.properties.inputs; getattr(q,ids['Width']).value=.0012; getattr(q,ids['Material']).value=lines[o.data.materials[0].name]
    for i in im.values(): i.pack(); i.filepath='//../textures/'+os.path.basename(i.filepath)
    # camera + render settings, so F12 gives the cel look straight away
    cam=bpy.data.objects.new('Camera',bpy.data.cameras.new('Camera')); bpy.context.scene.collection.objects.link(cam); cam.data.lens=85; cam.location=(1.55,-3.5,.95); t=Vector((0,0,.635)); cam.rotation_euler=(t-cam.location).to_track_quat('-Z','Y').to_euler(); sc=bpy.context.scene; sc.camera=cam; sc.render.resolution_x=1080; sc.render.resolution_y=1440; sc.view_settings.view_transform='Standard'; sc.render.film_transparent=True
    try:
        for scr in bpy.data.screens:
            for a in scr.areas:
                if a.type=='VIEW_3D': sp=a.spaces[0]; sp.shading.type='MATERIAL'; sp.clip_start=.01; sp.region_3d.view_distance=2.4; sp.region_3d.view_location=(0,0,.63)
    except Exception as e: print('view setup',e)
    p=f'{D}/character.blend'; bpy.ops.wm.save_as_mainfile(filepath=p,compress=True)
    for r,_,fs in os.walk(D):
        for f in fs: q=os.path.join(r,f); print(q.replace(D+'/',''),round(os.path.getsize(q)/1e6,2),'MB')
