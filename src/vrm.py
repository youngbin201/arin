"""export/character.glb을 VRM 1.0으로 바꾸기: T자세, 휴머노이드 본, 표정, 시선, 툰 재질, 흔들림.
finish.py 다음에 실행한다. GLB에 동작이 들어 있으면 빼고 담는다."""
import os, cv2
import numpy as np
from scipy.spatial.transform import Rotation as Rot
from glb import read_glb, write_glb
from paths import EXPORT, TEXTURES
from uvpack import raster
META=dict(name='Randoseru Girl',version='1.0',authors=['youngbin201'],licenseUrl='https://vrm.dev/licenses/1.0/',avatarPermission='everyone',allowExcessivelyViolentUsage=False,allowExcessivelySexualUsage=False,commercialUsage='personalNonProfit',
 allowPoliticalOrReligiousUsage=False,allowAntisocialOrHateUsage=False,creditNotation='required',allowRedistribution=True,modification='allowModificationRedistribution')
# 표정 이름: (블렌드셰이프 값, 깜빡임을 막는지, 말하는 입을 막는지)
PRESET={'happy':(dict(Mouth_SmileOpen=1,Eye_Smile=1,Brow_Up=.45),1,1),'relaxed':(dict(Mouth_Smile=1,Eye_Gentle=.75,Brow_Up=.15),1,1),'angry':(dict(Mouth_Sad=1,Brow_Angry=1,Eye_Half=.5),1,1),'sad':(dict(Mouth_Sad=1,Brow_Sad=1,Eye_Half=.7),1,1),
 'surprised':(dict(Mouth_O=1,Eye_Wide=.5,Iris_Small=.3,Brow_Up=1),1,1),'aa':(dict(Mouth_A=1),0,0),'ih':(dict(Mouth_I=1),0,0),'ou':(dict(Mouth_U=1),0,0),'ee':(dict(Mouth_E=1),0,0),'oh':(dict(Mouth_O=1),0,0),
 'blink':(dict(Blink=1),0,0),'blinkLeft':(dict(Blink_L=1),0,0),'blinkRight':(dict(Blink_R=1),0,0),'neutral':({},0,0)}
CUSTOM={'smile':(dict(Mouth_SmileOpen=1),0,1),'winkLeft':(dict(Mouth_SmileOpen=.85,Eye_Smile_L=1,Brow_Up=.3),1,1),'pout':(dict(Mouth_Pout=1,Eye_Half=.35,Brow_Angry=.55,Cheek_Puff=.5),1,1),'cat':(dict(Mouth_Cat=1,Eye_Gentle=.6),1,1)}
WHITE=(1,1,1)
# 재질: 그늘 색, 그늘 경계, 외곽선 두께(m), 외곽선 색
MAT={'M_FaceSkin':(WHITE,0,.9,.0010,'#5a2f2a'),'M_Face':(WHITE,0,.9,0,None),'M_Lash':(WHITE,0,.9,0,None),'M_Skin':((.90,.66,.61),-.05,.86,.0010,'#5a2f2a'),'M_Hair':((.42,.42,.52),-.05,.86,.0010,'#0c0b0e'),'M_Cloth':((.80,.70,.62),-.12,.86,.0010,'#4a3a2c'),'M_Bag':((.52,.36,.38),-.05,.88,.0010,'#3a1014')}
OUTLINE_UV=1024
lin=lambda h: [round(((int(h[i:i+2],16)/255+.055)/1.055)**2.4 if int(h[i:i+2],16)>10 else int(h[i:i+2],16)/3294.6,4) for i in (1,3,5)]
CT={5121:np.uint8,5123:np.uint16,5125:np.uint32,5126:np.float32}; NC={'SCALAR':1,'VEC2':2,'VEC3':3,'VEC4':4,'MAT4':16}
def read(J,B,i):
    a=J['accessors'][i]; v=J['bufferViews'][a['bufferView']]; n=NC[a['type']]; return np.frombuffer(bytes(B),CT[a['componentType']],a['count']*n,v.get('byteOffset',0)+a.get('byteOffset',0)).reshape(-1,n)
def world(J):
    W={}
    def go(i,P):
        n=J['nodes'][i]; M=np.eye(4); M[:3,:3]=Rot.from_quat(n.get('rotation',[0,0,0,1])).as_matrix()*np.array(n.get('scale',[1,1,1])); M[:3,3]=n.get('translation',[0,0,0]); W[i]=P@M; [go(c,W[i]) for c in n.get('children',[])]
    [go(i,np.eye(4)) for i in J['scenes'][0]['nodes']]; return W
def tpose(J,node):
    """두 팔을 옆으로 곧게 편다. 메시는 A자세로 되돌렸을 때 원래 모양과 똑같아지도록 옮긴다."""
    par={c:i for i,n in enumerate(J['nodes']) for c in n.get('children',[])}
    for s,x in (('Left',1.),('Right',-1.)):
        for a,b in ((f'{s}UpperArm',f'{s}LowerArm'),(f'{s}LowerArm',f'{s}Hand'),(f'{s}Hand',f'{s}MiddleProximal')):
            W=world(J); i=node[a]; d=W[node[b]][:3,3]-W[i][:3,3]; d/=np.linalg.norm(d); t=np.array([x,0,0]); c=np.cross(d,t); s_=np.linalg.norm(c); R=Rot.from_rotvec(c/max(s_,1e-9)*np.arctan2(s_,d@t)) if s_>1e-6 else Rot.identity()
            J['nodes'][i]['rotation']=(Rot.from_matrix(W[par[i]][:3,:3]).inv()*R*Rot.from_matrix(W[i][:3,:3])).as_quat().tolist()
def main(src,dst):
    J,B=read_glb(src); J.pop('animations',None); node={n.get('name'):i for i,n in enumerate(J['nodes'])}; N=J['nodes']; new=[]                     # new: 새 bufferView에 담을 데이터
    def add(a,ty,ct=5126,mm=False):
        a=np.ascontiguousarray(a); new.append(a.tobytes()); J['bufferViews'].append(dict(buffer=0,new=len(new)-1)); d=dict(bufferView=len(J['bufferViews'])-1,componentType=ct,count=len(a),type=ty)
        if mm: d.update(min=a.min(0).tolist(),max=a.max(0).tolist())
        J['accessors'].append(d); return len(J['accessors'])-1
    # ---- T자세
    A=world(J); sk=J['skins'][0]; jn=sk['joints']; tpose(J,node); T=world(J); back=np.stack([A[i]@np.linalg.inv(T[i]) for i in jn])
    sk['inverseBindMatrices']=add(np.stack([np.linalg.inv(T[i]).T.ravel() for i in jn]).astype(np.float32),'MAT4')
    tris={}
    for m in J['meshes']:
        for p in m['primitives']:
            at=p['attributes']; V=read(J,B,at['POSITION']).astype(float); Nn=read(J,B,at['NORMAL']).astype(float); j=read(J,B,at['JOINTS_0']); w=read(J,B,at['WEIGHTS_0']).astype(float); w=w/w.sum(1,keepdims=True); M=np.einsum('nk,nkab->nab',w,back[j])
            if np.abs(M-np.eye(4)).max()>1e-5:
                V=np.einsum('nab,nb->na',np.linalg.inv(M),np.c_[V,np.ones(len(V))])[:,:3]; Nn=np.einsum('nba,nb->na',M[:,:3,:3],Nn); Nn/=np.linalg.norm(Nn,axis=1,keepdims=True)+1e-12
                at['POSITION']=add(V.astype(np.float32),'VEC3',mm=True); at['NORMAL']=add(Nn.astype(np.float32),'VEC3')
            o=read(J,B,at.pop('_OUTLINE')).astype(np.float32); ix=read(J,B,p['indices']).ravel().astype(int); tris.setdefault(J['materials'][p['material']]['name'],[]).append((read(J,B,at['TEXCOORD_0'])[ix].reshape(-1,3,2),o[ix].reshape(-1,3,1)))
    # ---- 텍스처: 투명이 없는 것은 JPEG로
    J['images']=[]; J['textures']=[]; tex={}
    def image(name,data,mime): new.append(data); J['bufferViews'].append(dict(buffer=0,new=len(new)-1)); J['images'].append(dict(name=name,mimeType=mime,bufferView=len(J['bufferViews'])-1)); J['textures'].append(dict(sampler=0,source=len(J['images'])-1)); return len(J['textures'])-1
    for k in ('Skin','Cloth','Face','Hair','Bag'):
        im=cv2.imread(f'{TEXTURES}/T_{k}.png',cv2.IMREAD_UNCHANGED); ok,d=cv2.imencode('.png',im) if k=='Face' else cv2.imencode('.jpg',im[...,:3],[cv2.IMWRITE_JPEG_QUALITY,93]); tex[k]=image('T_'+k,d.tobytes(),'image/png' if k=='Face' else 'image/jpeg')
    # ---- 재질 (MToon)
    for m in J['materials']:
        n=m['name']; shade,shift,toony,ow,oc=MAT[n]; k={'M_FaceSkin':'Skin','M_Lash':'Face'}.get(n,n[2:]); m['pbrMetallicRoughness'].update(baseColorTexture=dict(index=tex[k]),roughnessFactor=1.0)
        mt=dict(specVersion='1.0',shadeColorFactor=list(shade),shadeMultiplyTexture=dict(index=tex[k]),shadingShiftFactor=shift,shadingToonyFactor=toony,giEqualizationFactor=.9,outlineWidthMode='none',outlineWidthFactor=0.0)
        if ow:                                       # 외곽선 두께는 정점마다 다르므로 텍스처로 옮긴다
            uv=np.concatenate([a for a,_ in tris[n]])*OUTLINE_UV; o=np.concatenate([b for _,b in tris[n]]); img,mask,_=raster(uv,o,OUTLINE_UV,OUTLINE_UV,3.0); g=(np.clip(img[...,0],0,1)*255).astype(np.uint8); g[~mask]=0; ok,d=cv2.imencode('.png',np.dstack([g]*3))
            mt.update(outlineWidthMode='worldCoordinates',outlineWidthFactor=ow,outlineWidthMultiplyTexture=dict(index=image('T_OutlineWidth_'+n[2:],d.tobytes(),'image/png')),outlineColorFactor=lin(oc),outlineLightingMixFactor=0.0)
        m.setdefault('extensions',{})['VRMC_materials_mtoon']=mt
    # ---- 휴머노이드
    H={k[0].lower()+k[1:]:dict(node=node[k]) for k in ['Hips','Spine','Chest','UpperChest','Neck','Head']+[s+b for s in ('Left','Right') for b in ['Eye','Shoulder','UpperArm','LowerArm','Hand','UpperLeg','LowerLeg','Foot','Toes']+[f+q for f in ('Index','Middle','Ring','Little') for q in ('Proximal','Intermediate','Distal')]]}
    for s in ('Left','Right'):                       # VRM에서는 엄지 첫 마디 이름이 다르다
        for a,b in (('Proximal','Metacarpal'),('Intermediate','Proximal'),('Distal','Distal')): H[f'{s.lower()}Thumb{b}']=dict(node=node[f'{s}Thumb{a}'])
    face=node['Face']; key=J['meshes'][N[face]['mesh']]['extras']['targetNames']; ex=lambda q: dict(isBinary=False,overrideBlink='block' if q[1] else 'none',overrideLookAt='none',overrideMouth='block' if q[2] else 'none',morphTargetBinds=[dict(node=face,index=key.index(k),weight=float(v)) for k,v in q[0].items()])
    eye=(T[node['LeftEye']][:3,3]+T[node['RightEye']][:3,3])/2; loc=lambda b,p: (np.linalg.inv(T[node[b]])@np.r_[p,1])[:3].round(5).tolist()
    rm=lambda d: dict(inputMaxValue=90.0,outputScale=d)
    vrm=dict(specVersion='1.0',meta=META,humanoid=dict(humanBones=H),firstPerson=dict(meshAnnotations=[dict(node=i,type='auto') for i,n in enumerate(N) if 'mesh' in n]),expressions=dict(preset={k:ex(v) for k,v in PRESET.items()},custom={k:ex(v) for k,v in CUSTOM.items()}),
     lookAt=dict(type='bone',offsetFromHeadBone=loc('Head',eye),rangeMapHorizontalInner=rm(9.0),rangeMapHorizontalOuter=rm(10.0),rangeMapVerticalDown=rm(6.0),rangeMapVerticalUp=rm(6.0)))
    # ---- 흔들림
    P=lambda b: T[node[b]][:3,3]; col=[]
    def ball(b,p,r): col.append(dict(node=node[b],shape=dict(sphere=dict(offset=loc(b,p),radius=r)))); return len(col)-1
    def rod(b,p,q,r): col.append(dict(node=node[b],shape=dict(capsule=dict(offset=loc(b,p),tail=loc(b,q),radius=r)))); return len(col)-1
    head=ball('Head',P('Head')+[0,.115,.0],.082); neck=rod('Neck',P('Neck'),P('Head'),.030); body=rod('UpperChest',P('UpperChest')+[0,.03,0],P('Neck')-[0,.02,0],.052)
    arms=[rod(f'{s}UpperArm',P(f'{s}UpperArm'),P(f'{s}LowerArm'),.026) for s in ('Left','Right')]; legs=[rod(f'{s}UpperLeg',P(f'{s}UpperLeg'),P(f'{s}LowerLeg'),.042) for s in ('Left','Right')]
    springs=[]
    def chain(name,bones,stiff,grav,drag,hit,groups):
        a,b=P(bones[-2]),P(bones[-1]); N.append(dict(name=bones[-1]+'_end',translation=(np.linalg.inv(T[node[bones[-1]]])@np.r_[b+(b-a)*.9,1])[:3].tolist())); N[node[bones[-1]]].setdefault('children',[]).append(len(N)-1)
        ids=[node[k] for k in bones]+[len(N)-1]; springs.append(dict(name=name,joints=[dict(node=i,hitRadius=hit,stiffness=stiff,gravityPower=grav,gravityDir=[0.0,-1.0,0.0],dragForce=drag) for i in ids],colliderGroups=groups))
    chain('HairTail',[f'Hair_Tail_0{i}' for i in range(1,6)],1.1,.25,.4,.016,[0,1]); [chain(f'HairLock{s}',[f'Hair_Lock{s}_0{i}' for i in range(1,5)],1.8,.15,.45,.008,[1]) for s in 'LR']; [chain(f'Skirt{i}',[f'Skirt_0{i}_A',f'Skirt_0{i}_B'],3.0,.1,.5,.006,[2]) for i in range(1,9)]
    J['extensions']=dict(VRMC_vrm=vrm,VRMC_springBone=dict(specVersion='1.0',colliders=col,colliderGroups=[dict(name='Head',colliders=[head]),dict(name='Upper',colliders=[neck,body,*arms]),dict(name='Legs',colliders=legs)],springs=springs)); J['extensionsUsed']=['VRMC_vrm','VRMC_springBone','VRMC_materials_mtoon']; J['asset']['generator']='src/vrm.py'
    # ---- 쓰는 데이터만 남기고 새로 담기
    used=[]; seen={}
    def acc(i):
        if i not in seen: seen[i]=len(used); used.append(J['accessors'][i])
        return seen[i]
    for m in J['meshes']:
        for p in m['primitives']: p['indices']=acc(p['indices']); p['attributes']={k:acc(v) for k,v in p['attributes'].items()}; p['targets']=[{k:acc(v) for k,v in t.items()} for t in p['targets']] if 'targets' in p else p.pop('targets',None)
        for p in m['primitives']:
            if p.get('targets') is None: p.pop('targets',None)
    sk['inverseBindMatrices']=acc(sk['inverseBindMatrices']); J['accessors']=used; O=bytearray(); views=[]; vm={}
    def view(i):
        if i in vm: return vm[i]
        v=dict(J['bufferViews'][i]); d=new[v.pop('new')] if 'new' in v else bytes(B[v.get('byteOffset',0):v.get('byteOffset',0)+v['byteLength']])
        while len(O)%4: O.append(0)
        v.update(byteOffset=len(O),byteLength=len(d)); O.extend(d); views.append(v); vm[i]=len(views)-1; return vm[i]
    for a in used:
        if 'bufferView' in a: a['bufferView']=view(a['bufferView'])
        for q in ('indices','values'):
            if 'sparse' in a: a['sparse'][q]['bufferView']=view(a['sparse'][q]['bufferView'])
    for im in J['images']: im['bufferView']=view(im['bufferView'])
    J['bufferViews']=views; write_glb(dst,J,O); print(os.path.basename(dst),round(os.path.getsize(dst)/1e6,1),'MB','본',len(jn),'표정',len(PRESET)+len(CUSTOM))
if __name__=='__main__': main(os.path.join(EXPORT,'character.glb'),os.path.join(EXPORT,'character.vrm'))
