import * as THREE from './lib/three.module.min.js';
import {GLTFLoader} from './lib/GLTFLoader.js';
// ---------------------------------------------------------------- cel shader with skinning + morph targets
const COMMON_V=`
  #include <common>
  #include <morphtarget_pars_vertex>
  #include <skinning_pars_vertex>
`;
export const U={L:{value:new THREE.Vector3(.3,.7,.65).normalize()},shadow:{value:1},flat:{value:0},lineW:{value:.0011},res:{value:new THREE.Vector2(1000,1000)},px:{value:1.5}};
export function toon(map,o){
  const u=THREE.UniformsUtils.merge([THREE.UniformsLib.lights,{}]);
  Object.assign(u,{uMap:{value:map},uShade:{value:new THREE.Vector3(...(o.shade||[.86,.84,.84]))},uShade2:{value:new THREE.Vector3(...(o.shade2||[.74,.71,.71]))},uAuto:{value:o.auto||0},uTh:{value:o.th??0},uSoft:{value:o.soft??.13},uSpec:{value:o.spec||0},uBias:{value:o.bias||0},uUnlit:{value:o.unlit?1:0},uAl:{value:o.alpha?1:0},uL:U.L,uSh:U.shadow,uFlat:U.flat});
  return new THREE.ShaderMaterial({lights:true,transparent:!!o.alpha,depthWrite:!o.alpha,uniforms:u,side:o.two?THREE.DoubleSide:THREE.FrontSide,vertexShader:COMMON_V+`
    #include <shadowmap_pars_vertex>
    varying vec3 vN,vG; varying vec3 vP; varying vec2 vT; attribute vec4 snow; uniform vec3 uL; uniform float uBias;
    void main(){
      vT=uv;
      #include <beginnormal_vertex>
      #include <morphinstance_vertex>
      #include <morphnormal_vertex>
      #include <skinbase_vertex>
      #include <skinnormal_vertex>
      #include <defaultnormal_vertex>
      #include <begin_vertex>
      #include <morphtarget_vertex>
      #include <skinning_vertex>
      #include <project_vertex>
      vec4 worldPosition=modelMatrix*vec4(transformed,1.); vP=worldPosition.xyz; worldPosition.xyz+=uL*uBias;   // cloth ignores the tiny shadows of its own folds
      #include <shadowmap_vertex>
      vN=normalize((vec4(transformedNormal,0.)*viewMatrix).xyz);
      vec3 gN=snow.xyz;
      #ifdef USE_SKINNING
      gN=(skinMatrix*vec4(gN,0.)).xyz;
      #endif
      vG=normalize((vec4(normalMatrix*gN,0.)*viewMatrix).xyz);
    }`,fragmentShader:`
    #include <common>
    #include <packing>
    #include <lights_pars_begin>
    #include <shadowmap_pars_fragment>
    #include <shadowmask_pars_fragment>
    uniform sampler2D uMap; uniform vec3 uShade,uShade2,uL; uniform float uTh,uSoft,uSpec,uUnlit,uSh,uFlat,uAuto,uAl;
    varying vec3 vN,vG; varying vec3 vP; varying vec2 vT;
    void main(){
      vec4 tx=texture2D(uMap,vT); vec3 base=tx.rgb; vec3 N=normalize(vN)*(gl_FrontFacing?1.:-1.),V=normalize(cameraPosition-vP);
      float lit=smoothstep(uTh-uSoft,uTh+uSoft,dot(N,uL)); float cs=smoothstep(.3,.7,mix(1.,getShadowMask(),uSh)); float gl=dot(normalize(vG),uL)*(gl_FrontFacing?1.:-1.); cs=mix(1.,cs,smoothstep(-.08,.06,gl)*max(smoothstep(.02,.26,gl),1.-smoothstep(.04,.18,dot(N,uL)-gl)));   // where the face normals were calmed down, trust the form shade
      vec3 a1=pow(base,vec3(1.22))*.86/max(base,vec3(.01)), a2=pow(base,vec3(1.35))*.74/max(base,vec3(.01));
      vec3 s1=mix(uShade,a1,uAuto), s2=mix(uShade2,a2,uAuto);
      vec3 col=base*min(mix(s1,vec3(1.),lit),mix(s2,vec3(1.),cs)); lit*=cs;
      vec3 H=normalize(uL+V); col+=vec3(1.,.82,.79)*uSpec*smoothstep(.45,.55,pow(max(dot(N,H),0.),26.))*lit;
      col=mix(col,base,max(uUnlit,uFlat)); gl_FragColor=vec4(col,mix(1.,tx.a,uAl));
      #include <colorspace_fragment>
    }`});
}
export function outline(color,scale=1,back=0){
  return new THREE.ShaderMaterial({side:THREE.BackSide,uniforms:{uW:U.lineW,uRes:U.res,uPx:U.px,uS:{value:scale},uB:{value:back},uC:{value:new THREE.Color(color)}},vertexShader:COMMON_V+`
    attribute vec4 snow; uniform float uW,uPx,uS,uB; uniform vec2 uRes; varying float vW;
    void main(){
      vec3 objectNormal=snow.xyz;
      #include <skinbase_vertex>
      #include <skinnormal_vertex>
      vec3 transformed=position;
      #include <morphtarget_vertex>
      #include <skinning_vertex>
      vec4 mv=modelViewMatrix*vec4(transformed,1.); vec3 n=normalize(normalMatrix*objectNormal); float cw=(projectionMatrix*mv).w; float ppu=projectionMatrix[1][1]*uRes.y*.5/cw;
      float w=min(uW*uS,uPx*uS*2.2/ppu); w=max(w,uPx*uS*.6/ppu)*snow.w; mv.xyz+=n*w; gl_Position=projectionMatrix*mv; vW=snow.w;
      vec4 far=projectionMatrix*vec4(mv.xy,mv.z-uB,1.); gl_Position.z=far.z/far.w*gl_Position.w;   // sit slightly behind the surface so folds stay clean
    }`,fragmentShader:`uniform vec3 uC; varying float vW; void main(){ if(vW<.03) discard; gl_FragColor=vec4(uC,1.);
      #include <colorspace_fragment>
    }`});
}
const LOOK={ // object / material -> shading recipe
  'M_FaceSkin':{unlit:1,back:.004,line:0x5a2f2a},'M_Skin':{shade:[.95,.82,.79],shade2:[.815,.63,.61],soft:.14,th:.06,line:0x5a2f2a},'M_Face':{unlit:1},'M_Lash':{unlit:1,alpha:1},'M_Hair':{shade:[.66,.66,.74],shade2:[.55,.55,.64],soft:.10,th:.02,line:0x0c0b0e},
  'Dress':{back:.002,bias:.009,shade:[.915,.825,.70],shade2:[.76,.64,.51],soft:.10,th:.16,line:0x5d4624},'Cardigan':{back:.005,bias:.005,shade:[.85,.82,.805],shade2:[.70,.665,.645],soft:.10,th:.17,line:0x3f3634},'Footwear':{shade:[.89,.865,.85],shade2:[.76,.725,.71],th:.10,line:0x4a4040},'Body':{shade:[.94,.86,.75],shade2:[.80,.69,.55],line:0x5d4624},
  'Randoseru':{auto:1,spec:.045,soft:.10,line:0x3a1014},'HairAccessory':{auto:1,soft:.2,line:0x6b4a1c}};
/** smooth normals shared by position; the exported _OUTLINE attribute scales the line width */
function hull(g){
  const p=g.attributes.position,n=g.attributes.normal,ow=g.attributes._outline,N=p.count,key=new Map(),id=new Int32Array(N),acc=[]; 
  for(let i=0;i<N;i++){ const k=Math.round(p.getX(i)*2e4)+'_'+Math.round(p.getY(i)*2e4)+'_'+Math.round(p.getZ(i)*2e4); let j=key.get(k); if(j===undefined){j=acc.length;key.set(k,j);acc.push([0,0,0])} id[i]=j; }
  // true surface normals (the exported ones on the face are deliberately calmed down for shading)
  const ix=g.index.array; for(let t=0;t<ix.length;t+=3){ const a=ix[t],b=ix[t+1],c=ix[t+2],ax=p.getX(a),ay=p.getY(a),az=p.getZ(a),ux=p.getX(b)-ax,uy=p.getY(b)-ay,uz=p.getZ(b)-az,vx=p.getX(c)-ax,vy=p.getY(c)-ay,vz=p.getZ(c)-az,nx=uy*vz-uz*vy,ny=uz*vx-ux*vz,nz=ux*vy-uy*vx; for(const q of [a,b,c]){ const r=acc[id[q]]; r[0]+=nx;r[1]+=ny;r[2]+=nz; } }
  const w=new Float32Array(acc.length); for(let i=0;i<N;i++) w[id[i]]=Math.max(w[id[i]],ow?ow.getX(i):1);
  const o=new Float32Array(N*4); for(let i=0;i<N;i++){ const a=acc[id[i]],l=Math.hypot(...a)||1; o[i*4]=a[0]/l;o[i*4+1]=a[1]/l;o[i*4+2]=a[2]/l;o[i*4+3]=w[id[i]]; } g.setAttribute('snow',new THREE.BufferAttribute(o,4));
}
export async function loadGirl(url,onProgress){
  const gltf=await new Promise((ok,no)=>new GLTFLoader().load(url,ok,onProgress,no)); return dress(gltf);
}
export function dress(gltf){
  const root=gltf.scene,G={root,meshes:[],lines:[],bones:{},rest:{},morphs:[],parts:{}}; const list=[]; root.traverse(o=>{ if(o.isMesh) list.push(o); if(o.isBone) G.bones[o.name]=o; });
  for(const m of list){
    const mat=m.material.name, part=(m.parent&&m.parent.type==='Group'&&m.parent!==root)?m.parent.name:m.name.replace(/_\d+$/,''); const L=LOOK[part+'/'+mat]||LOOK[mat]||LOOK[part]||{}; const map=m.material.map; map.anisotropy=8;
    m.userData.src=m.material; m.material=toon(map,{...L,two:m.material.side===THREE.DoubleSide}); const eye=mat==='M_Face'||mat==='M_Lash'; m.castShadow=!eye; m.receiveShadow=!L.unlit&&mat!=='M_Hair'; if(mat==='M_Lash') m.renderOrder=2; m.frustumCulled=false; (G.parts[part]??=[]).push(m); G.meshes.push(m); if(m.morphTargetDictionary) G.morphs.push(m);
    hull(m.geometry); if(!eye){ const o=new THREE.SkinnedMesh(m.geometry,outline(L.line??0x333333,part==='Footwear'?.9:1,L.back??.0006)); o.bind(m.skeleton,m.bindMatrix); o.morphTargetInfluences=m.morphTargetInfluences; o.morphTargetDictionary=m.morphTargetDictionary; o.frustumCulled=false; m.parent.add(o); o.position.copy(m.position); o.quaternion.copy(m.quaternion); o.scale.copy(m.scale); G.lines.push(o); (G.parts[part+'#line']??=[]).push(o); }
  }
  root.updateMatrixWorld(true); for(const n in G.bones){ const b=G.bones[n]; const pq=new THREE.Quaternion(); b.parent.getWorldQuaternion(pq); G.rest[n]={q:b.quaternion.clone(),p:b.position.clone(),pq}; }
  G.expr=w=>{ for(const m of G.morphs){ m.morphTargetInfluences.fill(0); for(const k in w){ const i=m.morphTargetDictionary[k]; if(i!==undefined) m.morphTargetInfluences[i]=w[k]; } } };
  const E=new THREE.Euler(),R=new THREE.Quaternion(),TQ=new THREE.Quaternion(),D=Math.PI/180;
  /** rotate a bone about the character's own axes (x = her left, y = up, z = forward), degrees */
  G.turn=(n,x=0,y=0,z=0)=>{ const b=G.bones[n],r=G.rest[n]; if(!b) return; E.set(x*D,y*D,z*D,'YXZ'); R.setFromEuler(E); b.quaternion.copy(r.pq).invert().multiply(R).multiply(r.pq).multiply(r.q); };
  /** the same, added on top of the current pose */
  G.add=(n,x=0,y=0,z=0)=>{ const b=G.bones[n],r=G.rest[n]; if(!b) return; E.set(x*D,y*D,z*D,'YXZ'); R.setFromEuler(E); b.quaternion.premultiply(TQ.copy(r.pq).invert().multiply(R).multiply(r.pq)); };
  G.reset=()=>{ for(const n in G.bones){ G.bones[n].quaternion.copy(G.rest[n].q); G.bones[n].position.copy(G.rest[n].p);} };
  /** rotate a bone about its own axes (finger curl, wrist twist); written 'Bone~' in a pose */
  G.twist=(n,x=0,y=0,z=0)=>{ const b=G.bones[n]; if(b) b.quaternion.multiply(R.setFromEuler(E.set(x*D,y*D,z*D,'XYZ'))); };
  // ---------------- arm IK: 'Left@' / 'Right@' = [wrist x,y,z, elbow hint x,y,z], '#' = [finger direction, palm direction]; given on the resting body and carried along by the chest
  const V3=THREE.Vector3, W0={}, wq0={}; for(const n in G.bones){ W0[n]=G.bones[n].getWorldPosition(new V3()); wq0[n]=G.bones[n].getWorldQuaternion(new THREE.Quaternion()); } const chest0=new THREE.Matrix4().copy(G.bones.UpperChest.matrixWorld).invert();
  const basis=(x,y)=>{ const X=x.clone().normalize(), Z=X.clone().cross(y).normalize(), Y=Z.clone().cross(X); return new THREE.Quaternion().setFromRotationMatrix(new THREE.Matrix4().makeBasis(X,Y,Z)); };
  const setWorld=(b,q)=>{ const p=new THREE.Quaternion(); b.parent.getWorldQuaternion(p); b.quaternion.copy(p.invert().multiply(q)); b.updateMatrixWorld(true); };
  const ARM={}; for(const S of ['Left','Right']){ const s=W0[S+'UpperArm'],e=W0[S+'LowerArm'],w=W0[S+'Hand'],fw=new V3(0,0,1), u=e.clone().sub(s), l=w.clone().sub(e), f=W0[S+'MiddleProximal'].clone().sub(w), side=W0[S+'IndexProximal'].clone().sub(W0[S+'LittleProximal']), palm=(S==='Left'?f.clone().cross(side):side.clone().cross(f)).normalize(), n=u.clone().cross(fw);
    ARM[S]={L1:u.length(),L2:l.length(),bu:basis(u,n),bl:basis(l,n),bh:basis(f,palm),palm}; }
  G.arms=ARM; G.home=W0;
  G.reach=(S,t,hand,k=1)=>{ const A=ARM[S], ub=G.bones[S+'UpperArm'], lb=G.bones[S+'LowerArm'], hb=G.bones[S+'Hand'], M=new THREE.Matrix4().multiplyMatrices(G.bones.UpperChest.matrixWorld,chest0), Q=new THREE.Quaternion().setFromRotationMatrix(M), keep=[ub.quaternion.clone(),lb.quaternion.clone(),hb.quaternion.clone()];
    const s=ub.getWorldPosition(new V3()), T=new V3(t[0],t[1],t[2]).applyMatrix4(M), pole=new V3(t[3]??0,t[4]??-1,t[5]??-.3).applyQuaternion(Q).normalize(), st=T.clone().sub(s), d=Math.min(st.length(),(A.L1+A.L2)*.995), dir=st.normalize(), c=(A.L1*A.L1+d*d-A.L2*A.L2)/(2*A.L1*d), h=A.L1*Math.sqrt(Math.max(0,1-c*c)), pp=pole.clone().addScaledVector(dir,-pole.dot(dir)).normalize();
    const e=s.clone().addScaledVector(dir,A.L1*c).addScaledVector(pp,h), w=s.clone().addScaledVector(dir,d), u=e.clone().sub(s), l=w.clone().sub(e), n=dir.clone().cross(pp).negate();
    setWorld(ub,basis(u,n).multiply(A.bu.clone().invert()).multiply(wq0[S+'UpperArm'])); const fore=basis(l,n).multiply(A.bl.clone().invert());
    if(hand){ const f=new V3(...hand.slice(0,3)).applyQuaternion(Q).normalize(), p=new V3(...hand.slice(3,6)).applyQuaternion(Q), hq=basis(f,p.addScaledVector(f,-p.dot(f)).normalize()).multiply(A.bh.clone().invert());
      // share the wrist twist between forearm and hand, so the cuff does not wring
      const rel=fore.clone().invert().multiply(hq), ax=W0[S+'Hand'].clone().sub(W0[S+'LowerArm']).normalize(), tw=2*Math.atan2(new V3(rel.x,rel.y,rel.z).dot(ax),rel.w), a=Math.atan2(Math.sin(tw),Math.cos(tw))*.55; setWorld(lb,fore.multiply(new THREE.Quaternion().setFromAxisAngle(ax,a)).multiply(wq0[S+'LowerArm'])); setWorld(hb,hq.multiply(wq0[S+'Hand'])); }
    else setWorld(lb,fore.multiply(wq0[S+'LowerArm']));
    if(k<1){ ub.quaternion.copy(keep[0].slerp(ub.quaternion,k)); lb.quaternion.copy(keep[1].slerp(lb.quaternion,k)); hb.quaternion.copy(keep[2].slerp(hb.quaternion,k)); ub.updateMatrixWorld(true); } };
  G.pose=P=>{ G.reset(); for(const n in P) if(G.bones[n]) G.turn(n,...P[n]); if(P._move){ const v=new V3(...P._move).applyQuaternion(G.rest.Hips.pq.clone().invert()); G.bones.Hips.position.copy(G.rest.Hips.p).add(v); } root.updateMatrixWorld(true);
    for(const S of ['Left','Right']) if(P[S+'@']) G.reach(S,P[S+'@'],P[S+'#']);
    for(const n in P) if(n.endsWith('~')) G.twist(n.slice(0,-1),...P[n]); root.updateMatrixWorld(true); };
  /** raise or lower the whole body by h metres */
  G.lift=h=>{ G.bones.Hips.position.add(new V3(0,h,0).applyQuaternion(G.rest.Hips.pq.clone().invert())); root.updateMatrixWorld(true); };
  return G;
}
