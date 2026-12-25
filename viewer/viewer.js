import * as THREE from './lib/three.module.min.js';
import {OrbitControls} from './lib/OrbitControls.js';
import {loadGirl,U} from './girl.js';
import {Spring} from './spring.js';
import {POSES,HOP} from './poses.js';

const $=s=>document.querySelector(s), D=Math.PI/180, calm=matchMedia('(prefers-reduced-motion:reduce)').matches;

// ------------------------------------------------------------------ data
const FACES={
  '무표정':{}, '방긋(컨셉)':{Mouth_SmileOpen:1}, '활짝':{Mouth_SmileOpen:1,Eye_Smile:1,Brow_Up:.45}, '미소':{Mouth_Smile:1,Eye_Gentle:.75,Brow_Up:.15}, '윙크':{Eye_Smile_L:1,Mouth_SmileOpen:.85,Brow_Up:.3},
  '화남':{Eye_Half:.5,Brow_Angry:1,Mouth_Sad:1}, '뾰로통':{Eye_Half:.35,Mouth_Pout:1,Brow_Angry:.55,Cheek_Puff:.5}, '슬픔':{Eye_Half:.7,Brow_Sad:1,Mouth_Sad:1}, '놀람':{Eye_Wide:.5,Iris_Small:.3,Mouth_O:1,Brow_Up:1}, '냥':{Mouth_Cat:1,Eye_Gentle:.6}, '눈 감기':{Blink:1}};
// the head goes along with the face a little: [down, turn, tilt] in degrees
const NOD={'활짝':[-2,0,4],'미소':[1.5,0,3],'윙크':[0,-3,6],'화남':[4,0,0],'뾰로통':[3,9,-2],'슬픔':[8,0,-3],'놀람':[-4,0,0],'냥':[0,0,7],'눈 감기':[4,0,0]}, STILL=[0,0,0];
const MOUTHS={'표정대로':null,'아':'Mouth_A','이':'Mouth_I','우':'Mouth_U','에':'Mouth_E','오':'Mouth_O','말하기':'talk'};
const KEYS={Mouth_SmileOpen:'입 벌린 웃음',Mouth_Smile:'미소',Mouth_Sad:'처진 입',Mouth_Pout:'삐죽',Mouth_Cat:'고양이 입',Mouth_A:'아',Mouth_I:'이',Mouth_U:'우',Mouth_E:'에',Mouth_O:'오',Cheek_Puff:'볼 빵빵',Blink:'눈 감기',Blink_L:'왼눈 감기',Blink_R:'오른눈 감기',Eye_Smile:'눈웃음',Eye_Smile_L:'왼눈 눈웃음',Eye_Smile_R:'오른눈 눈웃음',Eye_Gentle:'부드러운 눈',Eye_Half:'반쯤 뜬 눈',Eye_Wide:'크게 뜬 눈',Iris_Small:'작은 동공',Brow_Up:'눈썹 위로',Brow_Down:'눈썹 아래로',Brow_Angry:'화난 눈썹',Brow_Sad:'슬픈 눈썹'};
const SHUT=['Blink','Blink_L','Blink_R','Eye_Smile','Eye_Smile_L','Eye_Smile_R'], OPEN=['Eye_Half','Eye_Wide','Eye_Gentle'];
const VIEWS={'컨셉':[0,3,0],'정면':[0,4,0],'반측면':[38,6,0],'측면':[90,3,0],'뒤':[180,8,0],'얼굴':[18,3,1]};
const state={face:'무표정',mouth:'표정대로',pose:'컨셉 포즈',line:true,wire:false,bone:false,bag:true,spin:!calm,blink:true,look:false,shade:true,manual:{}};

// ------------------------------------------------------------------ scene
const cv=$('#cv'), stage=$('#stage'); let R;
try{ R=new THREE.WebGLRenderer({canvas:cv,antialias:true,alpha:true,powerPreference:'high-performance'}); }catch(e){ $('#msg').textContent='이 브라우저에서는 3D(WebGL)를 쓸 수 없어요'; throw e; }
R.shadowMap.enabled=true; R.shadowMap.type=THREE.PCFShadowMap;
const S=new THREE.Scene(), cam=new THREE.PerspectiveCamera(20,1,.05,20), touch=matchMedia('(pointer:coarse)').matches;
const key=new THREE.DirectionalLight(0xffffff,1); key.castShadow=true; key.shadow.mapSize.setScalar(touch?2048:4096); Object.assign(key.shadow.camera,{left:-1.0,right:1.0,top:1.15,bottom:-1.15,near:.2,far:5}); key.shadow.bias=-.0009; key.shadow.normalBias=.0026; key.shadow.radius=2; S.add(key,key.target); key.target.position.set(0,.62,0);

// floor: a round piece of zebra crossing that rolls by while she walks
const tex=(()=>{const c=document.createElement('canvas'); c.width=c.height=512; const g=c.getContext('2d'); g.fillStyle='#8a8d97'; g.fillRect(0,0,512,512); for(let i=0;i<2600;i++){ g.fillStyle=`rgb(${i%2?255:0} ${i%2?255:0} ${i%2?255:0}/.05)`; g.fillRect(Math.random()*512,Math.random()*512,2,2); } g.fillStyle='#fdfcf8'; g.fillRect(46,0,420,256); const t=new THREE.CanvasTexture(c); t.colorSpace=THREE.SRGBColorSpace; t.wrapS=THREE.ClampToEdgeWrapping; t.wrapT=THREE.RepeatWrapping; t.repeat.set(1,2.6); t.anisotropy=8; return t;})();
const disc=new THREE.Mesh(new THREE.CircleGeometry(.86,96),new THREE.MeshBasicMaterial({map:tex})); disc.rotation.x=-Math.PI/2; const rim=new THREE.Mesh(new THREE.CylinderGeometry(.86,.86,.035,96,1,true),new THREE.MeshBasicMaterial({color:0x5d606b})); rim.position.y=-.0175;
const fall=new THREE.Mesh(new THREE.CircleGeometry(.86,96),new THREE.ShadowMaterial({opacity:.30,color:0x1c2a44})); fall.rotation.x=-Math.PI/2; fall.position.y=.0012; fall.receiveShadow=true; S.add(disc,rim,fall);

const orb=new OrbitControls(cam,cv); Object.assign(orb,{enableDamping:true,dampingFactor:.09,enablePan:false,minDistance:.85,maxDistance:6.4,minPolarAngle:28*D,maxPolarAngle:89*D,rotateSpeed:.8,autoRotateSpeed:1.5});
const BODY=new THREE.Vector3(0,.635,0), HEAD=new THREE.Vector3(0,1.085,.01); let far=4.4, glide=null, grow=1; const TALL={'만세':1.17};
/** zooming in always travels to the face, never to an arbitrary spot */
const aim=()=>{ const k=THREE.MathUtils.smoothstep(orb.getDistance(),1.05,far*.92*grow); return HEAD.clone().lerp(BODY,k); };
function place(az,el,dist){ const t=dist<1.6?HEAD:BODY, v=new THREE.Vector3(Math.sin(az*D)*Math.cos(el*D),Math.sin(el*D),Math.cos(az*D)*Math.cos(el*D)); return t.clone().addScaledVector(v,dist); }
function go(name,now){ const [az,el,close]=VIEWS[name], to=place(az,el,close?1.12:far*grow); state.spin=false; paint(); if(now||calm){ orb.target.copy(close?HEAD:BODY); cam.position.copy(to); return; } const s=new THREE.Spherical().setFromVector3(cam.position.clone().sub(orb.target)), e=new THREE.Spherical().setFromVector3(to.clone().sub(close?HEAD:BODY)); let d=e.theta-s.theta; d=Math.atan2(Math.sin(d),Math.cos(d)); glide={s,e,d,t:0}; }
function resize(){ const w=stage.clientWidth,h=stage.clientHeight,p=Math.min(devicePixelRatio||1,2); R.setPixelRatio(p); R.setSize(w,h,false); cam.aspect=w/h; const need=1.46/2/Math.tan(10*D), wide=.98/2/Math.tan(10*D)/cam.aspect, old=far; far=Math.min(orb.maxDistance,Math.max(need,wide)); cam.updateProjectionMatrix(); U.res.value.set(w*p,h*p); U.px.value=1.45*p*Math.max(.75,Math.min(1.25,h/800)); if(orb.getDistance()>1.7) cam.position.sub(orb.target).multiplyScalar(far/old).add(orb.target); }
new ResizeObserver(resize).observe(stage);
const lamp=()=>{ const a=+$('#light').value*D, e=44*D; U.L.value.set(Math.sin(a)*Math.cos(e),Math.sin(e),Math.cos(a)*Math.cos(e)); key.position.copy(key.target.position).addScaledVector(U.L.value,2.4); };
$('#light').addEventListener('input',lamp);

// ------------------------------------------------------------------ controls
const chip=(box,names,on,click)=>{ $(box).innerHTML=names.map(n=>`<button type="button" data-n="${n}">${n}</button>`).join(''); $(box).addEventListener('click',e=>{ const b=e.target.closest('button'); if(b){ click(b.dataset.n); paint(); } }); chips.push([box,on]); }, chips=[];
const paint=()=>{ for(const [box,on] of chips) for(const b of $(box).children) b.setAttribute('aria-pressed',!!on(b.dataset.n)); };
const TOG={'자동 회전':'spin','눈 깜빡임':'blink','시선 따라오기':'look','란도셀':'bag','외곽선':'line','명암':'shade','뼈대':'bone','와이어프레임':'wire'};
const wear=n=>{ state.face=n; state.mouth='표정대로'; sliders(true); blinkT=0; }, strike=n=>{ if(state.pose===n) return; hold(); state.pose=n; clock=0; };
chip('#faces',Object.keys(FACES),n=>state.face===n,wear);
chip('#mouths',Object.keys(MOUTHS),n=>state.mouth===n,n=>{ state.mouth=n; });
chip('#poses',Object.keys(POSES),n=>state.pose===n,strike);
chip('#opts',Object.keys(TOG),n=>state[TOG[n]],n=>{ state[TOG[n]]=!state[TOG[n]]; apply(); });
$('#views').innerHTML=Object.keys(VIEWS).map(n=>`<button type="button">${n}</button>`).join(''); $('#views').addEventListener('click',e=>{ if(!e.target.closest('button')) return; const n=e.target.textContent; if(n==='컨셉'){ strike('컨셉 포즈'); wear('방긋(컨셉)'); } go(n); });
$('#keys').innerHTML=Object.entries(KEYS).map(([k,n])=>`<label class="row" for="k-${k}"><span>${n}<small>${k}</small></span><input id="k-${k}" type="range" min="0" max="1" step=".01" value="0"></label>`).join('');
$('#keys').addEventListener('input',e=>{ state.manual[e.target.id.slice(2)]=+e.target.value; });
function sliders(reset){ if(reset) state.manual={}; for(const k in KEYS) $('#k-'+k).value=reset?(FACES[state.face][k]||0):(state.manual[k]??0); }
let G=null, helper=null, springs=null, blend=1, clock=0;
function apply(){ if(!G) return; for(const k in G.parts) for(const m of G.parts[k]){ const bag=k.startsWith('Randoseru'), l=k.endsWith('#line'); m.visible=(!bag||state.bag)&&(!l||(state.line&&!state.wire)); if(!l) m.material.wireframe=state.wire; } helper.visible=state.bone; U.flat.value=state.shade?0:1; fall.visible=!state.wire; orb.autoRotate=state.spin; }
const mouse=new THREE.Vector2(); let aimed=false; addEventListener('pointermove',e=>{ const b=cv.getBoundingClientRect(); aimed=true; mouse.set((e.clientX-b.left)/b.width*2-1,1-(e.clientY-b.top)/b.height*2); }); addEventListener('pointerup',e=>{ if(e.pointerType==='touch') aimed=false; });
cv.addEventListener('pointerdown',()=>{ glide=null; if(state.spin){ state.spin=false; orb.autoRotate=false; paint(); } });

// ------------------------------------------------------------------ frame
const cur={}, V=new THREE.Vector3(), Q=new THREE.Quaternion(), FEET=['LeftFoot','LeftToes','RightFoot','RightToes'], clamp=(v,a,b)=>Math.max(a,Math.min(b,v)), ease=x=>x*x*(3-2*x);
let feetRest=null, last=0, nextBlink=2, blinkT=-1, scroll=0, prevZ=null, talkT=0, talkKey='Mouth_A', talkAmp=.7;
// ---- changing pose: every joint turns the short way from where it was to where the new motion is right now
const was={q:{},p:new THREE.Vector3()}, now={q:{},p:new THREE.Vector3()};
function hold(){ if(!G) return; for(const n in now.q) (was.q[n]??=new THREE.Quaternion()).copy(now.q[n]); was.p.copy(now.p); blend=0; }
function settle(dt){ const hip=G.bones.Hips; if(blend<1) blend=calm?1:Math.min(1,blend+dt/.6); const k=ease(blend);
  if(k<1){ for(const n in was.q) G.bones[n].quaternion.slerpQuaternions(was.q[n],Q.copy(G.bones[n].quaternion),k); hip.position.lerpVectors(was.p,V.copy(hip.position),k); G.root.updateMatrixWorld(true); }
  for(const n in G.bones) if(!/^(Hair|Skirt)_/.test(n)) (now.q[n]??=new THREE.Quaternion()).copy(G.bones[n].quaternion); now.p.copy(hip.position); }
// ---- gaze: she looks at the pointer (or at the viewer); the eyes arrive first, then head and neck catch up. Angles stay inside what the lids allow.
const EYE={yaw:9.5,up:5.5,down:6}, gz={y:0,p:0,ey:0,ep:0,on:0,sy:0,sp:0,t:1}, ray=new THREE.Raycaster(), plane=new THREE.Plane(), at=new THREE.Vector3(), eyeAt=new THREE.Vector3();
function gaze(dt){
  const c=G.bones.UpperChest; eyeAt.copy(G.bones.LeftEye.getWorldPosition(V)).add(G.bones.RightEye.getWorldPosition(at)).multiplyScalar(.5);
  if(aimed){ ray.setFromCamera(mouse,cam); V.copy(cam.position).sub(eyeAt).normalize(); plane.setFromNormalAndCoplanarPoint(V,at.copy(eyeAt).addScaledVector(V,.5)); if(!ray.ray.intersectPlane(plane,at)) at.copy(cam.position); } else at.copy(cam.position);
  V.copy(at).sub(eyeAt).applyQuaternion(c.getWorldQuaternion(Q).multiply(chest0).invert()); let y=Math.atan2(V.x,V.z)/D, p=-Math.atan2(V.y,Math.hypot(V.x,V.z))/D;
  const behind=THREE.MathUtils.smoothstep(Math.abs(y),95,130), on=state.look?1-behind:0; gz.on+=(on-gz.on)*Math.min(1,dt*6); y=clamp(y,-62,62); p=clamp(p,-26,24);
  gz.y+=(y*gz.on-gz.y)*Math.min(1,dt*5); gz.p+=(p*gz.on-gz.p)*Math.min(1,dt*5);
  if(!calm&&(gz.t-=dt)<0){ gz.t=.7+Math.random()*2.6; const far=Math.random()<.3?1:.45; gz.sy=(Math.random()*2-1)*5*far; gz.sp=(Math.random()*2-1)*2.2*far; }                    // little glances while idle
  const hy=clamp(gz.y*.80,-46,46), hp=clamp(gz.p*.74,-17,15), ty=state.look?(y*gz.on-hy):gz.sy, tp=state.look?(p*gz.on-hp):gz.sp, q=1-Math.exp(-dt*22); gz.ey+=(clamp(ty,-EYE.yaw,EYE.yaw)-gz.ey)*q; gz.ep+=(clamp(tp,-EYE.up,EYE.down)-gz.ep)*q;
  const nd=NOD[state.face]||STILL; for(let i=0;i<3;i++) nod[i]+=(nd[i]*(1-.6*gz.on)-nod[i])*(calm?1:Math.min(1,dt*4.5));
  G.add('UpperChest',0,hy*.10,0); G.add('Neck',hp*.30+nod[0]*.35,hy*.28+nod[1]*.35,nod[2]*.35); G.add('Head',hp*.70+nod[0]*.65,hy*.62+nod[1]*.65,nod[2]*.65); for(const n of ['LeftEye','RightEye']) G.add(n,gz.ep,gz.ey,0); G.root.updateMatrixWorld(true);
}
let chest0=null; const nod=[0,0,0];
// ---- face: every shape eases in and out (no jumps, no overshoot); lids move first, brows and mouth follow
const vel={}, RATE=k=>/^(Eye_|Blink|Iris)/.test(k)?17:k.startsWith('Brow_')?13:k==='Cheek_Puff'?10:12;
function glideKey(k,b,dt){ const w=calm?60:RATE(k)*(state.mouth==='말하기'&&k.startsWith('Mouth_')?2:1), x=cur[k]||0, v=vel[k]||0, d=x-b, e=Math.exp(-w*dt), c=(v+w*d)*dt; cur[k]=b+(d+c)*e; vel[k]=(v-w*c)*e; if(Math.abs(cur[k]-b)<.002&&Math.abs(vel[k])<.02){ cur[k]=b; vel[k]=0; } }
// a relaxed blink: quick to close, a moment shut, slower to open
const BLINK_T=.34, lidCurve=t=>t<.09?ease(t/.09):t<.12?1:Math.pow(Math.max(0,1-(t-.12)/(BLINK_T-.12)),2);
let life=0, blinkAmp=1;
function face(dt){
  const want={...FACES[state.face]}, m=MOUTHS[state.mouth]; if(m){ for(const k in want) if(k.startsWith('Mouth_')) delete want[k]; if(m==='talk'){ talkT-=dt; if(talkT<0){ talkT=.09+Math.random()*.11; const v=['Mouth_A','Mouth_I','Mouth_U','Mouth_E','Mouth_O',null]; talkKey=v[Math.random()*6|0]; talkAmp=.4+Math.random()*.45; } if(talkKey) want[talkKey]=talkAmp; } else want[m]=1; }
  Object.assign(want,state.manual); const shut=SHUT.some(k=>(want[k]||0)>.4);
  if(state.blink&&!calm&&!shut&&blinkT<0){ nextBlink-=dt; if(nextBlink<0){ nextBlink=Math.random()<.14?.10:1.9+Math.random()*3.6; blinkAmp=Math.random()<.12?.8:1; blinkT=0; } }
  for(const k in KEYS) glideKey(k,want[k]||0,dt);
  const w={...cur}; if(blinkT>=0){ blinkT+=dt; if(blinkT>=BLINK_T||calm) blinkT=-1; else { const b=blinkAmp*lidCurve(blinkT), room=1-Math.min(1,Math.max(w.Eye_Smile,w.Blink)); w.Blink=Math.max(w.Blink,b*room*(1-Math.max(w.Eye_Smile_L,w.Eye_Smile_R,w.Blink_L,w.Blink_R))); for(const k of OPEN) w[k]*=1-b; } }
  const drop=Math.max(0,gz.ep)/EYE.down, lift=Math.max(0,-gz.ep)/EYE.up, open=1-Math.max(...SHUT.map(k=>w[k])); w.Eye_Half=Math.min(1,w.Eye_Half+.22*drop*open*(1-w.Eye_Wide)); w.Eye_Wide=Math.min(1,w.Eye_Wide+.25*lift*open*(1-w.Eye_Half));           // lids follow the eyeball
  // a living face is never frozen: lids, brows and the corners of a closed mouth drift by a hair
  if(!calm){ life+=dt; const a=.5+.5*Math.sin(life*.61+1.7*Math.sin(life*.23)), b=.5+.5*Math.sin(life*.47+2.1+1.3*Math.sin(life*.31)), closed=1-Math.min(1,Object.keys(w).reduce((s,k)=>s+(k.startsWith('Mouth_')?w[k]:0),0)); w.Eye_Half=Math.min(1,w.Eye_Half+.07*a*Math.max(0,open)*(1-w.Eye_Wide)); w.Brow_Up=Math.min(1,w.Brow_Up+.07*b*(1-w.Brow_Angry)*(1-w.Brow_Sad)); w.Mouth_Smile+=.09*b*closed; }
  G.expr(w);
}
function step(dt){
  clock+=calm?0:dt; G.pose(POSES[state.pose](clock)); settle(dt); gaze(dt); face(dt);
  // ---- keep the lower foot on the ground
  const y=FEET.map(n=>G.bones[n].getWorldPosition(V).clone()); let d=1e9,low=0; y.forEach((v,i)=>{ const q=v.y-feetRest[i]; if(q<d){ d=q; low=i; } });
  G.lift((HOP[state.pose]?HOP[state.pose](clock)*blend:0)-d);
  if(state.pose==='걷기'){ if(prevZ) scroll+=Math.max(0,prevZ[low].z-y[low].z); prevZ=y; tex.offset.y=-(scroll*2.6/1.72)%1; } else prevZ=null;      // the floor moves with the planted foot
  if(calm) springs.still(); else springs.update(dt);
}
function frame(t){ requestAnimationFrame(frame); const dt=Math.min(.05,(t-last)/1000||.016); last=t; tick(dt); }
function tick(dt,draw=true){ if(!G) return; step(dt);
  if(glide){ glide.t=Math.min(1,glide.t+dt/.7); const k=1-(1-glide.t)**3,{s,e,d}=glide, r=s.radius+(e.radius-s.radius)*k; cam.position.setFromSphericalCoords(r,s.phi+(e.phi-s.phi)*k,s.theta+d*k); const tg=HEAD.clone().lerp(BODY,THREE.MathUtils.smoothstep(r,1.05,far*.92)); orb.target.copy(tg); cam.position.add(tg); if(glide.t>=1) glide=null; }
  const want=TALL[state.pose]||1, ng=calm?want:grow+(want-grow)*Math.min(1,dt*3.5); if(ng!==grow){ if(!glide&&orb.getDistance()>1.7) cam.position.sub(orb.target).multiplyScalar(ng/grow).add(orb.target); grow=ng; BODY.y=.635+(grow-1)*.36; }     // raised arms need head room
  if(!glide){ const n=aim(), off=n.clone().sub(orb.target).multiplyScalar(.25); orb.target.add(off); cam.position.add(off); }
  orb.update(dt); if(draw) R.render(S,cam); }

loadGirl('girl.glb',e=>{ const mb=e.loaded/1048576; $('#msg').textContent=`모델 불러오는 중 ${mb.toFixed(1)}MB`; $('#bar').style.width=Math.min(97,mb/9.91*100)+'%'; }).then(g=>{
  G=g; S.add(G.root); helper=new THREE.SkeletonHelper(G.root); helper.material.depthTest=false; helper.material.vertexColors=false; helper.material.color.set(0xff3b6b); helper.material.linewidth=2; S.add(helper); G.root.updateMatrixWorld(true); feetRest=FEET.map(n=>G.bones[n].getWorldPosition(V).y); chest0=G.bones.UpperChest.getWorldQuaternion(new THREE.Quaternion()).invert(); springs=new Spring(G);
  resize(); lamp(); go('컨셉',true); state.spin=!calm; sliders(true); blinkT=-1; apply(); paint(); const tri=G.meshes.reduce((a,m)=>a+m.geometry.index.count/3,0); $('#info').textContent=`삼각형 ${Math.round(tri).toLocaleString()}개, 뼈 ${Object.keys(G.bones).length}개, 블렌드셰이프 ${Object.keys(G.morphs[0].morphTargetDictionary).length}개, 텍스처 5장`;
  $('#wait').remove(); window.viewer={state,tick,G,cam,orb,go,apply,paint,R,POSES,resize,gz,mouse,aim:v=>{aimed=v},setPixels:(w,h)=>{U.res.value.set(w,h);U.px.value=1.45}}; requestAnimationFrame(frame);
}).catch(e=>{ console.error(e); $('#msg').textContent='모델을 불러오지 못했어요. 새로고침해 주세요.'; });
paint();
