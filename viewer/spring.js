import * as THREE from './lib/three.module.min.js';
// Small spring-bone solver for the ponytail, side locks and skirt (the same idea as Dynamic Bone / VRM spring bones).
const CHAINS=[
  {names:n=>`Hair_Tail_0${n}`,count:5,stiff:62,drag:.09,grav:1.5},
  {names:n=>`Hair_LockL_0${n}`,count:4,stiff:95,drag:.14,grav:.8},
  {names:n=>`Hair_LockR_0${n}`,count:4,stiff:95,drag:.14,grav:.8},
  ...[1,2,3,4,5,6,7,8].map(k=>({names:n=>`Skirt_0${k}_${'AB'[n-1]}`,count:2,stiff:150,drag:.2,grav:.4}))];
const a=new THREE.Vector3(),b=new THREE.Vector3(),q=new THREE.Quaternion(),pq=new THREE.Quaternion(),rq=new THREE.Quaternion();
export class Spring{
  constructor(G){ this.G=G; this.J=[]; this.acc=0;
    for(const c of CHAINS) for(let n=1;n<=c.count;n++){ const bone=G.bones[c.names(n)], kid=n<c.count?G.bones[c.names(n+1)]:null; if(!bone) continue;
      const tip=kid?kid.position.clone():bone.position.clone().applyQuaternion(bone.quaternion.clone().invert()).multiplyScalar(.9), head=bone.getWorldPosition(new THREE.Vector3()), len=bone.localToWorld(tip.clone()).distanceTo(head), axis=tip.clone().normalize();
      const tail=bone.localToWorld(tip.clone()); this.J.push({bone,axis,len,tail,prev:tail.clone(),c,rest:G.rest[bone.name].q}); } }
  reset(){ for(const j of this.J){ j.bone.getWorldPosition(a); j.bone.getWorldQuaternion(q); j.tail.copy(j.axis).applyQuaternion(q).multiplyScalar(j.len).add(a); j.prev.copy(j.tail); } }
  /** no motion at all (reduced-motion setting): every swinging bone keeps its modelled angle */
  still(){ for(const j of this.J) j.bone.quaternion.copy(j.rest); this.G.root.updateMatrixWorld(true); }
  update(dt){ this.acc=Math.min(.1,this.acc+dt); const h=1/90; let n=0; while(this.acc>=h){ this.acc-=h; n++; } for(let i=0;i<Math.max(1,n);i++) this.sub(n?h:0); }
  sub(h){ for(const j of this.J){ const {bone,c}=j; bone.parent.updateWorldMatrix(false,false); bone.parent.getWorldQuaternion(pq); bone.position; a.copy(bone.position).applyMatrix4(bone.parent.matrixWorld); rq.copy(pq).multiply(j.rest); b.copy(j.axis).applyQuaternion(rq);           // where the bone would like to point
      if(h){ const vx=(j.tail.x-j.prev.x)*(1-c.drag),vy=(j.tail.y-j.prev.y)*(1-c.drag),vz=(j.tail.z-j.prev.z)*(1-c.drag), s=c.stiff*h*h; j.prev.copy(j.tail); const wx=a.x+b.x*j.len,wy=a.y+b.y*j.len,wz=a.z+b.z*j.len; j.tail.x+=vx+(wx-j.tail.x)*s; j.tail.y+=vy+(wy-j.tail.y)*s-c.grav*h*h*j.len*4; j.tail.z+=vz+(wz-j.tail.z)*s; }
      const d=j.tail.clone().sub(a).normalize(), ang=Math.acos(Math.min(1,Math.max(-1,d.dot(b)))); if(ang>.9) d.lerp(b,1-.9/ang).normalize(); j.tail.copy(a).addScaledVector(d,j.len); q.setFromUnitVectors(b,d).multiply(rq); bone.quaternion.copy(pq.invert().multiply(q)); bone.updateMatrix(); bone.matrixWorld.multiplyMatrices(bone.parent.matrixWorld,bone.matrix); } }
}
