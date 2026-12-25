// Poses are functions of time returning rotations in degrees about the character's own axes: x = nod forward, y = turn to her left, z = tilt to her right.
// 'Bone~' turns a bone about its own axes, 'Left@'/'Right@' place a wrist by IK (metres on the resting body) and '#' aims fingers and palm.
export const mix=(...L)=>{ const o={}; for(const b of L) for(const k in b) o[k]=o[k]&&!/[@#%]/.test(k)?o[k].map((v,i)=>v+(b[k][i]||0)):b[k]; return o; };
export const curl=(side,c,th)=>{ const o={}, m=side==='Left'?1:-1; for(const f in c) ['Proximal','Intermediate','Distal'].forEach((j,i)=>o[`${side}${f}${j}~`]=[-c[f]*[66,84,48][i],0,0]); if(th){ o[side+'ThumbProximal~']=[th[0],0,th[1]*m]; o[side+'ThumbIntermediate~']=[th[2],0,0]; o[side+'ThumbDistal~']=[th[3],0,0]; } return o; };
const {sin,cos,PI,max,abs}=Math;
/** smooth periodic curve through evenly spaced keys */
const cyc=(K,p)=>{ const n=K.length, x=((p%1)+1)%1*n, i=Math.floor(x), t=x-i, g=j=>K[(j%n+n)%n], a=g(i-1),b=g(i),c=g(i+1),d=g(i+2); return .5*(2*b+(c-a)*t+(2*a-5*b+4*c-d)*t*t+(3*b-a-3*c+d)*t*t*t); };
export const SOFT={Index:.14,Middle:.20,Ring:.25,Little:.27}, softHand=s=>curl(s,SOFT,[-6,0,-8,-8]);
const breathe=(t,k=1)=>{ const s=sin(t*1.75)*k; return {Spine:[.35*s,0,0],Chest:[-.8*s,0,0],UpperChest:[-.6*s,0,0],LeftShoulder:[0,0,.9*s],RightShoulder:[0,0,-.9*s],Neck:[.5*s,0,0],Head:[.5*s,0,0]}; };
const gaze=(t,k=1)=>({Head:[1.2*k*sin(t*.61),(3.0*sin(t*.37)+1.5*sin(t*.83))*k,1.2*k*sin(t*.53)],Neck:[0,1.2*k*sin(t*.37),0]});
// weight on her left leg, right knee loose
const STAND={_move:[.008,0,0],Hips:[1.5,-3,2.6],Spine:[-1,2,-2.4],Chest:[-1,1.5,-1.6],Neck:[1,1,.6],Head:[0,1,1.8],
  LeftUpperLeg:[-1.5,3,-1.2],LeftLowerLeg:[1.5,0,0],LeftFoot:[-1,8,-1.0],RightUpperLeg:[-10,-9,-5.2],RightLowerLeg:[17,0,0],RightFoot:[-8,-9,2.4]};
const ARMS={LeftShoulder:[0,0,-2],RightShoulder:[0,0,2],LeftUpperArm:[5,0,-17],RightUpperArm:[3,0,18.5],LeftLowerArm:[-17,0,-6],RightLowerArm:[-19,0,6],'LeftLowerArm~':[0,18,0],'RightLowerArm~':[0,-18,0],LeftHand:[-4,0,-3],RightHand:[-4,0,3],...softHand('Left'),...softHand('Right')};
const LARM=Object.fromEntries(Object.entries(ARMS).filter(([k])=>k.startsWith('Left')));
export const POSES={
  '서 있기':t=>mix(STAND,ARMS,breathe(t),gaze(t)),
  // the drawing: body and head turned a little to her right, weight on the right leg, left knee in and heel up
  '컨셉 포즈':t=>mix({_move:[-.010,0,0],Hips:[1,-9,-2.2],Spine:[-1,1,1.4],Chest:[-1,1,1.0],Neck:[0,1,1.6],Head:[0,1.5,4.6],LeftShoulder:[0,0,1],RightShoulder:[0,0,-1],LeftUpperArm:[-2,0,-7],RightUpperArm:[-2,0,3],LeftLowerArm:[-10,0,3],RightLowerArm:[-7,0,-3],LeftHand:[-2,0,22],RightHand:[-2,0,-17],
    LeftUpperLeg:[-7,-21,-3.2],LeftLowerLeg:[31,0,0],LeftFoot:[7,17,0],LeftToes:[-22,0,0],RightUpperLeg:[-1,4,1.6],RightLowerLeg:[2,0,0],RightFoot:[-1,-4,.6],...curl('Left',{Index:.02,Middle:.08,Ring:.14,Little:.12},[4,-4,0,0]),...curl('Right',{Index:.02,Middle:.08,Ring:.14,Little:.12},[4,-4,0,0])},breathe(t),gaze(t,.6)),
  '끈 잡기':t=>mix(STAND,breathe(t),gaze(t),{Head:[0,2,2],'Left@':[.150,.862,.100,.75,-1,-.35],'Right@':[-.150,.862,.100,-.75,-1,-.35],'Left#':[-.62,.72,-.18,-.35,-.1,-1],'Right#':[.62,.72,-.18,.35,-.1,-1],...curl('Left',{Index:.55,Middle:.6,Ring:.64,Little:.66},[-8,0,-22,-30]),...curl('Right',{Index:.55,Middle:.6,Ring:.64,Little:.66},[-8,0,-22,-30])}),
  '걷기':t=>{ const T=t*.98, leg=(p,S,m)=>({[S+'UpperLeg']:[-cyc([24,20,8,-6,-17,-12,8,24,27,25],p),2*m,-1.2*m],[S+'LowerLeg']:[cyc([4,15,11,5,7,30,60,58,28,6],p),0,0],[S+'Foot']:[cyc([-13,0,3,5,14,30,16,-2,-9,-13],p)*1,5*m,0],[S+'Toes']:[-cyc([0,0,0,2,20,26,4,0,0,0],p),0,0]}), w=2*PI*T, s=sin(w+.55), c=cos(w+.55), arm=(p,S,m)=>{ const q=cyc([-21,-19,-11,0,11,20,21,14,3,-11],p); return {[S+'UpperArm']:[-q*1.0+2,0,-15.5*m],[S+'LowerArm']:[-18-max(0,q)*1.1,0,-5*m],[S+'LowerArm~']:[0,20*m,0],[S+'Hand']:[-3,0,-3*m]}; };
    return mix(leg(T,'Left',1),leg(T+.5,'Right',-1),arm(T,'Left',1),arm(T+.5,'Right',-1),softHand('Left'),softHand('Right'),{_move:[-.007*sin(w-.3),0,0],Hips:[3,-5*c,-2.6*sin(w-.2)],Spine:[1,4*c,1.6*sin(w-.2)],Chest:[0,5*c,1.2*sin(w-.2)],UpperChest:[0,2*c,0],Neck:[-1.5,-2.5*c,0],Head:[-2+1.3*cos(2*w),-3*c,-.6*sin(w)]}); },
  '손 흔들기':t=>{ const s=sin(t*7.2), k=.5-.5*cos(Math.min(1,t/.5)*PI); return mix(STAND,LARM,breathe(t),{RightShoulder:[0,0,-7],Spine:[0,0,1.2],Head:[0,2,-5+1.2*s],Neck:[0,0,-1.5],'Right@':[-.205+.022*s,1.045,.085,-.8,-1,-.25],'Right#':[-.10+.34*s,1,.08,.05,0,1],...curl('Right',{Index:.03,Middle:.05,Ring:.08,Little:.06},[8,-6,0,0])}); },
  '브이':t=>mix(STAND,LARM,breathe(t),gaze(t,.4),{RightShoulder:[0,0,-4],Head:[0,1,-6],Neck:[0,0,-2],Spine:[0,0,1.5],'Right@':[-.128,.972,.118,-.9,-1,-.1],'Right#':[.10,1,.12,.12,-.1,1],...curl('Right',{Ring:1,Little:1},[-34,16,-34,-44]),'RightIndexProximal~':[-3,0,15],'RightMiddleProximal~':[-3,0,-15]}),
  '만세':t=>{ const p=t*3.9, b=abs(sin(p)), k=max(0,1-3.2*b); return mix({Hips:[3*k,0,0],Spine:[-2,0,0],Chest:[-4,0,0],Neck:[-2,0,0],Head:[-5+4*k,0,2.5*sin(p*.5)],LeftShoulder:[0,0,11],RightShoulder:[0,0,-11],'Left@':[.185,1.285+.012*b,.030,.9,-.1,-.6],'Right@':[-.185,1.285+.012*b,.030,-.9,-.1,-.6],'Left#':[.16,1,.05,-.15,0,1],'Right#':[-.16,1,.05,.15,0,1],LeftUpperLeg:[-4-15*k-8*b,4,3],RightUpperLeg:[-4-15*k-8*b,-4,-3],LeftLowerLeg:[8+30*k+30*b,0,0],RightLowerLeg:[8+30*k+30*b,0,0],LeftFoot:[-4-15*k+24*b,4,-2],RightFoot:[-4-15*k+24*b,-4,2]},curl('Left',{Index:.02,Middle:.04,Ring:.07,Little:.05},[8,-6,0,0]),curl('Right',{Index:.02,Middle:.04,Ring:.07,Little:.05},[8,-6,0,0])); },
  '기본(A포즈)':()=>({})};
export const HOP={'만세':t=>.05*abs(sin(t*3.9))};
