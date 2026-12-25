"""Humanoid skeleton (Unity-friendly names) and analytic skin weights. All positions are final T units."""
from core import *
import body, outfit, bag, hair, face2d as fd, face_parts as fp
from assemble import body_tf, head_tf, hand_tf, bag_tf, HEAD0, WZ
b=lambda *p: body_tf(np.array(p,float)); h=lambda *p: head_tf(np.array(p,float)+HEAD0)
SHJ=b(37,-3,478); ELJ=b(*body.EL); WRJ=hand_tf(body.WR)
def fingers():
    out={}
    for k,(J,r) in body.JO.items(): out[k]=hand_tf(body.hand_world(J))
    return out
FJ=fingers()
def bones():
    """name -> (head, tail, parent)"""
    B={}
    def add(n,a,c,p): B[n]=(np.array(a,float),np.array(c,float),p)
    hip=b(0,4,302); sp=b(0,3.5,336); ch=b(0,2,382); uc=b(0,0,432); nk=np.array([0,-2.5,497.]); hd=np.array([0,1.5,526.]); ht=np.array([0,3.,632.])
    add('Hips',hip,sp,None); add('Spine',sp,ch,'Hips'); add('Chest',ch,uc,'Spine'); add('UpperChest',uc,nk,'Chest'); add('Neck',nk,hd,'UpperChest'); add('Head',hd,ht,'Neck')
    M=np.array([-1.,1,1])
    for S,m in (('Left',np.ones(3)),('Right',M)):
        sc=b(9,-3,484); add(S+'Shoulder',sc*m,SHJ*m,'UpperChest'); add(S+'UpperArm',SHJ*m,ELJ*m,S+'Shoulder'); add(S+'LowerArm',ELJ*m,WRJ*m,S+'UpperArm'); hx=hand_tf(body.hand_world(np.array([20,0,0.]))); add(S+'Hand',WRJ*m,hx*m,S+'LowerArm')
        for k,J in FJ.items():
            seg=('Proximal','Intermediate','Distal'); par=S+'Hand'
            for i in range(3): n=f'{S}{k}{seg[i]}'; add(n,J[i]*m,J[i+1]*m,par); par=n
        ul=b(29.6,8.5,290); kn=b(27.6,8.0,190); an=b(29.1,-2.6,50); to=b(32.0,38,11); te=b(34.0,66,9); add(S+'UpperLeg',ul*m,kn*m,'Hips'); add(S+'LowerLeg',kn*m,an*m,S+'UpperLeg'); add(S+'Foot',an*m,to*m,S+'LowerLeg'); add(S+'Toes',to*m,te*m,S+'Foot')
        c_=fp.EYE_C; add(S+'Eye',h(*c_)*m,h(c_[0],c_[1]+14,c_[2])*m,'Head')      # pivot = centre of the eyeball
    # hair chains
    S=catmull(hair.SPINE,400); us=[.02,.20,.40,.60,.80,.985]; P=[h(*S[int(u*399)]) for u in us]; par='Head'
    for i in range(5): add(f'Hair_Tail_{i+1:02d}',P[i],P[i+1],par); par=f'Hair_Tail_{i+1:02d}'
    for nm,sp_ in (('Hair_LockL',[(39.4,26.5,2),(40,22,-11),(39,20,-25),(38,19.5,-38),(37.2,19.5,-50)]),('Hair_LockR',[(-40.2,25.5,2),(-41,21.5,-11),(-40.7,19.2,-25),(-40.2,19,-38),(-39.6,19,-49)])):
        par='Head'
        for i in range(4): add(f'{nm}_{i+1:02d}',h(*sp_[i]),h(*sp_[i+1]),par); par=f'{nm}_{i+1:02d}'
    # skirt chains
    for k in range(8):
        a=np.pi/2+k*np.pi/4; q=[body_tf(outfit.dress_base(np.array(z),np.array(a))) for z in (334.,300.,262.)]; add(f'Skirt_{k+1:02d}_A',q[0],q[1],'Hips'); add(f'Skirt_{k+1:02d}_B',q[1],q[2],f'Skirt_{k+1:02d}_A')
    add('Bag',bag_tf(np.array([0,bag.PF,470.])),bag_tf(np.array([0,bag.PF-40,470.])),'UpperChest')
    return B
BONES=bones()
def add_w(W,n,w): W[n]=W.get(n,0)+w
def spine_w(z,f=None):
    """soft partition of the torso chain by height"""
    ks=['Hips','Spine','Chest','UpperChest','Neck']; cut=[BONES[k][0][2] for k in ks[1:]]; bl=[13,14,14,7]; s=[smooth(c-w,c+w,z) for c,w in zip(cut,bl)]; W={'Hips':1-s[0],'Spine':s[0]*(1-s[1]),'Chest':s[1]*(1-s[2]),'UpperChest':s[2]*(1-s[3]),'Neck':s[3]}; return W
def seg_t(P,a,c): d=c-a; L=np.linalg.norm(d); return ((P-a)@(d/L)),L
def arm_w(P,side,base,member):
    """blend from the torso weights into clavicle / upper arm / forearm / hand"""
    m=np.array([side,1,1.]); S='Left' if side>0 else 'Right'; Q=P*m; t1,L1=seg_t(Q,SHJ,ELJ); t2,L2=seg_t(Q,ELJ,WRJ); d1=(ELJ-SHJ)/L1; d2=(WRJ-ELJ)/L2; bis=norm(d1+d2); te=(Q-ELJ)@bis; el=smooth(-13,13,te); wr=smooth(-6,6,(Q-WRJ)@d2); arm=smooth(-12,24,t1)*member
    cl=np.clip(smooth(8,34,Q[:,0])*smooth(440,478,Q[:,2])*.75,0,1)*(1-arm); W={k:v*(1-arm)*(1-cl) for k,v in base.items()}
    add_w(W,S+'Shoulder',(1-arm)*cl); add_w(W,S+'UpperArm',arm*(1-el)); add_w(W,S+'LowerArm',arm*el*(1-wr)); add_w(W,S+'Hand',arm*el*wr); return W
def leg_w(P,side,hipblend=True):
    m=np.array([side,1,1.]); S='Left' if side>0 else 'Right'; Q=P*m; ul,kn,an=BONES['LeftUpperLeg'][0],BONES['LeftLowerLeg'][0],BONES['LeftFoot'][0]; k=smooth(-12,12,kn[2]-Q[:,2]); a=smooth(-7,8,an[2]+1-Q[:,2]); hp=smooth(ul[2]-20,ul[2]+16,Q[:,2])*.85 if hipblend else 0*k
    W={}; add_w(W,'Hips',hp); add_w(W,S+'UpperLeg',(1-hp)*(1-k)); add_w(W,S+'LowerLeg',(1-hp)*k*(1-a)); add_w(W,S+'Foot',(1-hp)*k*a); return W
def merge(parts): # parts: list of (mask, W)
    n=len(parts[0][0]); out={}
    for mk,W in parts:
        for k,v in W.items(): a=out.setdefault(k,np.zeros(n)); a[mk]+=np.broadcast_to(v,(n,))[mk] if len(np.atleast_1d(v))==n else v
    return out
def torso_cloth(P,pre,E):
    """sleeve or body? decided by the distance to the armhole crease, so the side of the body stays put when the arm goes up"""
    from scipy.spatial import cKDTree
    Q=np.c_[np.abs(pre[:,0]),pre[:,1:]]; s,q,d,r,L=outfit.arm_param(Q); ar=r-outfit.RAD(np.clip(s,-.4,1.3)); td=outfit.torso_d(Q); g=ar-td; k=(g[E[:,0]]*g[E[:,1]]<=0)&(np.maximum(np.abs(ar),np.abs(td))[E].max(1)<9)&(s[E].min(1)>-.25); X=(Q[E[k,0]]+Q[E[k,1]])/2; dc,i=cKDTree(X).query(Q); top=smooth(432,472,X[i,2]); sd=np.where(g<0,dc,-dc); mem=smooth(-lerp(5.,12.,top),lerp(8.,16.,top),sd)*(s>-.1); base=spine_w(P[:,2]); base['UpperChest']=base['UpperChest']+base.pop('Neck'); W={}
    for sd in (1,-1):
        k=(pre[:,0]>=0) if sd>0 else (pre[:,0]<0); w=arm_w(P,sd,base,mem)
        for n,v in w.items(): W.setdefault(n,np.zeros(len(P)))[k]+=v[k]
    return W
_card=None
def like_cardigan(P,ms):
    """copy weights from the nearest cardigan surface point (straps ride on it)"""
    from scipy.spatial import cKDTree
    global _card
    if _card is None: c=[m for m in ms if m.name=='Cardigan'][0]; n0=c.tag['nv']; _card=(cKDTree(c.V[:n0]),{k:v[:n0] for k,v in cardigan_w(c).items()})
    tr,W=_card; d,i=tr.query(P,k=8); w=1/np.maximum(d,1.5)**2; w/=w.sum(1,keepdims=True); return {k:(v[i]*w).sum(1) for k,v in W.items()}
_strap={}
def strap_w(P,ms,sd,rigid):
    """leather straps: weights live on the centre line, are smoothed along it, and are shared by everything mounted on the strap"""
    from scipy.spatial import cKDTree
    if sd not in _strap:
        C=[];f=[]
        for m in ms:
            if m.name in('Bag_Strap_'+('L' if sd>0 else 'R'),'Bag_StrapLow_'+('L' if sd>0 else 'R')): n=len(m.V)//9; C.append(m.V[:n*9].reshape(n,9,3).mean(1)); f.append(m.pre[:n*9,1].reshape(n,9).mean(1))
        C=np.concatenate(C); f=np.concatenate(f); W=like_cardigan(C,ms); k=list(W); B=np.stack([W[n] for n in k],1); base=spine_w(C[:,2]); base['UpperChest']=base['UpperChest']+base.pop('Neck')
        for j,n in enumerate(k):      # the band is stiffer than the cloth: part of the arm's pull is dropped
            if 'Arm' in n: q=B[:,j]*.35; B[:,j]-=q; 
            else: q=None
            if q is not None:
                for a,v in base.items(): B[:,k.index(a)]+=q*v
        d=np.linalg.norm(C[:,None]-C[None],axis=2); K=np.exp(-.5*(d/11.)**2); B=(K@B)/K.sum(1,keepdims=True); bg=smooth(-26,-42,f); B=np.c_[B*(1-bg)[:,None],bg]; _strap[sd]=(cKDTree(C),k+['Bag'],B)
    tr,k,B=_strap[sd]; Q=np.repeat(P.mean(0,keepdims=True),len(P),0) if rigid else P; d,i=tr.query(Q,k=2); w=1/np.maximum(d,.05); w/=w.sum(1,keepdims=True); R=(B[i]*w[...,None]).sum(1); return {n:R[:,j] for j,n in enumerate(k)}
def cardigan_w(m):
    """the lining is an exact offset of the outer cloth, so it must move with exactly the same weights"""
    import scipy.sparse as sp
    n0=m.tag['nv']; f=m.F[:m.tag['nouter']]; e=np.concatenate([f[:,[i,(i+1)%4]] for i in range(4)]); W=torso_cloth(m.V[:n0],m.pre[:n0],e); e=np.vstack([e,e[:,::-1]]); A=sp.csr_matrix((np.ones(len(e)),(e[:,0],e[:,1])),shape=(n0,n0)); A.data[:]=1; A=sp.diags(1/np.asarray(A.sum(1)).ravel())@A
    k=list(W); B=np.stack([W[n] for n in k],1)
    for _ in range(7): B=.5*B+.5*(A@B)          # cloth: no abrupt change of influence, so the armpit folds softly
    B/=B.sum(1,keepdims=True); i=m.tag['inner_of']; return {n:np.r_[B[:,j],B[i,j]] for j,n in enumerate(k)}
def skirt_w(P,pre):
    z=pre[:,2]; a=np.arctan2(pre[:,1]-5.0,pre[:,0]); base=spine_w(P[:,2]); base['UpperChest']=base['UpperChest']+base.pop('Neck'); s1=smooth(338,306,z); s2=smooth(312,284,z); W={k:v*(1-s1) for k,v in base.items()}
    # three skirt chains nearest in angle (cosine lobes), plus a share that simply follows the thighs
    # share that follows the thigh: tuned numerically so that the cloth clears the leg from -45 to +90 degrees without any physics
    ad=np.degrees(np.arctan2(pre[:,1]-5.0,np.abs(pre[:,0]))); I=np.interp; zf=[262,280,292,305,320,336]; front=I(z,zf,[.74,.73,.66,.50,.18,.0]); side=I(z,zf,[.36,.34,.26,.16,.05,0]); back=I(z,zf,[.48,.45,.32,.16,.04,0]); F=smooth(2,46,ad); K=smooth(-8,-42,ad); leg=side*(1-F)*(1-K)+front*F+back*K; rem=s1*(1-leg)
    lob=np.stack([np.clip(np.cos(np.angle(np.exp(1j*(a-(np.pi/2+k*np.pi/4))))*.999),0,1)**10 for k in range(8)],1); lob/=lob.sum(1,keepdims=True)
    for k in range(8): add_w(W,f'Skirt_{k+1:02d}_A',rem*lob[:,k]*(1-s2)); add_w(W,f'Skirt_{k+1:02d}_B',rem*lob[:,k]*s2)
    lf=smooth(-26,26,pre[:,0]); add_w(W,'LeftUpperLeg',s1*leg*lf); add_w(W,'RightUpperLeg',s1*leg*(1-lf)); return W
def hand_w(m):
    L=m.tag['local'] if m.name.endswith('_L') else m.tag['local']; side='Left' if m.name.endswith('_L') else 'Right'; W={}; n=len(L); D=[]; N=[]; seg=('Proximal','Intermediate','Distal')
    for k,(J,r) in body.JO.items():
        for i in range(3): a,c=J[i],J[i+1]; d=c-a; t=np.clip(((L-a)@d)/(d@d),0 if i else -.15,1); D.append(np.linalg.norm(L-a-t[:,None]*d,axis=1)/r[i]); N.append(f'{side}{k}{seg[i]}')
    D=np.stack(D,1); fin=np.zeros((n,15)); 
    for fi,(k,(J,r)) in enumerate(body.JO.items()):
        d1=norm(J[1]-J[0]); d2=norm(J[2]-J[1]); d3=norm(J[3]-J[2]); t0=(L-J[0])@d1; t1=(L-J[1])@norm(d1+d2); t2=(L-J[2])@norm(d2+d3); root=smooth(-3.2,3.6,t0) if k!='Thumb' else smooth(-3.0,6.0,t0); j1=smooth(-2.0,2.0,t1); j2=smooth(-1.8,1.8,t2); fin[:,fi*3]=root*(1-j1); fin[:,fi*3+1]=root*j1*(1-j2); fin[:,fi*3+2]=root*j1*j2
    # which finger does a vertex belong to
    dm=np.stack([D[:,i*3:i*3+3].min(1) for i in range(5)],1); g=np.exp(-(dm-dm.min(1,keepdims=True))*5.0); g/=g.sum(1,keepdims=True); near=smooth(2.3,1.25,dm.min(1)); 
    tot=np.zeros(n)
    for fi in range(5):
        for i in range(3): w=fin[:,fi*3+i]*g[:,fi]*near; add_w(W,N[fi*3+i],w); tot+=w
    wr=smooth(-7,4,L[:,0]); add_w(W,side+'Hand',(1-tot)*wr); add_w(W,side+'LowerArm',(1-tot)*(1-wr)); return W
def head_w(P):
    zc=523-.40*(P[:,1]-2); hd=smooth(-9,9,P[:,2]-zc); base=spine_w(P[:,2]); base={k:v*(1-hd) for k,v in base.items()}; base['Head']=hd; 
    # shoulders of the neckline ride with the clavicles a little
    for sd,S in ((1,'Left'),(-1,'Right')): c=.35*smooth(20,42,P[:,0]*sd)*smooth(470,488,P[:,2])*(1-hd); base['UpperChest']=base['UpperChest']-np.minimum(c,base['UpperChest']); base[S+'Shoulder']=c
    return base
def chain(P,names,pts,parent='Head',soft=.35):
    """distribute along a polyline chain"""
    pts=np.array(pts); seg=np.diff(pts,axis=0); L=np.linalg.norm(seg,axis=1); cum=np.r_[0,np.cumsum(L)]; best=np.full(len(P),1e9); s=np.zeros(len(P))
    for i in range(len(seg)): t=np.clip(((P-pts[i])@seg[i])/(L[i]**2),0,1); d=np.linalg.norm(P-pts[i]-t[:,None]*seg[i],axis=1); k=d<best; best[k]=d[k]; s[k]=cum[i]+t[k]*L[i]
    return s,cum
def chain_w(s,cum,names,parent='Head',rootsoft=8.):
    W={}; e=[smooth(c-w,c+w,s) for c,w in [(0.0+rootsoft*.6,rootsoft)]+[(cum[i],min(cum[i]-cum[i-1],cum[min(i+1,len(cum)-1)]-cum[i])*.45) for i in range(1,len(names))]]; add_w(W,parent,1-e[0]); 
    for i,n in enumerate(names): add_w(W,n,e[i]*(1-(e[i+1] if i+1<len(names) else 0)))
    return W
def weights(m,ms):
    P=m.V; n=m.name; one=np.ones(len(P)); sd=1 if n.endswith('_L') else -1; S='Left' if sd>0 else 'Right'
    if n=='Face_Skin': return head_w(P)
    if n.startswith('Eye_Light'): return {S+'Eye':one*.55,'Head':one*.45}      # the highlight belongs to the light, so it only half follows the eye and never slips under the lid
    if n.startswith('Eye_Iris'): return {S+'Eye':one}
    if n.startswith(('Face_','Eye_','Brow_','Acc_','Hair_Cap','Hair_Under','Hair_Bangs','Hair_Side','Hair_Stray')): return {'Head':one}
    if n=='Hair_Tail': nm=[f'Hair_Tail_{i+1:02d}' for i in range(5)]; s,c=chain(P,nm,[BONES[k][0] for k in nm]+[BONES[nm[-1]][1]]); return chain_w(s,c,nm,rootsoft=5.)
    if n in('Hair_LockL','Hair_LockR'): nm=[f'{n}_{i+1:02d}' for i in range(4)]; s,c=chain(P,nm,[BONES[k][0] for k in nm]+[BONES[nm[-1]][1]]); up=smooth(BONES[nm[0]][0][2]+3,BONES[nm[0]][0][2]-5,P[:,2]); W=chain_w(s,c,nm,rootsoft=6.); W={k:v*up for k,v in W.items()}; add_w(W,'Head',1-up); return W
    if n.startswith('Body_Leg'): return leg_w(P,sd)
    if n.startswith('Body_Shorts'):
        lf=smooth(-7,7,P[:,0]); u=BONES['LeftUpperLeg'][0][2]; hp=smooth(u-20,u+16,P[:,2]); return {'Hips':hp,'LeftUpperLeg':(1-hp)*lf,'RightUpperLeg':(1-hp)*(1-lf)}
    if n.startswith('Body_Hand'): return hand_w(m)
    if n.startswith('Sock'): return leg_w(P,sd,False)
    if n.startswith('Shoe'):
        if n.startswith(('Shoe_Laces','Shoe_Tongue','Shoe_Eyelets','Shoe_HeelTab')): t=smooth(34,52,m.pre[:,1])*.6*smooth(34,26,m.pre[:,2]); return {S+'Foot':1-t,S+'Toes':t}
        t=smooth(27,49,m.pre[:,1]); a=smooth(47,58,m.pre[:,2])*.35*(1-t); return {S+'Foot':(1-t)-a,S+'Toes':t,S+'LowerLeg':a}
    if n=='Dress': return skirt_w(P,m.pre)
    if n.startswith('Dress_Strap'): return {'UpperChest':.7*one,S+'Shoulder':.3*one}
    if n=='Cardigan': return cardigan_w(m)
    if n=='Cardigan_Hem': return {k:v for k,v in spine_w(P[:,2]).items() if k!='Neck'}
    if n.startswith('Cardigan_Cuff'): wr=smooth(-9,9,(P*[sd,1,1]-WRJ)@norm(WRJ-ELJ))*.75; return {S+'LowerArm':1-wr,S+'Hand':wr}
    if n=='Cardigan_Buttons': return like_cardigan(P,ms)
    if n.startswith('Charm_'): return strap_w(P,ms,1,n not in('Charm_Cord','Charm_Tassel'))
    if n.startswith(('Bag_Strap','Bag_Keeper','Bag_Buckle','Bag_RingTab','Bag_Rivet_','Bag_Ring_')):
        if n.startswith('Bag_Strap'): c=P.copy(); q=len(P)//9*9; c[:q]=np.repeat(P[:q].reshape(-1,9,3).mean(1),9,0); return strap_w(c,ms,sd,False)
        return strap_w(P,ms,sd,True)
    if n.startswith('Bag_'): return {'Bag':one}
    raise KeyError(n)
def pack(W,n,limit=4):
    names=list(W); A=np.stack([np.broadcast_to(np.asarray(W[k],float),(n,)) for k in names],1).clip(0); o=np.argsort(-A,1)[:,:limit]; B=np.zeros_like(A); np.put_along_axis(B,o,np.take_along_axis(A,o,1),1); B[B<.004]=0; B/=np.maximum(B.sum(1,keepdims=True),1e-9); return names,B
if __name__=='__main__':
    print(len(BONES),'bones'); [print(k,np.round(v[0],1),v[2]) for k,v in list(BONES.items())[:24]]
