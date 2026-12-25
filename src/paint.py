"""Hand-painted style textures, generated from the design's own colours and line work."""
from core import *
from uvpack import *
import pickle, cv2, sys
import face2d as fd, head as fd_head, body, outfit, bag, hair
from face_parts import FOLD as fp_FOLD, MARK as fp_MARK
from assemble import *
HX=lambda h: np.array([int(h[i:i+2],16) for i in (1,3,5)],float)/255
def mix(a,b,k): k=np.asarray(k)[...,None] if np.ndim(k)==np.ndim(a)-1 else k; return a+(b-a)*k
def vnoise(x,y=0.,seed=0):
    x=np.asarray(x,float); y=np.broadcast_to(np.asarray(y,float),x.shape); xi=np.floor(x).astype(np.int64); yi=np.floor(y).astype(np.int64); fx=x-xi; fy=y-yi; fx=fx*fx*(3-2*fx); fy=fy*fy*(3-2*fy)
    def h(a,b): n=(a*374761393+b*668265263+seed*1442695041)&0xffffffff; n=((n^(n>>13))*1274126177)&0xffffffff; return ((n^(n>>16))&0xffff)/65535.
    return (h(xi,yi)*(1-fx)+h(xi+1,yi)*fx)*(1-fy)+(h(xi,yi+1)*(1-fx)+h(xi+1,yi+1)*fx)*fy
def segdist(X,Z,a,b):
    a=np.asarray(a,float);b=np.asarray(b,float);d=b-a;t=np.clip(((X-a[0])*d[0]+(Z-a[1])*d[1])/(d@d),0,1); return np.hypot(X-a[0]-t*d[0],Z-a[1]-t*d[1]),t
def polydist(X,Z,P):
    """distance to a polyline and the arclength fraction of the nearest point"""
    P=np.asarray(P,float); L=np.r_[0,np.cumsum(np.linalg.norm(np.diff(P,axis=0),axis=1))]; best=np.full(X.shape,1e9); fr=np.zeros(X.shape)
    for i in range(len(P)-1): d,t=segdist(X,Z,P[i],P[i+1]); k=d<best; best[k]=d[k]; fr[k]=((L[i]+t*(L[i+1]-L[i]))/L[-1])[k]
    return best,fr
line=lambda d,w,soft: 1-smooth(w/2-soft,w/2+soft,d)
class A: pass
# ---------------------------------------------------------------- skin
SK=HX('#fce3d2'); SK_SH=HX('#e9ab9b'); BLUSH=HX('#f8b6a5')
def p_face(a,m):
    L=a.P-HEAD0; x,f,z=L[...,0],L[...,1],L[...,2]; ax=np.abs(x); c=np.broadcast_to(SK,L.shape).copy(); fr=smooth(12,24,f)*(z<48); s=a.soft
    # cheeks: one wide, soft flush with a few faint pencil strokes
    c=mix(c,HX('#fbd3c3'),.55*np.exp(-((z+7)/15.)**2)*fr)      # the middle of the face is a little rosier than chin and forehead
    c=mix(c,HX('#f8b1a2'),.80*np.exp(-(((ax-23.6)/13.6)**2+((z+14.0)/9.0)**2))*fr)
    c=mix(c,HX('#f6c3ae'),.42*np.exp(-(((ax-24.5)/9.5)**2+((z+27.5)/5.2)**2))*fr)
    for p,q in fd.HATCH: q=np.array(p)+(np.array(q)-p)*.86; d,t=segdist(ax,z,p,q); c=mix(c,HX('#f3968a'),.40*line(d,.42,s)*np.sin(np.pi*np.clip(t,.05,.95))**.8*fr)
    # nose: barely-there warm tip and a tiny tick
    e=np.hypot(x/4.6,(z+11.4)/2.5); c=mix(c,HX('#f5bdad'),.36*np.exp(-e**3*1.1)*fr)
    d,t=polydist(x,z,fd.NOSE_MARK); c=mix(c,HX('#a4645a'),.72*line(d,.42*(1-.45*t),s)*fr)
    # warm rim around the eye
    d,t=polydist(ax,z,fd.curve(fd.EYE_UP,50)); c=mix(c,HX('#eba999'),.34*np.exp(-(d/1.8)**2)*fr); d,t=polydist(ax,z,fd.curve(fd.EYE_LOW,50)); c=mix(c,HX('#eea295'),.30*np.exp(-(d/1.0)**2)*fr)
    # dark lip line, so the mouth reads from a distance in every shape
    H=np.vstack([fd.MOUTH_HALF,(fd.MOUTH_HALF*[-1,1])[::-1]]); d,t=polydist(x,z,H); cn=1-smooth(6.2,8.4,ax)*smooth(-29.5,-25.5,z); c=mix(c,HX('#ee ac9e'.replace(' ','')),.14*np.exp(-(d/1.0)**2)*(f>30)*cn)
    # throat: one flat, crisp shade from the jaw line down, the way cel art does it (the ring position of a texel gives the jaw line exactly)
    gu,dg,gv,tz=m.tag['param']; th=np.interp(np.abs(a.uv[...,0]),gu,dg); t=np.interp(a.uv[...,1],gv,tz); T_=fd_head.HS.t; tj=T_[12]+np.interp(th,[0,30,45,60,75,90,100,108,116,124,132,180],[2.1,2.1,1.4,.2,-1.1,-2.3,-3.8,-6.3,-11.3,-17.3,-21.3,-23.3]); tl=T_[16]+np.interp(th,[0,25,50,80,120,180],[8.1,7.1,4.7,1.3,-1.9,-2.9]); e=max(.10,s*1.2)
    nk=smooth(tj-e,tj+e,t)*(1-smooth(tl-e*1.3,tl+e*1.3,t)); c=mix(c,HX('#dd998b'),.96*nk); c=mix(c,HX('#cc8174'),.42*nk*(1-smooth(0,9,t-tj))); jl=line(np.abs(t-tj),.42,s)*smooth(30,46,th)*(1-smooth(92,112,th)); c=mix(c,HX('#96504a'),.55*jl)
    # collar bones
    zc=-70.6+.055*(ax-3)-.0012*(ax-3)**2; d=np.abs(z-(zc-1.5)); w=smooth(3.2,6,ax)*(1-smooth(17,26,ax))*(f>4); c=mix(c,HX('#d39184'),.60*w*line(d,.5,s)); c=mix(c,HX('#eeb09f'),.40*w*np.exp(-((z-(zc-2.6))/1.8)**2)*(z<zc-1.2))
    c=mix(c,HX('#d9968a'),.34*smooth(.40,.90,a.ao)*smooth(T_[16]-3,T_[16]+5,t)); return c
def p_ear(a,m):
    v=a.uv[...,1]; u=a.uv[...,0]; ang=2*np.pi*u; r=np.clip(v*20/16.+1/17.,0,1.3); c=np.broadcast_to(SK,a.P.shape).copy(); ins=r<1.0; s=.02
    back=smooth(-.5,.7,-np.cos(ang)+.35*np.sin(ang)); fd_=1-smooth(-.05,.42,r*np.cos(ang)); c=mix(c,HX('#f4b7a7'),.80*(1-smooth(.62,.86,r))*ins*fd_); c=mix(c,HX('#e79c8c'),.8*np.exp(-((r-.74)/.075)**2)*back*ins); c=mix(c,HX('#d9877a'),.75*(1-smooth(.18,.42,np.hypot(r*np.cos(ang)+.10,r*np.sin(ang)+.04)))*ins)
    c=mix(c,HX('#93493f'),.85*line(np.abs(r-.80),.035,s)*smooth(.25,.6,back)*ins); c=mix(c,HX('#93493f'),.7*line(np.abs(r-.44-.05*np.sin(ang*2)),.035,s)*smooth(.1,.5,back)*ins); return mix(c,HX('#dd998b'),.80*(r>=1.03))
def p_leg(a,m):
    x,f,z=np.abs(a.P[...,0]),a.P[...,1],a.P[...,2]; cx,hw,cf,hd=[g(np.clip(z,56,299)) for g in body._leg]; ca=(x-cx)/hw; sa=(f-cf)/hd; fr=np.clip(sa,0,1); c=np.broadcast_to(HX('#fbdfd0'),a.P.shape).copy()
    c=mix(c,HX('#f3bfae'),.55*smooth(205,176,z)*(1-smooth(150,120,z)*.35)); c=mix(c,HX('#ee a493'.replace(' ','')),.70*np.exp(-((z-189)/9.5)**2-(ca/.62)**2)*fr**.6); c=mix(c,HX('#efb0a0'),.45*np.exp(-((z-90)/13)**2)); c=mix(c,HX('#eeb0a0'),.45*smooth(.55,1.0,np.abs(ca)))
    c=mix(c,HX('#efae9e'),.45*np.exp(-((z-188)/6)**2-(ca/.6)**2)*np.clip(-sa,0,1))
    for zz,xx,l,w,k in ((226,.10,8.5,.055,.75),(214,.14,3.0,.045,.55),(196,-.02,2.2,.10,.62),(191.5,.12,1.3,.06,.5),(163,.10,7.0,.045,.45)): c=mix(c,HX('#fffaf5'),.62*k*np.exp(-(((z-zz)/l)**2+((ca-xx)/w)**2)**1.4)*(sa>0))
    for zz,k,x0,w in ((183.0,.30,.05,.26),(180.6,.18,-.12,.16),(197.0,.16,-.05,.24)): c=mix(c,HX('#d98f80'),k*np.exp(-((z-zz-5.0*(ca-x0)**2*np.sign(zz-190))/.6)**2)*np.exp(-((ca-x0)/w)**4)*(sa>0))
    return mix(c,HX('#c98479'),.62*smooth(.22,.70,a.ao)*smooth(150,215,z)+.30*smooth(.3,.9,a.ao)*(z<150))
def p_hand(a,m):
    L=a.loc; c=np.broadcast_to(HX('#fbdccd'),L.shape).copy(); c=mix(c,HX('#f3b9a8'),.35*(L[...,2]<-1.5))
    for k,(J,r) in body.JO.items():
        tip=J[3]; d=np.linalg.norm(L-tip,axis=-1); c=mix(c,HX('#f0a595'),.62*np.exp(-(d/5.2)**2))
        for j in (1,2): d=np.linalg.norm(L-J[j],axis=-1); c=mix(c,HX('#f1ab9b'),.34*np.exp(-(d/3.0)**2))
        # nail
        dr=norm(J[3]-J[2]); up=np.array([0,0,1.]) if k!='Thumb' else norm(np.array([.1,-.35,.9])); up=norm(up-(up@dr)*dr); sd=np.cross(dr,up); q=L-(J[3]-dr*1.0); e=np.hypot((q@dr)/2.5,(q@sd)/(r[3]*.80)); on=((q@up)>r[3]*.35)&((q@up)<r[3]*1.9); c=mix(c,HX('#fbd3c6'),.9*(1-smooth(.85,1.0,e))*on); c=mix(c,HX('#c98074'),.75*line(np.abs(e-1.0),.16,.05)*on*((q@dr)<1.4))
    return mix(c,HX('#cf8a7d'),.55*smooth(.32,.85,a.ao))
# ---------------------------------------------------------------- eyes, lashes, mouth
def p_white(a,m):
    x=4+34*a.uv[...,0]; z=-15+30*a.uv[...,1]; c=np.broadcast_to(HX('#e1dddc'),x.shape+(3,)).copy(); d,t=polydist(x,z,fd.curve(fd.EYE_UP,50)); c=mix(c,HX('#b9afb3'),.80*(1-smooth(1.0,3.2,d))); d,t=polydist(x,z,fd.curve(fd.EYE_LOW,50)); return mix(c,HX('#d8dbe4'),.65*(1-smooth(.2,1.5,d)))
def p_iris(a,m):
    X=a.uv[...,0]*2-1; Y=a.uv[...,1]*2-1; r=np.hypot(X,Y); th=np.arctan2(Y,X); c=np.broadcast_to(HX('#2c2b31'),X.shape+(3,)).copy()
    c=mix(c,HX('#141318'),smooth(-.05,.55,Y)); c=mix(c,HX('#5c5b5f'),.92*smooth(.02,-.62,Y)*(1-smooth(.80,.99,r)))                      # dark under the lid, lighter glassy bowl below
    st=vnoise((th+np.pi)*6.0,0,3)*.65+vnoise((th+np.pi)*13,0,5)*.35; c=mix(c,HX('#7d7c80'),.40*smooth(.50,.82,st)*smooth(-.10,-.50,Y)*smooth(.28,.52,r)*(1-smooth(.74,.94,r))); c=mix(c,HX('#3a393e'),.34*smooth(.5,.22,st)*smooth(-.05,-.4,Y)*smooth(.28,.5,r)*(1-smooth(.78,.95,r)))
    c=mix(c,HX('#343858'),.50*np.exp(-(((X-.42)/.30)**2+((Y-.38)/.32)**2))); c=mix(c,HX('#0b0a0d'),.96*(1-smooth(.13,.27,np.hypot(X*1.06,(Y+.02)*.92)))); return mix(c,HX('#17161b'),.92*smooth(.80,.97,r))
def p_fringe(a,m):
    """short warm shade just under the fringe; its own layer, so it stays put when the eyes close"""
    L=a.P-HEAD0; x,z=L[...,0],L[...,2]; E=np.array(hair.BANGS); k=np.clip(np.searchsorted(E[:,1],x),0,len(E)-1); q=np.clip((x-E[k,0])/(E[k,1]-E[k,0]),0,1); zb=np.array([hair.bang_z(i) for i in range(len(E))])[k]; edge=zb-1.75-.55*np.sin(np.pi*q)**.7+4.2*smooth(10.5,17.0,np.abs(x+1.35))**1.6; e=max(.09,a.soft); al=.66*smooth(edge-e,edge+e,z)*(1-smooth(15.0,16.3,z)); return np.dstack([np.broadcast_to(HX('#e58f7e'),x.shape+(3,)),al])
def p_light(a,m): return np.broadcast_to(HX('#ffffff'),a.P.shape).copy()
def stroke(x,z,P,w0,w1,s,pw=1.0):
    d,t=polydist(x,z,np.asarray(P,float)); w=w0+(w1-w0)*t**pw; return 1-smooth(w/2-s,w/2+s,d)
def inside(x,z,P):
    from matplotlib.path import Path
    return Path(np.asarray(P)).contains_points(np.c_[x.ravel(),z.ravel()]).reshape(x.shape)
def p_lash(a,m):
    """soft-edged lash drawing with alpha, laid out in the front view of the open eye"""
    L=a.P-HEAD0; x,z=np.abs(L[...,0]),L[...,2]; s=.13; c=np.broadcast_to(HX('#17131a'),x.shape+(3,)).copy(); al=np.zeros(x.shape)
    if 'Fold' in m.name:
        d,t=polydist(x,z,catmull(fp_FOLD,40)); w=np.interp(t,[0,.12,.30,.60,1.0],[.30,.72,.70,.40,.12]); al=(1-smooth(w/2-.14,w/2+.14,d))*.82*(1-smooth(.50,1.0,t))*smooth(0,.05,t); return np.dstack([np.broadcast_to(HX('#9a5146'),x.shape+(3,)),al])
    if 'Lower' in m.name:
        d,t=polydist(x,z,catmull(fp_MARK,20)); w=.62*np.sin(np.pi*np.clip(t,0,1)); al=(1-smooth(w/2-.14,w/2+.14,d))*.90*smooth(.02,.2,t)*(1-smooth(.8,.98,t)); return np.dstack([np.broadcast_to(HX('#583230'),x.shape+(3,)),al])
    lid=fd.curve(fd.EYE_UP,90)[::-1]; d,t=polydist(x,z,lid); sd=np.where(inside(x,z,fd.EYE_HOLE),-d,d); th=np.interp(t,[0,.05,.14,.28,.45,.62,.76,.86,.93,.975,1.0],[.12,.45,1.0,1.65,2.0,2.10,2.0,1.45,.78,.25,-.05]); lo=-np.interp(t,[0,.10,.22,.34,.50,.70,.90,1.0],[.3,.6,1.15,1.15,.92,.85,.55,0])
    al=np.maximum(al,smooth(lo-.13,lo+.13,sd)*(1-smooth(th-s,th+s,sd))*smooth(.33,.40,t))
    wing=catmull(np.array([(28.4,7.35),(31.1,6.35),(33.7,4.95),(36.3,3.5)]),30); al=np.maximum(al,stroke(x,z,wing,2.25,.12,s,.85))
    fill=np.array([(30.0,6.4),(33.1,4.95),(35.8,3.6),(33.4,1.65),(31.45,-.75),(31.35,1.0),(31.1,3.0)]); fs=catmull(fill,60,True); dd,_=polydist(x,z,np.vstack([fs,fs[:1]])); q=np.where(inside(x,z,fs),dd,-dd); w=smooth(-s,s,q); c=mix(c,HX('#642829'),w*smooth(.45,2.1,polydist(x,z,wing)[0])*smooth(.0,.6,q+.2)); al=np.maximum(al,w*.97)
    al=np.maximum(al,stroke(x,z,catmull(np.array([(21.6,9.6),(22.7,10.9),(23.4,12.5)]),12),1.15,.10,s)); al=np.maximum(al,stroke(x,z,catmull(np.array([(28.6,7.8),(31.0,8.1),(33.4,8.7)]),12),1.25,.10,s))
    A_=catmull(np.array([(20.6,8.45),(17.6,7.55),(14.9,6.0),(12.7,4.0),(11.0,1.9)]),30); B_=catmull(np.array([(20.6,9.45),(17.6,9.05),(14.9,8.0),(12.6,6.45),(10.6,4.65)]),30)
    a_=stroke(x,z,A_,2.3,.24,s,1.0); b_=stroke(x,z,B_,2.2,.16,s,.95); ta=polydist(x,z,A_)[1]; tb=polydist(x,z,B_)[1]; g=inside(x,z,np.vstack([A_[:-4],B_[::-1][3:]]))*.66*(1-smooth(.60,1.0,ta)); red=np.maximum(smooth(.42,.95,ta)*(a_>=b_),smooth(.55,1.0,tb)*(b_>a_)); k=np.maximum(a_,b_)
    c=mix(c,HX('#5f2b29'),np.where(k>al,.95*red,0)); c=mix(c,HX('#8f4a42'),np.where(g>np.maximum(k,al),1.0,0)); al=np.maximum(np.maximum(al,k),g); return np.dstack([c,al])
def p_brow(a,m): return np.broadcast_to(HX('#2a2226'),a.P.shape).copy()
def p_mouth(a,m):
    v=a.uv[...,1]; return mix(np.broadcast_to(HX('#1e0c10'),v.shape+(3,)).copy(),HX('#301218'),smooth(.18,.60,v))
def p_tongue(a,m):
    X=a.uv[...,0]*2-1;Y=a.uv[...,1]*2-1; c=np.broadcast_to(HX('#bd7576'),X.shape+(3,)).copy(); c=mix(c,HX('#cf8c8b'),.55*np.exp(-((X/.5)**2+((Y+.25)/.45)**2))); return mix(c,HX('#8c4a50'),.6*smooth(.72,1.0,np.hypot(X,Y)))
def p_teeth(a,m): u,v=a.uv[...,0],a.uv[...,1]; c=np.broadcast_to(HX('#f8f4f1'),u.shape+(3,)).copy(); return mix(c,HX('#d9ccd0'),.6*smooth(.45,0,v))
# ---------------------------------------------------------------- hair
HB=HX('#222025'); HD=HX('#131216'); HL=HX('#837e8e'); HB2=HX('#2d3142')
def strands(q,l,seed,f=1.0):
    """streaks running along the lock: q across (T), l along (T)"""
    n=.5*vnoise(q*1.1*f,l*.012,seed)+.3*vnoise(q*2.6*f,l*.02,seed+3)+.2*vnoise(q*6.0*f,l*.03,seed+7); return n
def p_hair(a,m):
    L=a.P-HEAD0; x,f,z=L[...,0],L[...,1],L[...,2]; kind=m.tag.get('kind','lock'); sd=abs(hash_(m.uid))%997; ulen=m.tag.get('ulen',75.); 
    if kind=='cap':
        nc=m.tag['nc']; q=a.uv[...,0]*nc; cu=q-np.floor(q); t=a.uv[...,1]; qT=a.uv[...,0]*m.size[0]*(1-.75*t); l=t*75; n=strands(a.uv[...,0]*230,l,sd,1.0); edge=np.minimum(cu,1-cu)
        c=np.broadcast_to(HB,x.shape+(3,)).copy(); c=mix(c,HX('#302e36'),.70*smooth(.42,.75,n)); c=mix(c,HD,.80*smooth(.50,.25,n)); c=mix(c,HX('#0c0b0e'),.95*line(edge,.045,.03)*smooth(.03,.12,t)*(1-smooth(.86,.98,t))); c=mix(c,HD,.85*(1-smooth(.10,.42,t+.16*(n-.5)))); c=mix(c,HD,.6*smooth(.80,.98,t))
        b=.60+.10*(vnoise(a.uv[...,0]*46,0,sd+1)-.5)+.03*np.sin(a.uv[...,0]*70); w=.035+.045*vnoise(a.uv[...,0]*95,0,sd+2); ring=(1-smooth(w*.7,w*1.15,np.abs(t-b)))*smooth(.30,.55,vnoise(a.uv[...,0]*120,0,sd+9))*smooth(.02,.12,edge); vis=smooth(.18,.45,vnoise(a.uv[...,0]*9,0,sd+21)); c=mix(c,HL,.50*ring*(.25+.75*vis)); return c
    if kind=='under': return np.broadcast_to(HD,x.shape+(3,)).copy()
    u=a.uv[...,0]; v=a.uv[...,1]; ac=np.cos(2*np.pi*u); outer=(u<.5); wid=m.tag.get('wid',4.); q=ac*wid*.5; l=v*ulen; bg='Bangs' in m.name; n=strands(q+sd*3.1,l,sd,.75 if bg else 1.5 if wid<14 else 1.0); c=np.broadcast_to(HB,x.shape+(3,)).copy()
    c=mix(c,HX('#322f38'),(.50 if bg else .68)*smooth(.45,.75,n)); c=mix(c,HD,(.50 if bg else .75)*smooth(.48,.25,n)); fine=vnoise(q*(2.6 if bg else 4.2)+sd,l*.015,sd+31); c=mix(c,HX('#0d0c0f'),.55*smooth(.80,.92,fine)*(np.abs(ac)<.93)); c=mix(c,HD,.75*smooth(.80,1.0,np.abs(ac))); c=mix(c,HX('#121115'),.8*(~outer))
    if kind=='lock':
        # glossy ring near the crown, soft blue band lower down (both follow the strands raggedly)
        rag=(vnoise(q*1.5+sd,0,sd+5)-.5)*5.0+(vnoise(q*3.7+sd,0,sd+6)-.5)*2.5; zc=56.5-.0062*x*x; d=z-zc-rag*.55; band=smooth(-4.6,-3.2,d)*(1-smooth(1.8,4.2,d)); g=smooth(.33,.60,vnoise(q*2.1+sd,1.3,sd+8)); c=mix(c,HL,outer*band*(.22+.78*g)*.80); c=mix(c,HX('#b9b5c4'),outer*smooth(-4.0,-2.8,d)*(1-smooth(-1.6,.2,d))*g**1.5*.60)
        d2=z-(30-.0045*x*x)-rag*.5; b2=smooth(-6.5,-3.5,d2)*(1-smooth(1.5,6.0,d2)); c=mix(c,HB2,outer*b2*(.45+.45*g)); c=mix(c,HD,.55*smooth(.72,1.0,v)*(1-.35*g))
    elif kind=='tail':
        rag=(vnoise(q*1.3+sd,0,sd+5)-.5)*.05; d=v-.155-rag; band=(1-smooth(.022,.046,np.abs(d))); g=smooth(.35,.65,vnoise(q*2.0+sd,2.1,sd+8)); c=mix(c,HL,outer*band*g*.72); c=mix(c,HB2,outer*.55*smooth(.25,.55,v)*(.4+.6*smooth(.4,.7,n))); 
        for c0 in (.56,.78): d=v-c0-rag; c=mix(c,HX('#575b6e'),outer*(1-smooth(.018,.045,np.abs(d)))*g*.55)
    elif kind=='curl': c=mix(c,HB2,outer*.45*smooth(.45,.8,v)*(.4+.6*smooth(.4,.7,n))); d=v-.70; c=mix(c,HX('#5b5e70'),outer*(1-smooth(.02,.05,np.abs(d)))*.5)
    elif kind=='stray': c[:]=HX('#1c1b1f')
    return mix(c,HX('#0f0e11'),.35*smooth(.45,.95,a.ao))
def hash_(s): 
    h=2166136261
    for ch in s: h=((h^ord(ch))*16777619)&0xffffffff
    return h
# ---------------------------------------------------------------- clothes
D0=HX('#fbe2a3'); D1=HX('#f0cf8e'); D2=HX('#d9b06a'); DLN=HX('#a67b4b')
def p_dress(a,m):
    s=a.soft
    if 'Strap' in m.name: c=np.broadcast_to(D0,a.P.shape).copy(); return mix(c,D2,.6*smooth(.35,.9,a.ao))
    u=a.uv[...,0]%1.0; vz=476-a.uv[...,1]*214.; c=np.broadcast_to(D0,u.shape+(3,)).copy(); lining=a.uv[...,1]>1.006; ang=np.pi*2*u+.32; fr=np.sin(ang); per=lambda z: 2*np.pi*np.interp(z,[262,350,422,476],[68,52,33,27]); w=per(vz)
    side=smooth(.75,.15,np.abs(fr)*(fr>0)+0*(fr<=0)); c=mix(c,D1,.55*smooth(.82,.30,fr))
    # big folds: soft shade on one flank of every valley, crisp line fading upwards from the hem
    for i in range(outfit.NL):
        c0=outfit.LB[i]; du=(u-c0+.5)%1-.5; dT=du*w; top=[352,392,330,372,345,398,360,336,380,350,386,342][i]; h=smooth(top,top-52,vz)*(vz<422); sg=1 if i%2 else -1
        c=mix(c,D2,.62*h*np.exp(-np.clip(dT*sg,0,99)/(4.0+5*smooth(330,262,vz)))*(dT*sg>-.2)); c=mix(c,HX('#e8c37e'),.45*h*np.exp(-np.clip(-dT*sg,0,99)/2.6)*(dT*sg<=0)); c=mix(c,DLN,.88*h*line(np.abs(dT),.40+.55*smooth(340,262,vz),s))
        mid=(u-(c0+outfit.LW[i]*.5)+.5)%1-.5; c=mix(c,HX('#fdeab8'),.55*np.exp(-(mid*w/5.5)**2)*smooth(400,300,vz)*(vz<422))
    # gathers below and above the empire seam
    ng=outfit.NC//4; rg=np.random.default_rng(5); uk=np.interp(np.arange(ng+1)*4/outfit.NC*outfit.NL,np.arange(outfit.NL+1),outfit.LB); LN,UPN,LEAN=rg.uniform(16,60,ng),rg.uniform(9,26,ng),rg.uniform(-.05,.05,ng)
    ki=np.clip(np.searchsorted(uk,u)-1,0,ng-1); ki=np.where(u-uk[ki]>uk[ki+1]-u,ki+1,ki); du=u-uk[ki]; ki=ki%ng; dT=du*w; ln,up,lean=LN[ki],UPN[ki],LEAN[ki]
    b=422-vz; q=np.clip(b/ln,0,1); d=np.abs(dT-lean*b); on=(b>0)&(b<ln); c=mix(c,D2,on*.85*(1-q)**.8*np.exp(-(d/(1.5-.7*q))**2)); c=mix(c,DLN,on*.65*(1-q)**1.4*line(d,.55*(1-q)+.08,s))
    b=vz-422; q=np.clip(b/up,0,1); d=np.abs(dT-lean*3*b); on=(b>0)&(b<up); c=mix(c,D2,on*.80*(1-q)**.8*np.exp(-(d/(1.6-.8*q))**2)); c=mix(c,DLN,on*.50*(1-q)**1.4*line(d,.5*(1-q)+.08,s))
    c=mix(c,DLN,.85*line(np.abs(vz-422.2-.35*np.sin(u*300)),.75,s)); c=mix(c,D2,.45*np.exp(-((vz-419.5)/1.6)**2)); c=mix(c,D2,.45*np.exp(-((vz-425)/1.6)**2))
    # neckline trim with tiny puckers, stitched hem
    c=mix(c,DLN,.55*line(np.abs(vz-471.0),.45,s)); pk=vnoise(u*150,0,9); c=mix(c,D2,.6*smooth(.55,.8,pk)*smooth(461,470,vz)*(vz<471)); c=mix(c,DLN,.62*line(np.abs(vz-268.6),.42,s)*(.55+.45*(np.sin(u*w*2*np.pi/3.4)>-.55))); pk=vnoise(u*96,0,19); c=mix(c,D2,.42*smooth(.62,.85,pk)*(1-smooth(268,276,vz))); c=mix(c,HX('#f4d796'),.35*smooth(275,262,vz))
    c=mix(c,HX('#c39a5e'),.55*smooth(.28,.90,a.ao)*(~lining)); c=mix(c,HX('#caa262'),.85*lining); return c
C0_=HX('#f5f1ec'); C1_=HX('#ddd6d1'); C2_=HX('#b9b0ab'); CLN=HX('#8d8480')
def p_card(a,m):
    P=a.P; x,f,z=P[...,0],P[...,1],P[...,2]; ax=np.abs(x); s=a.soft; inner=a.face>=m.tag['nouter']; Q=np.stack([ax,f,z],-1).reshape(-1,3); sh=x.shape; ss,qq,dd,rr,L=outfit.arm_param(Q); an=outfit.arm_angle(Q,qq,dd); ar=rr-outfit.RAD(np.clip(ss,-.4,1.3)); td=outfit.torso_d(Q); fo=outfit.folds(Q,ss,an).reshape(sh); ss=ss.reshape(sh); an=an.reshape(sh); sl=((ar-td).reshape(sh)<-.3)&(ss>.06); edge=(ar-td).reshape(sh)
    c=np.broadcast_to(C0_,sh+(3,)).copy()
    # painted cloth folds on the sleeves
    c=mix(c,C1_,.85*sl*smooth(.25,1.5,-fo)); c=mix(c,C2_,.55*sl*smooth(1.0,2.1,-fo)); c=mix(c,HX('#fdfbf8'),.6*sl*smooth(.5,1.5,fo))
    for (s0,a0),(s1,a1),k in (((.40,2.75),(.53,1.75),.75),((.47,2.95),(.60,2.05),.8),((.55,2.9),(.67,2.15),.6),((.845,2.6),(.945,2.35),.7),((.86,1.55),(.948,1.42),.6),((.85,.35),(.945,.28),.7),((.865,-.85),(.948,-.80),.6),((.85,-2.0),(.945,-1.9),.6),((.16,2.7),(.30,2.0),.5)):
        dA=lambda q: (q+np.pi)%(2*np.pi)-np.pi; X=ss*L; Y=dA(an-(a0+a1)/2)*20.; d,t=segdist(X,Y,(s0*L,(a0-(a0+a1)/2)*20),(s1*L,(a1-(a0+a1)/2)*20)); wv=np.sin(np.pi*np.clip(t,.03,.97)); c=mix(c,C2_,.55*k*sl*np.exp(-(d/(2.2*wv+.2))**2)); c=mix(c,CLN,.42*k*sl*line(d,.5*wv,s))
    # armhole seam
    c=mix(c,CLN,.62*line(np.abs(edge+.3),.62,s*1.3)*(ss>.04)*(z>418)*smooth(418,434,z)); c=mix(c,C1_,.40*np.exp(-(np.clip(-edge,0,99)/3.2)**2)*(edge<.4)*(ss>.04)*smooth(420,440,z))
    tor=~sl; g=outfit.gap(z); de=ax-g; frn=(f>4)&tor
    # front placket, neck band
    c=mix(c,CLN,.70*line(np.abs(de-11.6),.55,s)*frn*(z<476)); nb=(np.hypot(ax/23.6,(f+.8)/17.2)-1)*18; c=mix(c,CLN,.62*line(np.abs(nb-5.2),.55,s)*(z>462)*tor*((f<14)|(de>1)))
    # button holes on the other side
    for zb in (463.,435.,406.,372.): c=mix(c,HX('#5d5450'),.9*frn*(x<0)*line(np.abs(z-zb),.62,s)*(1-smooth(2.6,3.0,np.abs(de-6.0)))); c=mix(c,C2_,.45*frn*(x>0)*np.exp(-(((z-zb+1.0)/3.6)**2+((de-6)/3.8)**2)**2))
    # welt pockets
    X=58.*np.arctan2(ax,f-4)-68.; Z=z-368.; r=np.radians(-22); px_=X*np.cos(r)-Z*np.sin(r); pz_=X*np.sin(r)+Z*np.cos(r); q=np.maximum(np.abs(px_)-2.3,np.abs(pz_)-12.5); c=mix(c,CLN,.62*line(np.abs(q),.5,s)*tor*(f>-6)); c=mix(c,C1_,.5*(q<0)*tor*(f>-6))
    # hanging folds, blousing above the rib
    n=vnoise(np.arctan2(f-4,x)*9+5,z*.012,4); c=mix(c,C1_,.62*tor*smooth(.56,.80,n)*smooth(455,395,z)); c=mix(c,C2_,.55*tor*smooth(.45,.8,vnoise(np.arctan2(f-4,x)*26,0,8))*smooth(346,329,z)); c=mix(c,CLN,.35*tor*line(np.abs(z-329.2),.8,s))
    c=mix(c,HX('#b1a8a3'),.46*smooth(.30,.95,a.ao)); return mix(c,HX('#cfc7c1'),.8*inner)
def p_rib(a,m):
    if 'Hem' in m.name: t=a.uvT[...,1]; v=a.uv[...,0]; outer=v<.5
    else: t=a.uv[...,0]*83.; v=a.uv[...,1]; outer=v<.72
    r=np.abs(((t/3.1)%1)-.5)*2; c=np.broadcast_to(HX('#f1ece7'),t.shape+(3,)).copy(); c=mix(c,HX('#cfc6c1'),.75*smooth(.62,.96,r)); c=mix(c,HX('#b1a7a2'),.42*smooth(.86,1.0,r)); c=mix(c,HX('#bdb3ae'),.62*smooth(.25,.85,a.ao)); return mix(c,HX('#c9c0ba'),.6*(~outer))
def p_button(a,m): return mix(np.broadcast_to(HX('#f6f3ef'),a.P.shape).copy(),HX('#b7aea9'),.55*smooth(.3,.8,a.ao)+.45*line(np.abs(a.uv[...,1]-.62),.16,.05))
def p_sock(a,m):
    z=a.P[...,2]; u=a.uv[...,0]*2*np.pi; c=np.broadcast_to(HX('#ebe5e0'),z.shape+(3,)).copy(); s=a.soft
    for (zc,tilt,ph,amp,wd) in ((75.5,2.2,.4,1.0,1.7),(70.4,3.0,2.6,1.15,1.9),(65.6,2.4,4.4,1.2,1.8),(60.6,3.2,1.2,1.3,2.0),(55.8,2.0,3.4,1.2,2.0)):
        zl=zc+tilt*np.sin(u+ph)*.5+.8*np.sin(2*u+ph*2); d=z-(zl-1.9); on=.35+.65*smooth(-.4,.7,np.cos(u-ph)); c=mix(c,HX('#c5bbb5'),.72*on*np.exp(-(d/1.15)**2)); c=mix(c,HX('#8d827d'),.62*smooth(.45,.95,on)*line(np.abs(d),.42,s))
    c=mix(c,HX('#8d827d'),.70*line(np.abs(z-79.7),.5,s)); rib=np.abs(((a.uv[...,0]*46)%1)-.5)*2; c=mix(c,HX('#d3cac4'),.5*smooth(.5,.95,rib)*(z>80)); return mix(c,HX('#a99e98'),.7*smooth(.2,.8,a.ao))
SH0=HX('#f7f4f0'); SH1=HX('#dcd4ce'); SLN=HX('#857a75')
def p_shoe(a,m):
    s=a.soft; c=np.broadcast_to(SH0,a.P.shape).copy()
    if m.name.startswith('Shoe_Upper'):
        u=a.uv[...,0]; v=a.uv[...,1]*19/14.; q=np.where(u>.5,u-1,u); aq=np.abs(q); X=aq*170; Y=v*62.; cl=np.zeros(u.shape)
        def st(pts,w=.62,k=.85):
            nonlocal c; d,t=polydist(X,Y,fd.curve(np.array(pts,float)*[170,62],36)); c=mix(c,SLN,k*line(d,w,s)); return d
        # toe cap, eyestay, side overlays, heel counter, collar
        toe=st([(0,.33),(.04,.325),(.09,.27),(.135,.17),(.165,.045)]); c=mix(c,SH1,.45*np.exp(-(toe/2.4)**2)*(Y>18)); st([(.0,.425),(.045,.425),(.078,.455),(.079,.60),(.072,.78),(.066,.93)]); st([(.13,.19),(.17,.36),(.20,.52),(.215,.70),(.21,.90)],.55,.7); st([(.17,.10),(.23,.27),(.30,.40),(.36,.47)],.55,.7); st([(.235,.27),(.262,.18),(.30,.10)],.45,.55); st([(.27,.33),(.30,.22),(.335,.13)],.45,.55)
        hc=st([(.33,.02),(.355,.22),(.395,.38),(.45,.45),(.5,.465)]); c=mix(c,SH1,.30*(aq>.36)*(v<.42)); st([(.21,.86),(.30,.80),(.40,.78),(.5,.80)],.55,.7); st([(.5,.02),(.5,.24),(.5,.46)],.4,.55); c=mix(c,SLN,.6*line(np.abs(v-1.0)*62,.6,s)); c=mix(c,SH1,.6*smooth(1.0,1.06,v)); c=mix(c,SH1,.45*np.exp(-(v*62/2.6)**2))
    elif m.name.startswith('Shoe_Tongue'): c=mix(c,SH1,.35); 
    c=mix(c,HX('#b3a8a2'),.66*smooth(.22,.80,a.ao)); return c
def p_sole(a,m):
    s=a.soft; v=a.uv[...,1]*10/8.; u=a.uv[...,0]; q=np.where(u>.5,u-1,u); aq=np.abs(q); z=a.P[...,2]; f=a.P[...,1]+1; c=np.broadcast_to(HX('#f1ece7'),z.shape+(3,)).copy(); c=mix(c,HX('#d3cac4'),.55*smooth(.30,.75,v))
    X=aq*170; Y=v*34; 
    for pts,w,k in (([(.0,.60),(.03,.52),(.07,.58),(.12,.44),(.20,.40),(.27,.52),(.33,.36),(.42,.34),(.5,.36)],.6,.8),([(.0,.30),(.06,.27),(.14,.22),(.24,.26),(.34,.18),(.5,.17)],.45,.45)): d,t=polydist(X,Y,fd.curve(np.array(pts)*[170,34],40)); c=mix(c,SLN,k*line(d,w,s))
    c=mix(c,HX('#8f847e'),.6*line(np.abs((aq*170+3)%11-5.5),.6,s)*smooth(.62,.72,v)*(1-smooth(.80,.86,v))); c=mix(c,HX('#bfb4ad'),.75*(v>.86)); return mix(c,HX('#a89d97'),.5*smooth(.3,.85,a.ao))
def p_lace(a,m): return mix(np.broadcast_to(HX('#fbf9f6'),a.P.shape).copy(),HX('#b9afa9'),.70*smooth(.25,.75,a.ao))
def p_shorts(a,m):
    c=mix(np.broadcast_to(HX('#41424e'),a.P.shape).copy(),HX('#2c2c37'),.8*smooth(.10,.6,a.ao)); return mix(c,HX('#33343f'),.8*gauss(a.P[...,2]-272.6,.45))
# ---------------------------------------------------------------- bag and small things
R0=HX('#a82c36'); R1=HX('#821d26'); R2=HX('#571016'); RH=HX('#dc8a8a'); ST=HX('#eccfc6'); RLN=HX('#4a0d13')
def dash(t,p=3.0,duty=.62): return smooth(.0,.08,(t/p)%1)*(1-smooth(duty,duty+.08,(t/p)%1))
def leather(P,sc=.35,seed=0): return vnoise(P[...,0]*sc+P[...,1]*sc*.7,P[...,2]*sc,seed)*.6+vnoise(P[...,0]*sc*2.7+P[...,1]*sc*2,P[...,2]*sc*2.7,seed+2)*.4
def p_red(a,m):
    k=m.tag.get('kind'); s=a.soft; dk=m.mat=='red2'; base=HX('#a52a34') if dk else R0; c=np.broadcast_to(base,a.P.shape).copy(); n=leather(a.P,.055); c=mix(c,R1,.20*smooth(.50,.85,n)); c=mix(c,HX('#c4454c'),.18*smooth(.5,.2,n))
    if k=='flap':
        X,S=a.uvT[...,0],a.uvT[...,1]; L=m.tag['L']; ax=np.abs(X); d=np.minimum(bag.HWX-ax,L-S); c=mix(c,R1,.55*np.exp(-(d/2.4)**2)); c=mix(c,ST,.80*line(np.abs(d-4.4),.62,s)*dash(np.where(bag.HWX-ax<L-S,S,X)))
        # raised centre panel
        r=6.; ix=46.5; ib=L-31.; qx=ax-(ix-r); qy=S-(ib-r); dd=np.where((qx>0)&(qy>0),np.hypot(np.maximum(qx,0),np.maximum(qy,0))-r,np.maximum(ax-ix,S-ib)); c=mix(c,RLN,.75*line(np.abs(dd),.75,s)*(S>14)); c=mix(c,ST,.55*line(np.abs(dd-1.7),.45,s)*dash(np.where(qy>0,X,S))*(S>14)); c=mix(c,R1,.45*np.exp(-(np.clip(dd,0,99)/2.6)**2)*(dd>0)); c=mix(c,R1,.35*np.exp(-(np.clip(-dd,0,99)/3.0)**2)*(dd<=0))
        # soft window-light sheen across the shoulder of the flap, like the sheet
        wv=1.5*np.sin(X*.05+.6)+1.2*np.sin(X*.13); sh_=smooth(33,38,S+wv)*(1-smooth(52,58,S-wv*.8)); c=mix(c,RH,.36*sh_*(1-smooth(48,54,ax))); c=mix(c,R1,.45*smooth(L*.55,L,S)); c=mix(c,HX('#c23c45'),.35*np.exp(-((S-92)/26)**2-(X/34)**2))
    elif k=='strap':
        W=m.tag['W']; per=m.tag['per']; u,vv=a.uvT[...,0],a.uvT[...,1]; top0=per[4]; mid=(per[4]+per[8])/2; X=mid-u; onT=(u>per[4]-.05)&(u<per[8]+.05); half=(per[8]-per[4])/2; d=half-np.abs(X); c=mix(c,R1,.50*np.exp(-(np.clip(d,0,99)/1.5)**2)*onT); c=mix(c,ST,.92*onT*line(np.abs(d-1.9),.52,s)*dash(vv,2.6)); 
        g=vv/m.tag['L']; 
        if 'Low' not in m.name: c=mix(c,RH,.60*onT*np.exp(-((g-.235)/.055)**2-((X+1.0)/(half*.62))**2)); c=mix(c,HX('#c84a50'),.45*onT*np.exp(-((g-.62)/.16)**2-(X/(half*.7))**2)); c=mix(c,R2,.45*smooth(.80,1.0,g))
        else:
            for h in (.16,.28,.40): c=mix(c,R2,.95*onT*(1-smooth(.75,1.1,np.hypot(X,vv-h*m.tag['L']))))
        c=mix(c,HX('#e6d8c4'),1.0*(~onT)*(u<per[3]+.2))      # cream underside
    elif k in('body','pocket'):
        P=a.P; f=P[...,1]-bag.PF; z=P[...,2]; side=np.abs(P[...,0])>47 if k=='body' else np.abs(P[...,0])>44.5
        if k=='body':
            for ff in (-30.5,-15.5): c=mix(c,RLN,.72*side*line(np.abs(f-ff),.62,s)*(z<436)); c=mix(c,R1,.45*side*np.exp(-((f-ff-1.8)/1.6)**2)*(z<436))
            zt=463+3.5*np.sin((f+46)/46*np.pi); c=mix(c,RLN,.6*side*line(np.abs(z-zt+6),.6,s)); c=mix(c,ST,.62*side*line(np.abs(z-zt+7.6),.45,s)*dash(f)); c=mix(c,ST,.62*side*line(np.abs(f+43.3),.45,s)*dash(z)); 
            for cx in (-44,-2): r=np.hypot((f-cx)/13.,(z-441)/12.); c=mix(c,RLN,.55*side*line(np.abs(r-1)*12,.6,s)*(z>441)*(z<455)*0+.55*side*line(np.abs(r-1)*12,.6,s)*(z>441))
        c=mix(c,R1,.55*smooth(400,350,z)); 
    if k in('plain',) and 'Tab' in m.name+'' : c=mix(c,R1,.25)
    return mix(c,R2,(.30 if k=='strap' else .66)*smooth(.35,.92,a.ao))
def p_lining(a,m):
    c=np.broadcast_to(HX('#efe4d2'),a.P.shape).copy(); c=mix(c,HX('#d9c8ae'),.4*smooth(.5,.8,leather(a.P,.3,5))); 
    if m.tag.get('kind')=='pad': 
        x=np.abs(a.P[...,0]); z=a.P[...,2]; q=np.maximum(np.abs(x-22)-14,np.abs(z-412)-46); c=mix(c,HX('#b09a7c'),.6*line(np.abs(q),.6,a.soft)); c=mix(c,HX('#d3c1a6'),.35*(q<0))
    return mix(c,HX('#a78f74'),.72*smooth(.2,.8,a.ao))
def p_metal(a,m):
    N=a.N; g=.5+.5*N[...,2]; b=vnoise(a.uvT[...,1]*.35+hash_(m.uid)%50,a.uvT[...,0]*.2,3); c=mix(np.broadcast_to(HX('#aeb6c0'),N.shape).copy(),HX('#f2f5f8'),.85*smooth(.62,.88,g)); c=mix(c,HX('#59606c'),.80*smooth(.42,.12,g)); return mix(c,HX('#6d7480'),.4*smooth(.6,.85,b))
def p_pom(a,m):
    if 'Tie' in m.name: c=np.broadcast_to(HX('#edbd52'),a.P.shape).copy(); return mix(c,HX('#b07a2c'),.6*smooth(.3,.8,a.ao))
    c0=a.P.reshape(-1,3).mean(0) if False else (np.array([15.5,-13.,83.]) if m.name.endswith('A') else np.array([32.,-17.,79.5]))+HEAD0; d=norm(a.P-c0); lat=d[...,2]; n=vnoise(d[...,0]*9+20,d[...,1]*9+d[...,2]*7+40,3); n2=vnoise(d[...,0]*22+20,d[...,2]*22+d[...,1]*17+40,8); c=np.broadcast_to(HX('#f3cd66'),d.shape).copy(); c=mix(c,HX('#fbe9a6'),.95*smooth(.05,.65,lat+.45*(n-.5)+.12*d[...,1])*smooth(.35,.6,n2)); c=mix(c,HX('#d79c3b'),.85*smooth(.0,-.7,lat+.5*(n-.5))); return mix(c,HX('#b27b2d'),.40*smooth(.62,.86,n2)*(1-.5*smooth(0,.6,lat)))
def p_clip(a,m): c=np.broadcast_to(HX('#f7de5a'),a.P.shape).copy(); g=.5+.5*a.N[...,2]; c=mix(c,HX('#fff3a6'),.7*smooth(.6,.9,g)); return mix(c,HX('#c99a2c'),.7*smooth(.45,.2,g))
def p_alarm(a,m):
    if m.tag.get('kind')!='alarm': return mix(np.broadcast_to(HX('#f3dd86') if 'Button' not in m.name else HX('#f8eec2'),a.P.shape).copy(),HX('#b08a3a'),.5*smooth(.3,.8,a.ao))
    q=a.P-m.tag['c']; t=q@m.tag['t']; b=q@m.tag['b']; n=q@m.tag['n']; c=np.broadcast_to(HX('#efd571'),q.shape).copy(); c=mix(c,HX('#f9ecae'),.85*np.exp(-(((t+4)/3.6)**2+((b-1.8)/2.6)**2))*(n>0)); c=mix(c,HX('#c79b3d'),.65*smooth(.5,1.05,np.hypot(t/8.6,b/6.4))); c=mix(c,HX('#8a6420'),.8*line(np.abs(np.hypot(t+1.6,b)-3.1),.42,a.soft)*(n>0)); 
    for k in range(3): c=mix(c,HX('#8a6420'),.75*line(np.abs(t-3.6-k*1.25),.42,a.soft)*(np.abs(b)<2.4-.35*k)*(n>0))
    return c
PAINT={'light':p_light,'fringe':p_fringe,'iris':p_iris,'eyewhite':p_white,'lash':p_lash,'brow':p_brow,'mouth':p_mouth,'tongue':p_tongue,'teeth':p_teeth,'hair':p_hair,'dress':p_dress,'cardigan':p_card,'rib':p_rib,'button':p_button,'sock':p_sock,'shoe':p_shoe,'sole':p_sole,'lace':p_lace,'shorts':p_shorts,'red':p_red,'red2':p_red,'lining':p_lining,'metal':p_metal,'pom':p_pom,'clip':p_clip,'alarm':p_alarm,'alarm2':p_alarm}
def painter(m):
    if m.mat=='skin': return p_face if m.name=='Face_Skin' else p_ear if 'Ear' in m.name else p_leg if 'Leg' in m.name else p_hand
    return PAINT[m.mat]
SIZE={'Skin':4096,'Face':2048,'Hair':4096,'Cloth':4096,'Bag':4096}
DENS={'Face_Skin':1.0,'Body_Leg_L':.42,'Body_Hand_L':.75,'Face_Ear_L':1.0,'Eye_Iris_L':3.0,'Eye_White_L':1.2,'Eye_Lash_L':2.2,'Eye_Fold_L':1.4,'Eye_LowerLash_L':1.6,'Eye_Light_L':2.0,'Face_Fringe':.9,'Hair_Under':.25,'Hair_SideNape':.4,'Dress':1.0,'Cardigan':1.0,'Body_Shorts':.3,'Bag_FlapLining':.5,'Bag_BackPad':.5,'Bag_Roof':.5,'Shoe_Laces_L':.45,'Shoe_Upper_L':1.25,'Shoe_Sole_L':1.0,'Bag_Piping':.45,'Charm_Alarm':2.0,'Cardigan_Hem':1.0}
SIZES={'Eye_Iris_L':(16,16),'Eye_White_L':(34,30),'Eye_Lash_L':(33,8),'Eye_Fold_L':(20,1.8),'Eye_LowerLash_L':(7.2,1.6),'Eye_Light_L':(2,2.4),'Face_Fringe':(40,8),'Brow_L':(4,16),'Face_MouthInner':(34,9),'Face_Tongue':(16,16),'Face_Teeth':(17,5),'Face_Ear_L':(66,24),'Shoe_Laces_L':(8,150),'Shoe_Eyelets_L':(4,12),'Cardigan_Buttons':(20,8),'Body_Leg_L':(98,236)}
def shared(m): # right-hand copies reuse the left layout (cloth pieces that differ stay unique)
    n=m.uid
    if n.endswith('_R') and not n.startswith('Hair_'): return n[:-1]+'L'
    return n
def run(only=None):
    import os
    dr=int(os.environ.get('DRAFT','1'))
    ms=pickle.load(open(OUT+'/parts.pkl','rb')); 
    for m in ms:
        m.sizeT=SIZES.get(m.name if m.uid==m.name else m.name,m.size)
        if m.name in SIZES: m.size=SIZES[m.name]
        if m.name.endswith('_R') and m.name[:-1]+'L' in SIZES: m.size=SIZES[m.name[:-1]+'L']
    groups={}
    for m in ms: groups.setdefault(m.group,[]).append(m)
    for g,lst in groups.items():
        N=SIZE[g]//dr; items=[];ref=[]
        for m in lst:
            m.uvp=m.UV.copy(); 
            if shared(m)!=m.uid: continue
            for idx,U in islands(m):
                mask=m.F[idx]>=0; q=U[idx][mask]; lo=q.min(0); hi=q.max(0); d=DENS.get(m.name,1.0); items.append(dict(w=max((hi-lo)[0],.6)*d,h=max((hi-lo)[1],.6)*d)); ref.append((m,idx,U,lo,hi,d))
        sc,pos=pack(items,N,gap=(40 if N>1024 else 20) if g=='Face' else 10 if N>1024 else 6); print(g,'px per T',round(sc,2),'islands',len(items))
        for i,(m,idx,U,lo,hi,d) in enumerate(ref): x,y=pos[i]; m.UV[idx]=(U[idx]-lo)*sc*d+np.array([x,y])+.0; m.tag.setdefault('dens',sc*d)
        byid={m.uid:m for m in lst}
        for m in lst:
            if shared(m)!=m.uid: src=byid[shared(m)]; assert len(src.F)==len(m.F),m.uid; 
            else: continue
            # mirrored meshes keep face order but reversed winding
            U=src.UV.copy(); q=m.F[:,3]>=0; same=np.allclose(np.abs(src.V[src.F[0]][:,0]),np.abs(m.V[m.F[0]][:,0]),atol=1e-6); V_=U.copy(); V_[q]=U[q][:,::-1]; V_[~q,:3]=U[~q,:3][:,::-1]; m.UV=V_; m.tag['dens']=src.tag['dens']
        if only and g not in only:
            for m in lst: m.UV=m.UV/N; m.UV[...,1]=1-m.UV[...,1]
            continue
        CH=4 if g=='Face' else 3; img=np.zeros((N,N,CH),np.float32); got=np.zeros((N,N),bool); best=np.full((N,N),1e9,np.float32)
        for m in lst:
            if shared(m)!=m.uid: continue
            t=[];U3=[];AT=[]; F=m.F; q=F[:,3]>=0; tri=np.concatenate([np.stack([F[:,0],F[:,1],F[:,2]],1),np.stack([F[q,0],F[q,2],F[q,3]],1)]); ci=np.concatenate([np.tile([0,1,2],(len(F),1)),np.tile([0,2,3],(q.sum(),1))]); fi=np.r_[np.arange(len(F)),np.where(q)[0]]
            if 'wall' in m.tag: kp=~m.tag['wall'][fi]; tri,ci,fi=tri[kp],ci[kp],fi[kp]
            UU=m.UV[fi[:,None],ci]; UP=m.uvp[fi[:,None],ci]; UT=UP*(np.array(m.size) if m.size is not None else 1.0); VN=vertex_normals(m)
            loc=m.tag.get('local'); at=np.concatenate([m.pre[tri],VN[tri],UP,UT,m.ao[tri][...,None],np.broadcast_to(fi[:,None,None],tri.shape+(1,)),(loc[tri] if loc is not None else np.zeros(tri.shape+(3,)))],-1); bx0=np.maximum(np.floor(UU.reshape(-1,2).min(0)).astype(int)-8,0); bx1=np.minimum(np.ceil(UU.reshape(-1,2).max(0)).astype(int)+8,N); at=at.astype(np.float32)
            for ys in range(bx0[1],bx1[1],320):
                x0=np.array([bx0[0],ys]); x1=np.array([bx1[0],min(ys+320,bx1[1])]); W,H=(x1-x0); hit=(UU[...,1].max(1)>ys-8)&(UU[...,1].min(1)<x1[1]+8)
                if not hit.any(): continue
                out,mask,dist=raster(UU[hit]-x0,at[hit],int(W),int(H),6.0 if N>1024 else 4.0)
                a=A(); a.P=out[...,0:3].astype(float); a.N=out[...,3:6].astype(float); a.uv=out[...,6:8].astype(float); a.uvT=out[...,8:10].astype(float); a.ao=out[...,10].astype(float); a.face=np.round(out[...,11]).astype(int); a.loc=out[...,12:15].astype(float); a.soft=.55/m.tag['dens']; del out
                col=np.clip(painter(m)(a,m),0,1).astype(np.float32); del a; col=np.dstack([col,np.ones(col.shape[:2],np.float32)]) if CH==4 and col.shape[-1]==3 else col; sl=(slice(x0[1],x1[1]),slice(x0[0],x1[0])); k=mask&(dist<best[sl]); img[sl][k]=col[k]; b=best[sl]; b[k]=dist[k]; got[sl]|=mask
        # every empty texel takes the colour of the nearest painted one, so small mip levels never mix in a neighbour
        im8=(np.clip(img,0,1)*255+.5).astype(np.uint8); hole=(~got).astype(np.uint8); far,lab=cv2.distanceTransformWithLabels(hole,cv2.DIST_L2,5,labelType=cv2.DIST_LABEL_PIXEL); ys,xs=np.where(got); tb=np.zeros(int(lab.max())+1,np.int64); tb[lab[ys,xs]]=ys*N+xs; acc=im8.reshape(-1,CH)[tb[lab]].reshape(N,N,CH); acc[far>(64 if N>1024 else 32)]=np.median(im8[got],0).astype(np.uint8)
        if CH==4: acc[~got,3]=0
        cv2.imwrite(f'{OUT}/T_{g}.png',acc[...,[2,1,0]+([3] if CH==4 else [])])
        for m in lst: m.UV=m.UV/N; m.UV[...,1]=1-m.UV[...,1]
    pickle.dump(ms,open(OUT+'/painted.pkl','wb')); return ms
if __name__=='__main__':
    import time; t=time.time(); run(set(sys.argv[1:]) or None); print('painted',round(time.time()-t,1),'s')
