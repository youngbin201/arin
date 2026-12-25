from core import *
from numba import njit
@njit(cache=True,fastmath=False)
def _raster(uv,at,W,H,out,best,pad):
    k=at.shape[2]
    for t in range(uv.shape[0]):
        x0,y0,x1,y1,x2,y2=uv[t,0,0],uv[t,0,1],uv[t,1,0],uv[t,1,1],uv[t,2,0],uv[t,2,1]; d=(x1-x0)*(y2-y0)-(x2-x0)*(y1-y0)
        if abs(d)<1e-9: continue
        ax=max(int(np.floor(min(x0,x1,x2)-pad)),0); bx=min(int(np.ceil(max(x0,x1,x2)+pad)),W-1); ay=max(int(np.floor(min(y0,y1,y2)-pad)),0); by=min(int(np.ceil(max(y0,y1,y2)+pad)),H-1)
        for y in range(ay,by+1):
            for x in range(ax,bx+1):
                px=x+.5; py=y+.5; b=((px-x0)*(y2-y0)-(x2-x0)*(py-y0))/d; c=((x1-x0)*(py-y0)-(px-x0)*(y1-y0))/d; a=1-b-c; dist=0.0
                if min(a,b,c)<0:          # outside the triangle: clamp to it and keep the distance in px
                    ca=max(a,0.0); cb=max(b,0.0); cc=max(c,0.0); s=ca+cb+cc; a=ca/s; b=cb/s; c=cc/s; dist=np.hypot(a*x0+b*x1+c*x2-px,a*y0+b*y1+c*y2-py)
                    if dist>pad: continue
                if dist<best[y,x]:
                    best[y,x]=dist
                    for j in range(k): out[y,x,j]=a*at[t,0,j]+b*at[t,1,j]+c*at[t,2,j]
def raster(uvpx,attr,W,H,pad=6.0):
    """uvpx (nt,3,2) px, attr (nt,3,k) -> (H,W,k), mask, distance. Coverage grows by `pad` px so island borders are filled."""
    uvpx=np.ascontiguousarray(uvpx,np.float64); attr=np.ascontiguousarray(attr,np.float64); out=np.zeros((H,W,attr.shape[2]),np.float32); best=np.full((H,W),1e9,np.float32)
    _raster(uvpx,attr,W,H,out,best,float(pad)); return out,best<1e8,best
def islands(m):
    """list of (face index array, UV in T units)"""
    U=m.UV.copy()
    if m.size is not None: U=U*np.array([m.size[0],m.size[1]],float)
    isl=m.tag.get('isl'); isl=np.zeros(len(m.F),int) if isl is None else isl; return [(np.where(isl==i)[0],U) for i in np.unique(isl)]
def pack(items,size,gap=8):
    """items: list of dict(w,h) in relative units; finds the largest common scale for a shelf packing. returns scale and placements"""
    order=sorted(range(len(items)),key=lambda i:-items[i]['h'])
    def fit(s):
        x=y=gap; row=0; pos={}
        # skyline-lite: shelves with stacking inside a shelf
        shelves=[]
        for i in order:
            w=items[i]['w']*s+gap; h=items[i]['h']*s+gap; done=False
            for sh in shelves:
                for col in sh['cols']:
                    if col['w']>=w and col['y']+h<=sh['y']+sh['h']: pos[i]=(col['x'],col['y']); col['y']+=h; done=True; break
                if done: break
                if sh['x']+w<=size: pos[i]=(sh['x'],sh['y']); sh['cols'].append(dict(x=sh['x'],w=w,y=sh['y']+h)); sh['x']+=w; done=True; break
            if not done:
                Y=shelves[-1]['y']+shelves[-1]['h'] if shelves else gap
                if Y+h>size or gap+w>size: return None
                sh=dict(y=Y,h=h,x=gap+w,cols=[dict(x=gap,w=w,y=Y+h)]); shelves.append(sh); pos[i]=(gap,Y)
        return pos
    lo,hi=1e-3,1e3
    for _ in range(40):
        mid=(lo*hi)**.5
        if fit(mid): lo=mid
        else: hi=mid
    return lo,fit(lo)
