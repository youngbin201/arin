"""뷰어를 열어 preview/의 이미지를 다시 찍기. 모델이나 뷰어를 고친 뒤에 눈으로 확인하는 용도로도 쓴다.
Playwright(Chromium)가 필요하다."""
import base64, os, sys
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','src'))
from playwright.sync_api import sync_playwright
from clips import serve
from paths import ROOT
JS='''async ({w,h,cols,face,shots,floor})=>{
  const v=viewer, S=v.G.root.parent, T=v.orb.target, D=Math.PI/180; v.R.setPixelRatio(1); v.R.setSize(w,h,false); v.cam.aspect=w/h; v.cam.updateProjectionMatrix(); v.setPixels(w,h);
  const out=document.createElement('canvas'), rows=Math.ceil(shots.length/cols), label=shots.some(s=>s.label)?64:0; out.width=w*cols; out.height=(h+label)*rows; const g=out.getContext('2d');
  const sky=g.createLinearGradient(0,0,0,out.height); sky.addColorStop(0,'#a9dcf5'); sky.addColorStop(1,'#e2f4fc'); g.fillStyle=sky; g.fillRect(0,0,out.width,out.height); await document.fonts.load('30px Jua','표정'); g.font='30px Jua,"Noto Sans KR",sans-serif'; g.textAlign='center';
  for(const o of S.children) if(o.isMesh) o.visible=floor;
  const POSE={...v.POSES};
  for(const [i,s] of shots.entries()){
    Object.assign(v.state,{pose:s.pose||'서 있기',face:s.face||'무표정',mouth:s.mouth||'표정대로',spin:false,blink:false,look:!!s.look}); if(s.t!=null) v.POSES[v.state.pose]=()=>POSE[v.state.pose](s.t); v.orb.autoRotate=false;
    const y=face?1.10:s.y||.635, d=s.dist||(face?1.24:4.4), a=s.az*D, e=(s.el??3)*D; const put=()=>{ T.set(0,y,face?.01:0); v.cam.position.set(Math.sin(a)*Math.cos(e)*d,y+Math.sin(e)*d,Math.cos(a)*Math.cos(e)*d+T.z); v.cam.lookAt(T); v.cam.updateMatrixWorld(true); };
    for(let k=0;k<(s.look?200:60);k++){ put(); v.aim(false); v.tick(1/30,false); } put(); v.R.render(S,v.cam);
    const x=(i%cols)*w, Y=(i/cols|0)*(h+label); g.drawImage(v.R.domElement,x,Y); if(s.label){ g.fillStyle='#2a1a1c'; g.fillText(s.label,x+w/2,Y+h+40); } Object.assign(v.POSES,POSE);
  }
  return out.toDataURL('image/png'); }'''
FACES=['무표정','방긋(컨셉)','활짝','미소','윙크','놀람','화남','뾰로통','슬픔','냥','눈 감기']
SHEETS={
 'turnaround':dict(calm=True,w=560,h=1040,cols=5,face=False,floor=False,shots=[dict(az=a,pose='서 있기') for a in (0,45,90,180,-45)]),
 'face':dict(calm=True,w=760,h=860,cols=3,face=True,floor=False,shots=[dict(az=a,dist=1.3,face='방긋(컨셉)' if a==18 else '무표정') for a in (18,0,90)]),
 'expr':dict(calm=False,w=480,h=470,cols=4,face=True,floor=False,shots=[dict(az=18,el=1,look=True,label=f,face=f) for f in FACES]+[dict(az=18,el=1,look=True,label='아 (입 모양)',mouth='아')]),
 'poses':dict(calm=False,w=560,h=1000,cols=6,face=False,floor=True,shots=[dict(az=8,look=True,pose='컨셉 포즈',face='방긋(컨셉)'),dict(az=-22,look=True,pose='끈 잡기',face='미소'),dict(az=48,pose='걷기',face='무표정',t=20.62),dict(az=-6,look=True,pose='손 흔들기',face='활짝'),dict(az=10,look=True,pose='브이',face='윙크'),dict(az=-14,look=True,pose='만세',face='활짝',t=9.4,y=.72,dist=5.2)])}
if __name__=='__main__':
    port=serve(); want=sys.argv[1:] or list(SHEETS); os.makedirs(f'{ROOT}/preview',exist_ok=True)
    with sync_playwright() as p:
        b=p.chromium.launch(args=['--ignore-gpu-blocklist','--use-angle=vulkan'])
        for n in want:
            q=dict(SHEETS[n]); pg=b.new_page(viewport=dict(width=1200,height=800),reduced_motion='reduce' if q.pop('calm') else 'no-preference'); pg.on('pageerror',lambda e: print('page error',e)); pg.goto(f'http://127.0.0.1:{port}/viewer/',wait_until='domcontentloaded'); pg.wait_for_function('window.viewer',timeout=180000)
            open(f'{ROOT}/preview/{n}.png','wb').write(base64.b64decode(pg.evaluate(JS,q).split(',')[1])); print(n); pg.close()
        b.close()
