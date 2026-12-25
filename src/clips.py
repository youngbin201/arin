"""뷰어의 동작 7개를 끊김 없이 반복되는 애니메이션 클립으로 구워 export/character.glb에 넣기.
finish.py와 viewer/girl.glb가 먼저 있어야 한다. Playwright(Chromium)를 쓴다."""
import os, sys, threading, http.server
import numpy as np
from playwright.sync_api import sync_playwright
from paths import ROOT, EXPORT
from glb import read_glb, write_glb
P=2*np.pi; FPS=30
# 클립 이름, 뷰어의 동작 이름, 읽기 시작할 시각(초), 반복 길이(초), 끝과 처음을 섞는 길이(초)
CLIPS=[('Idle','서 있기',9,P/1.75*2,1.2),('ConceptPose','컨셉 포즈',9,P/1.75*2,1.2),('HoldStraps','끈 잡기',9,P/1.75*2,1.2),('Walk','걷기',20/.98,1/.98,.6),('Wave','손 흔들기',9,P/7.2*4,.4),('VSign','브이',9,P/1.75*2,1.2),('Cheer','만세',12,P/1.95,.3)]
unit=lambda m: m/np.linalg.norm(m,axis=-1,keepdims=True)
def near(q,a): return q*np.sign((q*a).sum(-1,keepdims=True)+1e-12)
def serve():
    class H(http.server.SimpleHTTPRequestHandler):
        extensions_map={**http.server.SimpleHTTPRequestHandler.extensions_map,'.js':'text/javascript','.glb':'model/gltf-binary'}
        def __init__(s,*a,**k): super().__init__(*a,directory=ROOT,**k)
        def log_message(s,*a): pass
    srv=http.server.ThreadingHTTPServer(('127.0.0.1',0),H); threading.Thread(target=srv.serve_forever,daemon=True).start(); return srv.server_address[1]
def sample(rest):
    out={}; port=serve()
    with sync_playwright() as pw:
        b=pw.chromium.launch(args=['--ignore-gpu-blocklist']); pg=b.new_page(); pg.on('pageerror',lambda e: print('page error',e)); pg.goto(f'http://127.0.0.1:{port}/src/clips.html'); pg.wait_for_function('window.ready',timeout=120000)
        for en,ko,t0,T,xf in CLIPS:
            N=round(T*FPS); X=round(xf*FPS); r=pg.evaluate('([n,t,f,k])=>bake(n,t,f,k)',[ko,t0,N+X+1,N/T]); names=r['names']; q=np.array(r['q']); h=np.array(r['h'])
            if en=='Cheer':                      # 뛸 때 옆머리가 얼굴을 덮지 않게 흔들림을 줄임
                for j,nm in enumerate(names):
                    if nm.startswith('Hair_Lock'): a=np.array(rest[nm]); q[:,j]=unit(a*.62+near(q[:,j],a)*.38)
            for i in range(X): k=i/X; k=k*k*(3-2*k); q[i]=unit(q[N+i]*(1-k)+near(q[i],q[N+i])*k); h[i]=h[N+i]*(1-k)+h[i]*k
            q=q[:N+1]; h=h[:N+1]; q[N]=q[0]; h[N]=h[0]
            for i in range(1,N+1): q[i]=near(q[i],q[i-1])
            out[en]=(names,np.arange(N+1)*T/N,q,h); print(en,round(T,2),'s',f"{r['speed']:.2f} m/s" if en=='Walk' else '')
        b.close()
    return out
def main(path):
    J,B=read_glb(path); node={n.get('name'):i for i,n in enumerate(J['nodes'])}; J['animations']=[]
    def acc(a,ty,mm=False):
        while len(B)%4: B.append(0)
        a=np.asarray(a,'<f4'); J['bufferViews'].append(dict(buffer=0,byteOffset=len(B),byteLength=a.nbytes)); B.extend(a.tobytes()); d=dict(bufferView=len(J['bufferViews'])-1,componentType=5126,count=len(a),type=ty)
        if mm: d.update(min=[float(a.min())],max=[float(a.max())])
        J['accessors'].append(d); return len(J['accessors'])-1
    for en,(names,t,q,h) in sample({n['name']:n.get('rotation',[0,0,0,1]) for n in J['nodes'] if 'name' in n}).items():
        ti=acc(t,'SCALAR',True); S=[]; C=[]
        for i,p,a,ty in [(node[n],'rotation',q[:,k],'VEC4') for k,n in enumerate(names)]+[(node['Hips'],'translation',h,'VEC3')]: S.append(dict(input=ti,output=acc(a,ty),interpolation='LINEAR')); C.append(dict(sampler=len(S)-1,target=dict(node=i,path=p)))
        J['animations'].append(dict(name=en,samplers=S,channels=C))
    write_glb(path,J,B); print(os.path.basename(path),round(os.path.getsize(path)/1e6,1),'MB')
if __name__=='__main__': main(sys.argv[1] if len(sys.argv)>1 else os.path.join(EXPORT,'character.glb'))
