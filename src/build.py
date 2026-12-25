"""처음부터 끝까지 다시 만들기.
  python build.py            전부
  python build.py face       얼굴부터 (head.py, face2d.py, facemesh.py, face_parts.py, facerig.py를 고쳤을 때)
  python build.py parts      머리·몸·옷·란도셀부터
  python build.py paint      텍스처부터
  python build.py export     내보내기만 (텍스처와 형태는 그대로)"""
import subprocess, sys, os, time
from paths import VIEWER, ROOT
STEPS=[('face',['facemesh.py']),('face',['facerig.py']),('parts',['body.py']),('parts',['outfit.py']),('parts',['bag.py']),('parts',['assemble.py']),('paint',['paint.py']),
 ('export',['finish.py']),('export',['export_blender.py','2048',os.path.join(VIEWER,'girl.glb'),'JPEG']),('export',['vrm.py']),('export',['clips.py'])]
ORDER=['face','parts','paint','export']
if __name__=='__main__':
    first=ORDER.index(sys.argv[1]) if len(sys.argv)>1 else 0; here=os.path.dirname(os.path.abspath(__file__))
    for g,cmd in STEPS:
        if ORDER.index(g)<first: continue
        t=time.time(); print('==',' '.join(os.path.basename(c) for c in cmd),flush=True); subprocess.run([sys.executable,*cmd],cwd=here,check=True); print('  ',round(time.time()-t),'초',flush=True)
