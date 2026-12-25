"""GLB 파일을 JSON과 바이너리로 나눠 읽고 쓰기"""
import json, struct
def read_glb(p):
    b=open(p,'rb').read(); n=struct.unpack('<I',b[12:16])[0]; J=json.loads(b[20:20+n]); return J,bytearray(b[28+n:28+n+J['buffers'][0]['byteLength']])
def write_glb(p,J,B):
    while len(B)%4: B.append(0)
    J['buffers'][0]['byteLength']=len(B); js=json.dumps(J,separators=(',',':'),ensure_ascii=False).encode(); js+=b' '*(-len(js)%4)
    open(p,'wb').write(struct.pack('<4sII',b'glTF',2,28+len(js)+len(B))+struct.pack('<I4s',len(js),b'JSON')+js+struct.pack('<I4s',len(B),b'BIN\0')+bytes(B))
