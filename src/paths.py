"""폴더 위치"""
import os
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT=os.path.join(ROOT,'build'); EXPORT=os.path.join(ROOT,'export'); TEXTURES=os.path.join(ROOT,'textures'); VIEWER=os.path.join(ROOT,'viewer')
for _d in (OUT,EXPORT,TEXTURES): os.makedirs(_d,exist_ok=True)
