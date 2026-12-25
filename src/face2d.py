"""Facial feature outlines traced from the concept art, rectified to head-local T units (x: character's left, z: up).
Rectified crop is 16 px/T with its origin at x=-45, z=+30 ."""
from core import *
def px(*p): 
    p=np.asarray(p,float); return np.stack([p[...,0]/16-45,30-p[...,1]/16],-1)
def curve(pts,n=80,closed=False): return catmull(np.asarray(pts,float),n,closed)
# ---- character's left eye (image right); the other one is mirrored
IRIS_C=np.array([19.8,.8]); IRIS_R=(7.25,7.7)
EYE_LOW=px((893,444),(896,497),(917,552),(958,592),(1010,611),(1060,611),(1112,592),(1163,555),(1199,516),(1216,486))
EYE_UP=px((1216,486),(1222,446),(1200,402),(1150,369),(1090,349),(1030,343),(972,353),(928,378),(902,408),(893,444))
EYE_HOLE=np.vstack([curve(EYE_LOW,60)[:-1],curve(EYE_UP,60)[:-1]])          # closed outline of the opening
WHITE_TOP=px((880,447),(905,415),(940,386),(980,363),(1030,350),(1080,352),(1120,364),(1160,384),(1190,410),(1206,440),(1213,470),(1216,490))
LASH_LOW=WHITE_TOP
def lash_outline(k=14):
    """upper lash silhouette: list of (x,z) going inner end -> top with two flicks -> wing tip -> back along the lower edge"""
    top=[*curve(px((872,449),(888,411),(920,373),(962,345),(1008,327),(1040,320)),k),
         *curve(px((1052,312),(1072,300),(1092,287)),5),*curve(px((1084,303),(1077,322)),4)[1:],
         *curve(px((1100,329),(1140,340),(1186,356)),8),*curve(px((1212,357),(1243,351)),3),*curve(px((1232,366),(1226,380)),3)[1:],
         *curve(px((1246,396),(1268,412),(1294,431)),6)]
    low=[*curve(px((1270,440),(1244,460),(1217,490)),6),*curve(WHITE_TOP[::-1][1:],k*2)]
    return np.array(top),np.array(low)
FOLD=px((880,335),(930,311),(1000,298),(1070,299),(1140,309))
BROW=px((898,27),(960,25),(1020,35),(1072,52),(1112,73))+np.array([1.6,-.2])
LOWMARK=px((1012,621),(1040,632),(1078,621))
# ---- mouth (made symmetric)
MOUTH_TOP=np.array([(9.35,-23.3),(7.0,-23.35),(3.6,-23.2),(0,-23.1)])
MOUTH_LOW=np.array([(0,-36.0),(2.6,-35.95),(4.9,-34.9),(6.9,-32.3),(8.3,-29.1),(9.1,-26.0),(9.35,-23.3)])
MOUTH_HALF=np.vstack([curve(MOUTH_LOW,40)[:-1],curve(MOUTH_TOP,24)])        # bottom centre -> corner -> top centre
MOUTH=np.vstack([MOUTH_HALF,(MOUTH_HALF*[-1,1])[::-1][1:-1]])
NOSE_BLOB=((0,-11.4),(4.6,2.5)); NOSE_MARK=np.array([(-.05,-14.1),(-.35,-14.8),(-.15,-15.5)])
HATCH=[((16.3,-10.9),(13.0,-19.0)),((18.5,-10.7),(15.6,-20.3)),((20.2,-10.8),(17.8,-21.8)),((22.9,-10.4),(20.9,-20.7)),((24.4,-10.8),(23.4,-22.0)),((26.3,-10.5),(25.9,-21.2)),((27.9,-11.1),(28.1,-20.2)),((29.8,-11.4),(30.4,-18.3))]
FACE_CONTOUR=np.array([(37.8,-1.9),(35.0,-12.5),(32.6,-21.8),(28.2,-28.4),(23,-32.3),(17.6,-36.2),(8.1,-41.5),(1.2,-44.3)])
