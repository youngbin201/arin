# 란도셀 소녀 캐릭터

빨간 란도셀을 메고 노란 원피스와 흰 가디건을 입은 애니메이션풍 게임용 3D 캐릭터입니다. 완성 모델(VRM·FBX·GLB·blend), 텍스처, 모델을 만드는 파이썬 소스, 웹 뷰어가 들어 있습니다.

![전신](preview/turnaround.png)

![자세](preview/poses.png)

![표정](preview/expr.png)

## 완성 모델 (`export/`)

| 파일 | 내용 |
|---|---|
| `character.vrm` | VRM 1.0. 표정, 시선, 툰 재질, 머리카락과 치마 흔들림 |
| `character.fbx` | Unity 등 게임 엔진용. 텍스처 포함 |
| `character.glb` | 동작 7개 포함. three.js, Blender 등 |
| `character.blend` | 툰 재질과 외곽선이 세팅된 Blender 5.3 파일 |

키 1.29m, 삼각형 134,832개, 본 84개, 표정 블렌드셰이프 25개로 네 파일이 모두 같습니다. 란도셀은 별도 메시(`Randoseru`)라서 숨기면 벗은 상태가 됩니다.

- **VRM 1.0**의 표정: happy, angry, sad, relaxed, surprised, neutral, aa, ih, ou, ee, oh, blink, blinkLeft, blinkRight, smile, winkLeft, pout, cat
- **GLB**의 동작: Idle, ConceptPose, HoldStraps, Walk, Wave, VSign, Cheer. 모두 끊김 없이 반복됩니다.
- VRM은 T자세, 나머지는 A자세가 기본입니다.

블렌드셰이프 값, 본 이름, 동작 길이, Unity 설정은 [GUIDE.md](GUIDE.md)에 있습니다.

## 뷰어로 보기

**[웹에서 바로 보기](https://youngbin201.github.io/arin/)**

내 컴퓨터에서 돌리려면:

```bash
cd viewer && python -m http.server 8000
```

브라우저에서 `http://localhost:8000`을 엽니다. 파일을 더블클릭해서 열면 브라우저가 모델을 읽지 못합니다. 표정 11가지, 입 모양, 자세 8가지를 바꿔 볼 수 있고 블렌드셰이프를 하나씩 직접 움직일 수도 있습니다.

## 폴더

| 폴더 | 내용 |
|---|---|
| `export/` | 완성 모델 |
| `preview/` | 미리보기 이미지 |
| `textures/` | 원본 텍스처 |
| `src/` | 모델을 만드는 파이썬 소스 |
| `check/` | 미리보기 이미지 찍기 |
| `viewer/` | 웹 뷰어 |

## 고쳐서 다시 뽑기

Python 3.13에서 만들었습니다. 외부 메시 없이 소스만으로 처음부터 끝까지 만들어집니다.

```bash
pip install -r requirements.txt
playwright install chromium
cd src

python build.py          # 전부 (5분 안팎)
python build.py face     # 얼굴을 고쳤을 때
python build.py parts    # 머리·몸·옷·란도셀을 고쳤을 때
python build.py paint    # 텍스처 색이나 무늬를 고쳤을 때
python build.py export   # 뼈대, 웨이트, 재질을 고쳤을 때
```

뒤 단계는 앞 단계의 중간 결과(`build/`, 저장소에는 없음)를 읽으므로 처음 한 번은 전부 돌려야 합니다. 고친 뒤에는 미리보기를 다시 찍어서 확인합니다.

```bash
python ../check/preview.py              # 전부
python ../check/preview.py expr face    # 표정과 얼굴만
```

## 소스 지도 (`src/`)

| 파일 | 맡은 것 |
|---|---|
| `head.py`, `facemesh.py` | 두상, 얼굴 형태와 토폴로지 |
| `face2d.py`, `face_parts.py` | 눈·속눈썹·눈썹·입의 선, 눈알과 입 안 |
| `facerig.py` | 표정 블렌드셰이프 25개. 기본 볼살은 `BASE` |
| `hair.py` | 앞머리, 옆머리, 포니테일, 방울끈, 머리핀 |
| `body.py` | 손, 다리, 양말, 운동화, 속바지 |
| `outfit.py` | 원피스와 가디건 |
| `bag.py` | 란도셀, 어깨끈, 방범벨 |
| `assemble.py` | 부품을 모아 비율 맞추기, 그늘(AO) 계산 |
| `uvpack.py`, `paint.py` | UV 배치, 텍스처 그리기 |
| `rig.py` | 본 위치와 웨이트 |
| `export_blender.py`, `finish.py` | Blender 장면 만들기, GLB·FBX·blend 내보내기 |
| `vrm.py` | GLB를 VRM 1.0으로 바꾸기 (T자세, 표정, 시선, 재질, 흔들림) |
| `clips.py`, `clips.html` | 뷰어의 동작을 애니메이션 클립으로 굽기 |
| `core.py`, `glb.py`, `paths.py` | 공용 도구 |

뷰어 쪽은 `viewer.js`(화면과 조작), `girl.js`(모델 읽기, 툰 셰이더와 외곽선), `poses.js`(자세), `spring.js`(흔들림)로 나뉩니다.

소스 좌표는 1단위가 2mm이고 x가 캐릭터의 왼쪽, f가 앞, z가 위입니다.

## 알려진 한계

- 앞머리에는 본이 없어서 흔들리지 않습니다.
- 가디건과 란도셀 끈에는 흔들림 본이 없습니다. 팔을 높이 들면 겨드랑이 쪽 천이 넓게 늘어납니다.
- 옷에 가려 보이지 않는 몸은 만들지 않았습니다. 다른 옷을 입히려면 몸을 새로 만들어야 합니다.
- 눈은 좌우 10도, 위아래 6도까지만 돌아갑니다. 더 보려면 고개를 같이 돌려야 합니다.
- FBX와 GLB에는 툰 셰이더가 담기지 않습니다. 엔진에서 따로 설정해야 합니다.
- VRM은 three-vrm으로만 확인했습니다. Unity와 Unreal에 실제로 넣어 보지는 않았습니다.

## 만든 방법

youngbin201이 방향을 정하고, 모델링 코드·텍스처·리깅·웹 뷰어는 Anthropic의 Claude가 처음부터 끝까지 작성했습니다.

## 라이선스

비상업이면 자유롭게 쓰고, 고치고, 다시 배포할 수 있습니다. 제작자(`youngbin201`) 표기가 필요하고, 성적·폭력적·정치적·종교적·반사회적 용도로는 쓸 수 없습니다. 자세한 조건은 [LICENSE.md](LICENSE.md)에 있습니다.
