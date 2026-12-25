# 모델 사용 안내

`export/`의 모델을 엔진이나 다른 프로그램에서 쓸 때 필요한 값입니다. 빨간 란도셀을 멘 초등학생 캐릭터이므로 옷차림 그대로, 밝고 건전한 연출로만 쓰세요.

## 기본
- 단위는 미터, 키 1.29 m. 원점은 두 발 사이 바닥. Y가 위, 정면은 +Z
- 삼각형 134,832개, 뼈 84개, 블렌드셰이프 25개
- 메시: Body, Face, Hair, HairAccessory, Dress, Cardigan, Footwear, Randoseru (란도셀은 숨기면 벗은 상태)

## 동작 (`character.glb`의 애니메이션 클립, 모두 끊김 없이 반복됨)
| 클립 | 내용 | 길이(초) |
|---|---|---|
| Idle | 서 있기 | 7.18 |
| ConceptPose | 두 팔을 살짝 벌린 기본 포즈 | 7.18 |
| HoldStraps | 가방끈 잡기 | 7.18 |
| Walk | 제자리 걷기 | 1.02 |
| Wave | 오른손 흔들기 | 3.49 |
| VSign | 오른손 브이 | 7.18 |
| Cheer | 만세하며 콩콩 뛰기 | 3.22 |

- Walk는 제자리에서 걷는다. 앞으로 보내려면 +Z로 초당 약 0.91 m 이동시키거나, 바닥을 반대로 움직인다
- 박자 맞추기: Walk 한 번 재생에 두 걸음, Cheer 한 번 재생에 네 번 뛴다. 재생 속도(timeScale) = 클립 길이 / 원하는 길이
- 동작 사이는 0.4~0.6초 crossfade
- 머리카락과 치마 흔들림은 클립에 들어 있다. 물리를 따로 돌릴 거면 Hair_*, Skirt_* 뼈 트랙을 빼고 쓴다

## 표정 (Face 메시의 블렌드셰이프, 0~1. Unity에서는 0~100)
- three.js에서는 Face가 재질별로 Face_1, Face_2, Face_3으로 나뉘어 들어온다. 같은 값을 셋 모두에 넣어야 눈, 속눈썹, 입이 어긋나지 않는다
- 입: Mouth_SmileOpen, Mouth_Smile, Mouth_Sad, Mouth_Pout, Mouth_Cat
- 발음: Mouth_A(아), Mouth_I(이), Mouth_U(우), Mouth_E(에), Mouth_O(오)
- 볼: Cheek_Puff (기본 0)
- 눈: Blink, Blink_L, Blink_R, Eye_Smile, Eye_Smile_L, Eye_Smile_R, Eye_Gentle, Eye_Half, Eye_Wide, Iris_Small
- 눈썹: Brow_Up, Brow_Down, Brow_Angry, Brow_Sad

| 표정 | 값 |
|---|---|
| 무표정 | 전부 0 |
| 방긋 | Mouth_SmileOpen 1 |
| 활짝 | Mouth_SmileOpen 1, Eye_Smile 1, Brow_Up 0.45 |
| 미소 | Mouth_Smile 1, Eye_Gentle 0.75, Brow_Up 0.15 |
| 윙크 | Mouth_SmileOpen 0.85, Eye_Smile_L 1, Brow_Up 0.3 |
| 화남 | Mouth_Sad 1, Brow_Angry 1, Eye_Half 0.5 |
| 뾰로통 | Mouth_Pout 1, Brow_Angry 0.55, Eye_Half 0.35, Cheek_Puff 0.5 |
| 슬픔 | Mouth_Sad 1, Brow_Sad 1, Eye_Half 0.7 |
| 놀람 | Mouth_O 1, Eye_Wide 0.5, Iris_Small 0.3, Brow_Up 1 |
| 냥 | Mouth_Cat 1, Eye_Gentle 0.6 |
| 눈 감기 | Blink 1 |

- 입 모양(Mouth_*)은 합이 1을 넘지 않게 한다. 노래할 때는 감정 입을 내리고 발음 입을 0.4~0.9로 번갈아 쓴다
- 표정은 0.2초쯤 걸쳐 바꾼다. 눈이 먼저, 눈썹과 입이 살짝 늦게
- 깜빡임: Blink를 0.09초에 감고, 0.03초 멈추고, 0.2초에 뜬다. 2~5초 간격
- 눈을 감는 동안 Eye_Half, Eye_Wide, Eye_Gentle은 0으로 내린다

## 뼈
- 몸: Hips, Spine, Chest, UpperChest, Neck, Head
- 팔: Left/Right + Shoulder, UpperArm, LowerArm, Hand
- 다리: Left/Right + UpperLeg, LowerLeg, Foot, Toes
- 손가락: Left/Right + Thumb/Index/Middle/Ring/Little + Proximal/Intermediate/Distal
- 눈: LeftEye, RightEye. 좌우 10도, 위아래 6도까지. 더 보려면 Head와 Neck을 같이 돌린다
- 흔들리는 뼈: Hair_Tail_01~05, Hair_LockL_01~04, Hair_LockR_01~04, Skirt_01~08_A/B
- 뼈마다 로컬 축이 다르다. 새 포즈는 각도를 외워 넣지 말고, 클립 위에 기본 자세 기준 회전을 더해서 만든다

## 화면을 원래 그림처럼 보이게 하기
VRM과 blend에는 툰 재질이 들어 있다. FBX와 GLB는 일반 PBR 재질이라 아래처럼 바꿔야 만화 느낌이 난다.
- M_FaceSkin(얼굴), M_Face(눈알, 입 안), M_Lash(속눈썹): 조명 없는 재질. M_Lash는 반투명(투명 정렬 순서는 맨 나중)
- M_Skin, M_Hair, M_Cloth, M_Bag: 2단계 툰 셰이딩. 빛은 정면에서 오른쪽 위 약 40도
- M_Cloth는 양면으로 그린다
- 외곽선은 진한 갈색(#4a2e2a 정도)으로 얇게. 법선 방향으로 부풀린 뒷면 방식이면 된다. 속눈썹, 눈, 입에는 넣지 않는다
- 톤 매핑은 끄고 sRGB로 출력한다. 켜면 색이 탁해진다

## 카메라
- 얼굴 높이 약 1.10 m, 몸 중심 약 0.64 m. 화각 20도 정도의 망원이 얼굴이 가장 예쁘다
- 카메라는 바닥 가까이 내리지 말고 허리 높이 위에서, 수평이거나 살짝 내려다보게 둔다

## Unity에서 FBX 쓰기
1. `character.fbx`를 Assets에 넣는다
2. fbx 선택 > Rig > Animation Type을 Humanoid로 바꾸고 Apply
3. fbx 선택 > Materials > Extract Textures, Extract Materials로 텍스처와 재질을 꺼낸다
4. `M_Lash`는 반드시 Transparent(반투명)로 바꾼다. 그대로 두면 눈 위에 검은 띠가 생긴다
5. `M_FaceSkin`과 `M_Face`는 Unlit, 나머지는 lilToon 같은 툰 셰이더. `M_Cloth`는 양면(Cull Off)
6. 흔들리는 뼈는 Dynamic Bone, Magica Cloth 등으로 설정한다

VRM은 [UniVRM](https://github.com/vrm-c/UniVRM)으로 불러오면 재질, 표정, 시선, 흔들림이 자동으로 설정된다.
