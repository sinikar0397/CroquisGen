# CroquisGen

웹캠에 잡힌 사람을 분석해 크로키 연습용 레퍼런스 이미지를 실시간으로 생성/캡처한다.
키보드와 마우스 없이 손동작만으로 작동한다.

**\< Generation Style \>**

**동세 크로키 (Gesture Croquis)**: 인체의 흐름을 간결한 선으로 추상화

**인체 도형화 (Constructive Anatomy)**: smoothed된 직육면체로 부위별 비율과 입체 구조를 단순화

## 설치

```bash
pip install -r requirements.txt
python scripts/download_models.py   # MediaPipe 모델 3개, 약 23 MB
```

## 실행

```bash
python main.py
```

| 옵션 | 효과 |
|---|---|
| `--lite` | 가벼운 pose 모델 사용 (프레임당 약 25 ms → 15 ms, 정확도 하락) |
| `--tutorial` | 튜토리얼로 시작 (실행 중에는 `h` 키) |
| `--camera N` | 카메라 장치 번호 |
| `--placeholder` | 동세 크로키를 근사로 진행 (약 4 ms, 기본은 약 22 ms) |
| `--contour` | 동세 크로키에 몸 윤곽선을 포함 (기본은 안 깖, +1.2 ms) |
| `--no-threads` | 캡처/인식/렌더를 한 스레드에서 (기준선) |
| `--render-workers N` | 렌더 스레드 수 (기본 1) |

## 화면

앱을 켜면 **홈**이 나온다. 종이 배경에 로고와 세 가지 선택지가 있고, 손가락 끝을
버튼 위에 **3초간** 올리면 선택된다. 손 위치를 따라다니는 커서가 보인다.

주먹 10초와 `esc`는 어디서나 "나가기"를 뜻하고, 홈에서
나가면 앱이 끝난다.

## 조작

| 손동작 | 동작 |
|---|---|
| 손바닥을 1초 내밀기 | 2초 카운트다운 뒤 `captures/`에 저장. 세는 동안 손을 내리고 포즈를 잡으면 된다 |
| 검지를 1초 이상 세우기 | 손가락 주위에 원형 툴바 표시 |
| 툴바의 한 칸에 1초 머무르기 | 그 칸의 화면으로 전환 (그림 4종 + 웹캠) |
| 주먹을 10초 쥐고 있기 | 한 단계 나가기 (홈에서는 종료) |

| 키 | 동작 |
|---|---|
| `1` / `2` | 동세 크로키 / 인체 도형화 |
| `m` | 전신 ↔ 손 전환 |
| `c` | 캡처 (카운트다운 없이 즉시) |
| `h` | 튜토리얼 열기 |
| `esc` | 한 단계 나가기 (홈에서는 종료) |
| `q` | 프로그램 종료 |

## 튜토리얼

`python main.py --tutorial`로 시작하거나 실행 중에 `h`를
누른다.

| 키 | 동작 |
|---|---|
| 스페이스 | 단계 건너뛰기 |
| `esc` | 튜토리얼 끝내기 |

튜토리얼 중에는 캡처와 종료가 실제로 일어나지 않는다.


## 개발

```bash
python -m pytest tests -q             # 178개
python scripts/render_still.py 사진.jpg  # 두 렌더러를 병렬확인
cd src && python -m gesture_croquis.run --demo   # 동세 크로키 사진 파이프라인 S1~S4
```

## 구조

```
main.py                  
src/
  core/                  단계 간 계약 — 나머지 전부가 이것만 공유한다
    types.py             PerceptionResult, AppState, Screen, Style, Target
    landmarks.py         랜드마크 인덱스와 골격 엣지
    config.py            튜너블 (프레임 예산에 영향을 주는 값은 비용 주석과 함께)
  app/                   실시간 루프
    loop.py              스레드 루프 · 단일 스레드 루프 · 화면 전환 · 키 입력
    home.py              홈 화면
    gallery.py           저장한 그림 보기
    tutorial.py          따라하는 사용법 안내
    pipeline.py          단계 사이의 최신값 슬롯과 워커 스레드
    camera.py            웹캠 입력
    gestures.py          손동작 → 이벤트 변환
    state.py             모드·스타일 상태와 캡처 저장
    hand_roi.py          전신 골격에서 손 ROI 추출
    ui/                  원형 툴바, 상태 표시줄, 손 포인터, 한글 텍스트(PIL)
  perception/            랜드마크 공급. 검출기를 갈아끼우는 지점
    mediapipe_pose.py    MediaPipe Tasks pose / gesture
  render/                드로잉 계약과 공용 도구
    base.py              렌더러 프로토콜, 종이, 좌표 스케일, 획
    outline.py           세그멘테이션 마스크 윤곽
    registry.py          Style → 렌더러
  gesture_croquis/       동세 크로키
    renderer.py          실시간 렌더러 (S4 엔진 / 기하 근사 두 가지)
    realtime.py          PerceptionResult → PoseFrame (3D 배치 + S3)
    s1_keypoints.py …    사진 한 장에서 3D 골격까지 (S1~S3)
    s4_gesture.py        골격 → 스트로크 추상화 (S4)
  constructive_anatomy/  인체 도형화 렌더러
assets/                  로고 (알파 PNG)
assets/tutorial/         예시 포즈 실루엣 (흑백 PNG, 코드가 임계값을 걸어 마스크로 씀)
fonts/                   한글 폰트 — cv2.putText는 ASCII만 그린다
scripts/                 모델 다운로드, 정지 이미지 렌더링
tests/                   카메라·모델 없이 도는 테스트
tools/                   프레임 예산 측정 (저장소에서 추적하지 않음)
```

