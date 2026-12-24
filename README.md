# BloomBlow Studio (`v1.4.2`)

ComfyUI + SDXL(`Animagine XL 3.1`) 기반 BloomBlow 복서 일러스트·표정 8종·모션 69프레임·`.bbpack` 생성 스튜디오입니다.

## 사전 요구사항
- **OS**: Windows (포터블 런처 `BloomBlow-Studio.exe` 기준)
- **GPU**: NVIDIA GPU 및 최신 드라이버
- **ComfyUI**: 별도 설치 필요 (예: `ComfyUI_windows_portable\ComfyUI` — `main.py` 포함 폴더)
- **Python**: 포터블 런타임(`win-portable.zip`) 사용 시 **별도 설치 불필요** (`python_embeded/` 내장). 직접 실행 시 Python 3.11+ 권장

## 저장소 구성
- **Git 추적 대상(코드·문서)**:
  - `bloomblow_studio.py`: 로컬 HTTP 서버 및 ComfyUI/ONNX 작업 오케스트레이션
  - `bloomblow_studio.html`: 6단계 스튜디오 웹 UI (모듈형 헤어 조합 모달 포함)
  - `generate_illust_frames.py`: 스탠딩·파이팅 포즈·표정 8종 시트·`.bbpack` 생성 파이프라인
  - `generate_motion_frames.py`: `the-seed` · `_bald_base` · 모듈형 헤어 기반 모션 69프레임·GIF 생성 및 AI 배경 정리
  - `generate_hair_part_local.py`, `tools/anchor_picker.py`: 모듈형 헤어 파츠 로컬 생성 및 6점 앵커 피커 도구
  - `studio_config.example.json`: 로컬 설정 템플릿
  - `requirements.txt`, `사용설명서.html`, `CHANGELOG.md`
- **GitHub Release 보관 대상(`.gitignore` 제외)**:
  - `BloomBlow-Studio-v1.4.1-assets.zip`: `assets/the-seed/` 기본 소체 13종 + `_bald_base` + 모듈형 헤어 35팩 (`v1.4.1` Pre-release 공용)
  - `BloomBlow-Studio-v1.2.0-loras.zip`: `loras/` BloomBlow 전용 LoRA 2종 (`v1.2.0` 공용)
  - `BloomBlow-Studio-v1.2.0-win-portable.zip`: `python_embeded/` + `BloomBlow-Studio.exe` 윈도우 포터블 런타임 (`v1.2.0` 공용)

## 설치 방법 (새 PC 처음 세팅)

### 1. 저장소 클론
```powershell
git clone https://github.com/ih0615/BloomBlow-Studio.git
cd BloomBlow-Studio
```

### 2. GitHub Releases 자산 번들 압축 해제
[GitHub Releases](https://github.com/ih0615/BloomBlow-Studio/releases)에서 아래 zip을 내려받아 **저장소 루트(`bloomblow_studio.py`가 있는 위치)**에 압축 해제합니다.

| 구분 | 파일명 | 배포 태그 | 설명 |
| --- | --- | --- | --- |
| 공통 필수 | `BloomBlow-Studio-v1.4.1-assets.zip` | `v1.4.1` | `assets/the-seed/` 기본 소체·모듈형 헤어 팩 |
| 공통 필수 | `BloomBlow-Studio-v1.2.0-loras.zip` | `v1.2.0` | `loras/` 전용 LoRA 2종 |
| Windows 포터블 | `BloomBlow-Studio-v1.2.0-win-portable.zip` | `v1.2.0` | `python_embeded/` + `BloomBlow-Studio.exe` |

압축 해제 후 아래와 같은 폴더 구조가 되어야 합니다:
```text
BloomBlow-Studio/
├─ bloomblow_studio.py
├─ BloomBlow-Studio.exe          # win-portable 사용 시
├─ python_embeded/               # win-portable 사용 시
├─ assets/
│  └─ the-seed/                  # _bald_base, _hair_parts, 기본 스타일 13종
└─ loras/                        # 전용 LoRA 2종
```

### 3. 설정 파일 준비 (선택)
`studio_config.example.json`을 `studio_config.json`으로 복사해 `comfy_dir` / `project_dir`를 미리 지정하거나, 생략하고 실행 후 **1단계 화면**에서 폴더를 선택해도 자동으로 저장됩니다.

### 4. Studio 실행
- **포터블 런처(권장)**: `BloomBlow-Studio.exe` 더블클릭 → 브라우저에서 `http://127.0.0.1:8788/` 자동 오픈
- **Python 직접 실행**:
  ```powershell
  pip install -r requirements.txt
  python bloomblow_studio.py
  ```
- **포트 변경 / LAN 접속**:
  ```powershell
  # 다른 포트 사용
  python_embeded\python.exe bloomblow_studio.py --port 8790

  # 같은 네트워크의 다른 PC에서 접속 (Windows 방화벽 8788 인바운드 허용 필요)
  BloomBlow-Studio.exe --host 0.0.0.0 --port 8788
  ```

### 5. ComfyUI 연결 및 모델·노드 자동 다운로드 (최초 1회)
누락된 모델/노드가 있으면 자동으로 **1. 셋팅** 화면이 열립니다.
1. **작업 대상 폴더**: 캐릭터별 이미지·모션·`.bbpack`을 저장할 폴더를 선택하고 `폴더 불러오기 / 전환`을 누릅니다.
2. **ComfyUI 폴더**: `ComfyUI` 폴더(`main.py` 포함) 또는 상위 포터블 폴더 경로를 지정한 뒤 **`⚙ 경로 저장 · 누락 항목 자동 다운로드`**를 누릅니다.
   - 아래 8개 항목이 순서대로 자동 설치됩니다 (SHA-256 검증 + 끊김 시 `.part` 이어받기 지원):
     - 커스텀 노드: `comfyui-ipadapter`
     - 전용 LoRA: `models/loras/bloomblow/` (실행 시 자동 동기화)
     - 체크포인트: `models/checkpoints/animagine-xl-3.1.safetensors`
     - ControlNet: `models/controlnet/controlnet-canny-sdxl-1.0.safetensors`
     - IP-Adapter: `models/ipadapter/ip-adapter-plus_sdxl_vit-h.safetensors`
     - CLIP Vision: `models/clip_vision/CLIP-ViT-H-14-laion2B-s32B-b79K.safetensors`
     - 누끼 ONNX: `models/rembg/birefnet-toonout.onnx`, `isnet-anime.onnx`
3. 상단 바의 **`ComfyUI 시작`** 버튼을 눌러 우측 상태가 초록색(`ComfyUI 실행 중 (:8188)`)으로 바뀌면 준비 완료입니다.

## 기존 버전에서 업데이트
```powershell
git pull origin main
```
- `v1.2.x` 이하에서 `v1.3.0+`로 올라올 때는 **`BloomBlow-Studio-v1.4.1-assets.zip`**도 내려받아 기존 `assets/the-seed/`를 백업한 뒤 교체하세요 (`loras/`·`win-portable`은 `v1.2.0` 공용 그대로 유지).
- 업데이트 후에는 실행 중인 Studio를 재시작하고 브라우저에서 **`Ctrl + F5`**로 강력 새로고침하세요.

## 상세 문서 · 문제 해결
- **전체 작업 가이드**: 웹 UI 상단 `? 설명서` 버튼 또는 `사용설명서.html` (`http://127.0.0.1:8788/guide`)
- **변경 이력**: [CHANGELOG.md](CHANGELOG.md)
- **다운로드 중단/재개**: 다시 `⚙ 경로 저장 · 누락 항목 자동 다운로드`를 누르면 `.part` 파일에서 이어받기됩니다.
- **환경변수(고급)**: `BLOOMBLOW_COMFY_DIR`, `BLOOMBLOW_COMFY_PY`, `BLOOMBLOW_SEED_ROOT`, `BLOOMBLOW_PROJECT_DIR`, `BLOOMBLOW_COMFY_URL`로 기본 경로·포트를 덮어쓸 수 있습니다.
