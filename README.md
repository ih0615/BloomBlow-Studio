# BloomBlow Studio (`v1.4.2`)

ComfyUI + SDXL(`Animagine XL 3.1`) 기반 BloomBlow 복서 일러스트·표정 8종·모션 69프레임·`.bbpack` 생성 스튜디오입니다.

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

## 새 환경 세팅 방법
1. 저장소를 클론합니다:
   ```powershell
   git clone https://github.com/ih0615/BloomBlow-Studio.git
   ```
2. [GitHub Releases](https://github.com/ih0615/BloomBlow-Studio/releases)에서 자산 번들을 내려받아 저장소 루트에 압축 해제합니다:
   - 공통 필수: `BloomBlow-Studio-v1.4.1-assets.zip`, `BloomBlow-Studio-v1.2.0-loras.zip`
   - Windows 포터블 실행 시 추가: `BloomBlow-Studio-v1.2.0-win-portable.zip`
3. `studio_config.example.json`을 `studio_config.json`으로 복사해 `comfy_dir` / `project_dir`를 환경에 맞게 지정하거나, 실행 후 1단계 화면에서 폴더를 선택합니다.
4. 실행:
   - 포터블 런처: `BloomBlow-Studio.exe`
   - 직접 실행: `pip install -r requirements.txt` 후 `python bloomblow_studio.py`
