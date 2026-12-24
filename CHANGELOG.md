# Changelog

## v1.4.2
- **뒷머리 복수 조합 지원**: `_split_part_tokens` 기반으로 `generate_motion_frames.py`(`compose_modular_hair_prompt`, `_normalize_modular_args`, `_load_seed_rgba_mat`, `resolve_seed_hair_match`, 레이어 합성)에서 쉼표 구분 복수 `hair_back` / `hair_part` 레이어 합성 지원
- **자유 입력 · 모듈 파츠 분리 및 조합 미리보기**: 고정 헤어 조합 프리셋 드롭다운(`partHairPreset` / `HAIR_COMBO_PRESETS`) 제거, 자유 입력(`#partHair` / `#motHair`)과 모듈 선택 분리, 2·5단계 읽기 전용 최종 헤어 프롬프트 미리보기(`#partHairComposedPreview` / `#motHairComposedPreview`) 추가
- **앞머리 3단 구분**: `""`(`미지정 (프롬프트 그대로)`), `"__none__"`(`이마 노출 (no bangs)` → `bare forehead, no bangs`), `bangs_*` 분리로 미지정 시 `no bangs` 태그 충돌 방지
- **헤어 파츠 공용 선택 모달 (`#hairPartsModal`)**: 2·5단계에 펼쳐져 있던 뒷머리 15종·서브 12종 인라인 칩을 `뒷머리 선택 (N)` / `서브 선택 (N)` 버튼과 단일 상태(`state.hairBacks` / `state.hairSubs`) 기반 공용 모달(draft 토글·`전체 해제`·`취소`·`적용`)로 통합

## v1.4.1
- `bangs_one_eye` 69프레임 팩 추가, 구형 `_sub_parts` 및 실험용 `*_two_side_up` 제거

## v1.4.0
- 15 `back_*` × 7 `bangs_*` × 12 `sub_*` 69프레임 모듈형 헤어 팩(`sub_twin_drill`, `bangs_sidelocks` 포함) 추가

## v1.3.0
- `_bald_base` + 10 `back` × 7 `bangs` 모듈형 헤어 파이프라인·UI 지원, `hair_autonomy`(`auto`/`fixed`/`free`) 및 `tools/anchor_picker.py` / `generate_hair_part_local.py` 도입

## v1.2.1
- **스튜디오 UI·편집 기능 강화**: 줌·배경 토글·마술봉(`Magic Wand`) 색상 선택을 지원하는 알파 지우개 에디터, `.bbpack` 불러오기 및 인게임 프리뷰, 표정 시드/IP 컨트롤 및 모션 시드 표시, 프로젝트 상태 자동 복구·비프리셋 헤어 안내 추가
- **파이팅 포즈·표정 8종 품질 및 일관성 개선**: 4종 파이팅 스탠스 프리셋(`high_guard`·`low_guard`·`compact_guard`·`lead_guard`) 분리, 스탠딩 기준 `DualIP`·색상·Lab 피부톤 정렬, `01_neutral` 3/4 흉상 기준 `02..08` 표정 정합, `BiRefNet-ToonOut + isnet-anime` 합의 기반 누끼 전환 및 외곽·하이라이트 보존
- **모션 생성(`1280` 업스케일)·헤어·의상 안정화**: `prepare_inputs` `1280` 작업 해상도 상향, 감은 눈·정수리 프레임(`backfall`·`canvas_rise`·`getup`·`lose`·`sway`) 보정, `wavy hair`·`one-side up` 방향 제어·앞머리/머리끈 보호, 내부 trapped-white 제거(`clean_trapped_hair_white`), `topless` IP-Adapter/LoRA 균형 및 치마 허리밴드·하의 색상 일관성 유지
- **`.bbpack` 최신 툴킷(`v0.1.24`) 규격 반영**: `build_bbpack` 아틀라스 셀 RGB+A 저장 bbox 및 하단 투명 패딩(`Y=1254`) 보존으로 인게임 하단 앵커 정렬·`unpack`/`import_bbpack` 왕복 호환성 확보

## v1.2.0
- **체형 옵션(`standard` / `slim` / `slender`) 도입**: `cv2.distanceTransform` 법선 방향 `cv2.remap`으로 머리·글러브·부츠 크기는 유지하면서 소체 몸통·팔·다리 먹선과 의상 트림을 안쪽으로 축소(2단계 파트 입력·파이팅 Canny·모션 일괄 연동)
- **파트별 캐릭터 입력 & 자동 연동 일원화**: `머리카락`·`눈`·`상의(topless)`·`하의(skirt 자동 감지)`·`글러브·커프`·`신발`·`체형`·`기타` 분리 입력, 한 줄 붙여넣기 분배, 5단계 `하의 색(--shorts-color)` 독립 지원
- **일러스트·표정 생성 품질 개선**: 스탠딩 LoRA(`1.05`)·자세 보강 및 파트별 색 가중치 균형, `01_neutral` 우측 시선·흉상(`0.24` 크롭) 안정화, `cutout_expr_clean()` 얼굴 마스크·크림 배경 누끼 버그 수정 및 파이팅 포즈 `topless` 보강

## v1.1.0
- **표정 시트 구도·시선 개선**: 기본 표정(`01_neutral`) 포트레이트 구도 안정화 및 정면·우측 시선 반영 강화
- **표정 알파 누끼 보완**: `cutout_expr_clean()`의 피부·흰 배경 경계 보호, 유광 검은 상의 하이라이트 보존, `02~08` 외곽 배경 정리 개선
- **Topless(상의 탈의) 파이프라인 지원**: 스탠딩·파이팅 포즈·표정·모션 프레임 생성 및 UI 옵션 연동
- **저장소·릴리즈 구조 정리**: 코드 전용 Git 저장소(`main`)와 Gitea Release 자산 번들(`assets`, `loras`, `win-portable`) 분리
