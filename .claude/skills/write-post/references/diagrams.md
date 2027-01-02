# 그림

그림의 저장 위치, 외부 그림 저장·링크 구분, 라이선스·출처 줄 표기 규칙은 `docs/writing.md`의 "Images and diagrams"를 정본으로 따릅니다. 이 파일에는 도구 선택, 렌더링 명령, 육안 검수 절차만 둡니다.

## 1. 참조 이미지를 먼저 확인하기

직접 그리기 전에 원문 논문·공식 개발 문서·오픈소스 저장소에 검증된 그림이 있는지 먼저 확인합니다. 기존 아키텍처·데이터 모델·실험 결과 그림이 있고 라이선스가 허용하면, 손으로 다시 그리기보다 원문 그림을 `docs/writing.md` 규칙대로 삽입하거나 링크합니다.

직접 그리는 경우는 여러 제품·기법을 한 기준축으로 가로질러 비교하거나, 글 전체를 관통하는 고유 실행 예제를 도식화할 때로 좁힙니다.

## 2. 도구 고르기

| 그리는 것 | 도구 | 이유 |
|-----------|------|------|
| 클라우드 서비스 아키텍처(AWS/GCP/Azure 구성, 배포 토폴로지) | draw.io | 공식 서비스 아이콘을 정확히 써야 합니다 |
| 그 밖의 개념도, 흐름, 메커니즘, 비교 도식 | Excalidraw | 손글씨 스타일이 블로그 톤과 맞습니다 |

## 3. draw.io

`drawio` CLI(`command -v drawio`)와 공식 클라우드 셰이프(`mxgraph.aws4.*`, `mxgraph.gcp2.*`, `mxgraph.azure.*`)를 씁니다. 사각형과 텍스트로 공식 아이콘을 대신하지 않고, 라벨은 영어로 씁니다.

```bash
drawio -x -f png -s 2 -b 10 -o assets/images/<이름>.png assets/images/<이름>.drawio
```

- `-e`(XML 임베드) 플래그는 쓰지 않습니다(일부 이미지·비전 리더가 임베드 PNG를 읽지 못합니다).
- `.drawio` 소스는 재편집할 수 있게 PNG 옆에 커밋합니다(`_config.yml`의 `exclude`가 사이트 출력에서 뺍니다).
- `drawio` CLI가 설치돼 있지 않으면 사용자에게 알리고 설치 또는 대안 렌더링 경로를 확인합니다.

## 4. Excalidraw

`docs/writing.md` 기준대로 **영어 라벨**, **Excalifont(`fontFamily: 5`)**, ASCII 화살표(`->`), roughness 0~1로 작성하고 `.excalidraw` 소스를 PNG 옆에 커밋합니다(`scripts/precheck.rb`가 JSON의 `fontFamily`, 한글, 미지원 기호를 자동 검사합니다).

### 렌더링 명령 (정본)

```bash
script/render-diagrams.sh <이름>   # 확장자 제외
```

`excalidraw-to-png`로 PNG를 바로 뽑으면 Resvg가 woff2 `@font-face`를 해석하지 못해 시스템 기본 글꼴로 폴백됩니다. 반드시 `script/render-diagrams.sh`를 써서 시스템에 설치된 `Excalifont.ttf`로 렌더링합니다.

- **예외 폴백:** `Excalifont.ttf`가 없는 환경에서만 `excalidraw-to-png assets/images/<이름>.excalidraw ~/.cache/write-post/<slug>/<이름>.svg --svg`로 SVG를 뽑아 Chromium/Chrome(OS별 실행 경로 사용)에서 2배율로 캡처합니다.

## 5. 고해상도 육안 검수 (필수)

draw.io와 Excalidraw 모두 PNG를 생성한 직후 고해상도로 직접 열어 아래 4가지를 확인합니다. 하나라도 어긋나면 좌표를 고쳐 다시 렌더링합니다.

1. **글꼴:** Excalifont 손글씨체가 실제로 적용됐는지(일반 산세리프 폴백 없음)
2. **가독성:** 텍스트 잘림, 박스 외곽선 침범, 화살표·라벨 겹침 없음
3. **자립성:** 본문을 읽지 않아도 그림과 한국어 대체 텍스트만으로 핵심 구조가 읽히는지
4. **출처:** 외부 그림·재작도 그림 바로 아래에 `docs/writing.md` 형식의 출처·라이선스 줄이 있는지
