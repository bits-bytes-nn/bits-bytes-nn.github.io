# 그림

그림의 위치와 출처 표기 규칙은 `docs/writing.md`의 "Images and diagrams"를 따릅니다. 결과 PNG는 `assets/images/`에 두고 `/assets/images/<이름>.png`처럼 `/`로 시작하는 절대 경로로 참조합니다. 대체 텍스트는 그림이 보여 주는 내용을 한국어로 씁니다.

## 참조 이미지를 먼저 확인합니다

직접 그리기 전에 원문 논문이나 공식 개발 문서·오픈소스 저장소에 바로 쓸 수 있는 그림이 있는지 먼저 확인합니다. 이미 알려진 아키텍처·그래프 모델·논문 실험 결과는 손으로 다시 그리기보다 검증된 원문 그림을 넣는 편이 정확하고 읽기 쉽습니다.

- **저장할지 링크할지**: `docs/writing.md`의 "Images and diagrams"를 따릅니다. arXiv 논문 그림만 `assets/images/`에 저장하고, 다른 사이트의 그림은 소유자 것이라 링크로 둡니다. 라이선스가 쓰기를 허락하는지도 먼저 확인합니다.
- **출처와 라이선스 표기**: 외부 그림 바로 아래에 기울임꼴 출처 줄(`*그림: 저자/조직, [출처](URL), Figure N. [라이선스](URL).*`)을 반드시 둡니다. 논문 PDF에서 그림을 잘라 쓸 때도 같은 규칙을 따릅니다.
- **직접 그리는 경우**: 여러 제품·기법을 한 기준(예: 확률적 경계)으로 가로질러 비교하거나, 글 전체를 관통하는 고유 예제(예: 보험 청구 추적)를 도식화할 때만 아래 도구로 직접 그립니다.

## 직접 그릴 때 도구 고르기

그릴 대상에 따라 도구를 고릅니다.

| 그리는 것 | 도구 | 이유 |
|-----------|------|------|
| 클라우드 서비스 아키텍처(AWS/GCP/Azure 구성, 배포 토폴로지) | draw.io | 공식 서비스 아이콘을 정확히 써야 합니다 |
| 그 밖의 개념도, 흐름, 메커니즘, 비교 도식 | Excalidraw | 손글씨 스타일이 블로그 그림과 어울립니다 |

## draw.io

`drawio` 스킬을 씁니다. 서비스 아이콘은 공식 셰이프(`mxgraph.aws4.*`, `mxgraph.gcp2.*`, `mxgraph.azure.*`)로 그리고 사각형과 텍스트로 대신하지 않습니다. 라벨은 영어로 씁니다.

```bash
drawio -x -f png -s 2 -b 10 -o assets/images/<이름>.png assets/images/<이름>.drawio
```

`-e`(임베드) 플래그는 쓰지 않습니다. Claude가 그 PNG를 읽지 못합니다. drawio 스킬은 내보낸 뒤 소스를 지우라고 합니다. 이 블로그는 그와 달리 다시 고칠 수 있게 `.drawio`를 PNG 옆에 커밋합니다(`_config.yml`의 `exclude`가 사이트에서 뺍니다).

## Excalidraw

**영어 라벨 전용**, **Excalifont(`fontFamily: 5`)**, roughness 0~1로 그립니다. Excalidraw 안에 한글을 넣지 않습니다(한글 글리프가 없어 시스템 기본 글꼴로 폴백되며 손글씨 스타일이 깨집니다).

- `script/render-diagrams.sh <이름>`(확장자 없이) 또는 `EXCALIDRAW_CHROMIUM="/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" excalidraw-to-png assets/images/<이름>.excalidraw assets/images/<이름>.png`로 PNG를 만듭니다.
- 만든 PNG는 **반드시 고해상도로 직접 열어 육안 검수**합니다. 손글씨체 적용 여부, 텍스트 잘림, 외곽선 침범, 화살표·라벨 겹침이 하나라도 있으면 좌표를 고쳐 다시 렌더링합니다.
- 일반 글꼴로 나오면 `excalidraw-to-png <이름>.excalidraw <cache>/<이름>.svg --svg`로 SVG를 뽑고 headless Chrome에서 `<svg>`를 2배율로 캡처합니다. Chrome은 SVG에 임베드된 woff2 글꼴을 읽습니다.
- 라벨은 ASCII로 씁니다. Excalifont에 없는 글자(`→`, `✓`)가 하나라도 있으면 라벨 전체가 다른 글꼴로 바뀝니다. `->`를 씁니다.
- `.excalidraw` 소스를 PNG 옆에 커밋합니다.

구조(무엇을 보여 주는가), 메시지(한눈에 읽히는가), 모양(겹침·정렬)을 확인하고, 본문을 읽지 않아도 그림이 무엇을 말하는지 알 수 있게 그립니다. draw.io PNG도 내보낸 직후 똑같이 고해상도로 육안 검수합니다.
