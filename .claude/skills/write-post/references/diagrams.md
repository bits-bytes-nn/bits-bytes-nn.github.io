# 그림

그림의 위치와 출처 표기 규칙은 `docs/writing.md`의 "Images and diagrams"를 따릅니다. 결과 PNG는 `assets/images/`에 두고 `/assets/images/<이름>.png`처럼 `/`로 시작하는 절대 경로로 참조합니다. 대체 텍스트는 그림이 보여 주는 내용을 한국어로 씁니다.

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

Excalifont, roughness 1, 영어 라벨로 그립니다.

- `assets/images/render-diagrams.sh <이름>`(확장자 없이)으로 PNG를 만듭니다. 스크립트 머리 주석에 적힌 대로 Excalifont TTF가 시스템에 설치돼 있어야 합니다.
- 만든 PNG를 열어 손글씨체로 나왔는지 봅니다. 일반 글꼴로 나오면 `excalidraw-to-png <이름>.excalidraw <cache>/<이름>.svg --svg`로 SVG를 뽑고 headless Chrome에서 `<svg>`를 2배율로 캡처합니다. Chrome은 SVG에 임베드된 woff2 글꼴을 읽습니다.
- 라벨은 ASCII로 씁니다. Excalifont에 없는 글자(`→`, `✓`)가 하나라도 있으면 라벨 전체가 다른 글꼴로 바뀝니다. `->`를 씁니다.
- `.excalidraw` 소스를 PNG 옆에 커밋합니다.

구조(무엇을 보여 주는가), 메시지(한눈에 읽히는가), 모양(겹침·정렬)을 확인하고, 본문을 읽지 않아도 그림이 무엇을 말하는지 알 수 있게 그립니다.
