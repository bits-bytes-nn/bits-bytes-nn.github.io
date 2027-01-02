---
name: write-post
description: 이 Jekyll 블로그 저장소에 손으로 쓰는 한국어 심층 글(Insights, 직접 쓰는 기술 가이드)과 그 영어 번역본을 씁니다. 리서치, 개요 합의, 집필, 그림, 빌드, 사실 검증·독자 테스트·판정 루프, 렌더링 확인까지 진행합니다. 사용자가 새 글이나 포스트를 쓰자고 하거나 `/write-post`를 호출할 때 사용합니다. 논문 리뷰·요약·서베이와 문서 URL로 만드는 기술 가이드는 scholar-lens 스킬이 맡습니다.
---

# Write Post

손으로 쓰는 글을 리서치부터 게시 직전까지 맡습니다. 블로그 규칙의 정본은 저장소 문서에 있고, 이 스킬에는 작업 순서와 검증 절차만 둡니다.

- 글의 모양, 사실, 자연스러운 한국어: `docs/writing.md`의 "Prose"
- 프런트매터, 날짜, 태그, 표지, 번역, 수식, 이미지: `docs/writing.md`의 해당 절
- 빌드 게이트: `docs/operations.md`의 "Checks before pushing"

규칙이 바뀌면 저장소 문서만 고칩니다. 이 스킬에 같은 규칙을 다시 적지 않습니다.

## 참고 파일

| 파일 | 읽는 때 |
|------|---------|
| `references/research.md` | 2단계. 원문 확보, 출처 등급, 근거 대장 |
| `references/style.md` | 4단계 집필과 퇴고. 실측된 한국어 버릇, 수정 순서, 과교정·재작성 경계 |
| `references/diagrams.md` | 5단계. 참조 이미지 검토, draw.io·Excalidraw 렌더링과 육안 검수 |
| `references/rubric.md` | 7단계 판정. 독립 평가 기준(`A–F`, `I1–I2`, `T1–T3`)과 통과선 |
| `references/evaluation.md` | 7단계. 사전 점검, 사실 검증, 독자 테스트, 판정, `validate_judge.rb`, 루프 |
| `evals/human-fixes.yml` | 7단계 회귀 검사 목록(`deterministic`·`judge`·`visual`) |
| `evals/README.md` | 이 스킬 자체를 고치고 검증할 때(Tier 0/1/2 평가) |

## 인자

호출할 때 말로 기본값을 바꿀 수 있습니다(예: "라운드 2번만", "기존 글 개정 모드").

| 인자 | 기본값 | 설명 |
|------|--------|------|
| `mode` | `new` | `new`(새 글), `revise`(게시된 글 개정·갱신), `series`(다부작 시리즈) |
| `topic` / `source` / `outline` | 호출 시 제공 | 주제, 1차 출처 URL, 개요. 빠지면 먼저 묻습니다 |
| `post_type` | 입력에서 추론 | `categories[0]` (`Insights` 또는 `Tech Guides`). 판정 기준과 리서치 깊이가 달라집니다 |
| `research_depth` | Tech Guides와 깊은 Insights는 `deep` | `deep`이면 교차 심층 리서치를 수행하고, `light`이면 공식 문서·릴리스 노트 중심으로 훑습니다 |
| `max_rounds` | 3 | 품질 게이트 루프의 최대 반복 횟수 |
| `lang` | `ko` | `en`이면 아래 "영어 번역본" 절차를 따릅니다 |

분량 목표는 없습니다. 분량은 개념 난이도에 맞추고 군더더기는 결함으로 봅니다.

## 작업 공간

임시 파일은 저장소 밖 `~/.cache/write-post/<slug>/`에 둡니다.

- `plan.md`: 독자 질문, 핵심 논지 한 문장, H2 뼈대(3단계)
- `sources/`: 받아 둔 원문, `ledger.md`: 근거 대장(2단계)
- `eval/round-<n>/`: 라운드별 검증·판정 JSON(`step1-precheck.json`, `step2-facts.json`, `step3-reader.json`, `step4-judge.json`, `gate-verdict.json`)
- `site/`: 8단계 로컬 렌더링 확인용 임시 빌드 디렉터리

저장소 안에 두면 Jekyll이 사이트로 복사하고 `validate-site.sh`가 실패합니다. 글이 머지되고 예정된 번역까지 끝나면 이 폴더는 `trash`(Linux는 `rm -rf`)로 지웁니다.

## 작업 흐름

순서대로 진행합니다. 막히면 추측하지 말고 사용자에게 묻습니다.

1. **입력 확정.** `mode`, `post_type`, `slug`, 주제, 1차 출처, 독자가 이 글을 읽고 내릴 결정을 정합니다. 이해관계 공개 문구가 필요한지 확인하고, 인용할 모든 자료·수치·예제가 공개 저장소에 게시 가능한지(내부·고객·비공개 정보 배제) 점검합니다.
2. **리서치.** `references/research.md`를 따릅니다. 결과물은 초안이 아니라 근거 대장(`ledger.md`)과 원문 파일(`sources/`)입니다. 본문의 사실 주장은 모두 대장의 원문 구절로 확인할 수 있어야 합니다.
3. **독자 질문과 개요 합의 (승인 관문).** 독자 역할(실무 엔지니어, 아키텍트, 보안 담당 등)별로 질문을 8~12개 뽑고, 이를 바탕으로 H2 뼈대와 핵심 논지 한 문장을 `plan.md`에 정리해 사용자에게 보여 줍니다. 사용자가 이미 개요를 확정했거나 자율 진행을 명시한 경우가 아니면, `plan.md` 승인을 받은 뒤 집필로 넘어갑니다.
4. **집필.** `docs/writing.md`의 "Prose"를 정본으로 따르고, `references/style.md`의 버릇과 퇴고 경계를 지킵니다. 수치, API 이름, 한도는 `ledger.md`에서 그대로 옮깁니다.
5. **그림.** 필요한 곳에만 넣습니다. `references/diagrams.md`와 `docs/writing.md`의 "Images and diagrams"를 따르고, 렌더링된 PNG는 고해상도로 육안 검수합니다.
6. **빌드 게이트.** `docs/operations.md`의 "Checks before pushing" 게이트를 임시 빌드 디렉터리(`~/.cache/write-post/<slug>/site`)로 모두 통과시킵니다. 깨진 초안은 평가하지 않습니다.
7. **품질 게이트.** `references/evaluation.md` 순서대로 사전 점검(`precheck.rb --json`), 사실 검증(선행 수정), 일반 개발자 독자 테스트, 독립 루브릭 판정(`references/rubric.md`), 결정론적 통과 판정(`validate_judge.rb`)을 수행하고, 미달 시 수정 후 재검증합니다.
8. **렌더링 확인.** `jekyll serve`를 직접 띄우지 말고(`_site/`와 `site.url` 오염 방지), 6단계에서 빌드한 임시 디렉터리를 정적 서버로 열어 수식, 그림, 표, 라이트박스, 링크가 실제로 깨지지 않는지 확인합니다.
   ```bash
   python3 -m http.server 4173 -d ~/.cache/write-post/<slug>/site
   ```
   브라우저 자동화나 로컬 브라우저로 확인하고, 브라우저 도구가 없는 환경이면 확인 불가 항목을 최종 보고에 명시합니다.
9. **커밋·PR 및 머지 후 처리.**
   - **9a. 커밋·PR (사용자 승인 필수):** 사용자 승인을 받은 뒤에만 커밋·푸시·PR 생성을 진행합니다. PR 설명에는 게이트 결과 요약, 남은 `UNVERIFIED` 주장, 사용자 판단 항목을 적습니다.
   - **9b. 머지 후 후속 작업:** PR이 머지된 뒤에 `docs/operations.md`의 "Published URLs" 절차(`script/check-plugin-output.rb <site_dir> --record`)로 `script/published-urls.txt`에 URL을 기록하고, 예정된 영어 번역이 없으면 `~/.cache/write-post/<slug>/` 캐시를 정리합니다.

## 모드별 추가 규칙

### 기존 게시 글 개정 (`mode: revise`)

- 기존 파일의 슬러그, `date:`, `categories:`, 기존 이미지 파일명(`<slug>-<n>.png`)을 바꾸지 않습니다. 불가피하게 URL이 바뀌면 `docs/writing.md`대로 `redirect_from`을 추가합니다.
- 게시 이후 실질 수정이 있으면 프런트매터에 `modified: YYYY-MM-DD`를 넣습니다.
- 영어 번역본(`-en.md`)이 이미 있으면 구조·수치·링크·그림 변경을 두 글에 함께 반영하고 `precheck.rb`로 쌍둥이 정합성을 확인합니다.
- 원래 캐시가 없으면 변경하거나 재검증할 주장에 대해서만 축소판 `ledger.md`와 `sources/`를 다시 구성합니다.
- `scholar-lens`로 생성된 글을 수동으로 고치는 경우에는 `AGENTS.md` 규칙대로 PR 설명에 원문 값과 수정 항목을 남깁니다(재생성 시 덮어쓰기 방지).

### 다부작 시리즈 (`mode: series`)

- 공유 작업 공간 `~/.cache/write-post/<series-slug>/series-manifest.md`에 각 편의 예정 슬러그·URL, 정확한 `title:` 앵커, 장 번호 포인터, 공유 실행 예제의 ID·수치를 먼저 고정합니다.
- 7단계 독자 테스트와 판정 브리프에 형제 편 초안(또는 게시본) 경로와 `series-manifest.md`를 함께 넣고, `validate_judge.rb`에 `--series` 옵션을 붙여 횡단 정합성을 검증합니다.

## 영어 번역본 (`lang: en`)

한국어 글이 확정·머지된 뒤에 그 글을 원본으로 번역합니다. 새 리서치는 하지 않습니다.

- 파일명과 프런트매터는 `docs/writing.md`의 "Translations"를 따릅니다(`<slug>-en.md`, `lang: en`, 그리고 한국어 원본에도 `lang: ko`와 같은 `translation_id`를 함께 넣습니다).
- 수치, 인용, 링크, 그림은 한국어 글과 일치시키고, 대체 텍스트·캡션·외부 그림 출처 줄(`*Figure: ...*`)만 영어로 옮깁니다.
- 번역 중 한국어 글의 오류를 발견하면 두 글을 함께 고칩니다.
- 7단계에서는 `precheck.rb`로 언어 무관 구조 게이트(이모지, 본문 H1, 참고문헌 URL 1:1 일치, `<ol>` 번호 연속성, Excalidraw JSON, **KO↔EN 쌍둥이 정합성**)를 통과시키고, 한국어 원본(및 남아 있는 `ledger.md` 또는 인용 URL)과 대조해 사실·수치 번역 오류만 검증합니다. 한국어 문체 판정은 생략합니다. 빌드 게이트와 8단계는 동일하게 거칩니다.

## 끝낼 때 보고

- 게이트 결과: 빌드 게이트, `precheck.rb`에서 고친 것과 남긴 것, 사실 검증(검증·수정·약화·삭제·미확인 건수), 독자 테스트, 최종 판정 점수(`validate_judge.rb` 결과)
- 고치지 않은 지적과 그 이유
- 기준일이 있는 사실(제품 기능, 가격, 한도)과 다시 확인할 시점
