---
layout: post
title: "SGLang Internals and Production Serving: From RadixAttention to Router"
date: 2026-12-17 23:15:43
description: "SGLang의 RadixAttention과 HiCache 3계층 KV 캐시, DP 어텐션과 캐시 인지 sgl-router, 디퓨전 병렬화와 Prometheus 메트릭 운영까지 프로덕션 서빙 구조와 설정을 정리합니다."
categories: ["Tech Guides", "Language-Models"]
tags: ["RadixAttention", "HiCache", "KV-Cache-Offloading", "Cache-Aware-Routing", "Prometheus-Metrics", "Model-Serving"]
cover: /assets/images/language-models.jpg
use_math: true
---
## TL;DR

SGLang은 저지연·고처리량 추론을 목표로 설계된 서빙 프레임워크입니다. 그 바탕은 RadixAttention(요청 사이에 겹치는 접두사의 KV를 radix 트리에서 찾아 재사용하는 어텐션 캐시), 프리픽스 캐싱, 멀티 GPU 병렬화입니다. 주요 오픈 모델 계열을 올릴 수 있고, 쓰던 Hugging Face 체크포인트와 OpenAI 방식 클라이언트도 그대로 쓸 수 있습니다. 하드웨어도 NVIDIA GPU에 한정되지 않고 CPU, TPU, NPU 계열까지 네이티브로 다룹니다. RadixAttention에서 보듯 설계의 핵심은 이미 계산한 KV를 다시 만들지 않는 데 있고, 이 재사용 범위를 GPU 밖까지 넓힌 것이 HiCache입니다. HiCache는 GPU HBM을 L1, CPU DRAM을 L2, 외부 스토리지를 L3로 둡니다. 요청이 오면 가장 가까운 계층에서 KV를 끌어올리고, 세 계층 어디에도 없는 부분만 재계산합니다. L2는 인스턴스 전용이어서 인스턴스 사이의 공유는 L3를 거쳐야 합니다. L3 백엔드는 `HiCacheStorage` 인터페이스 뒤에서 바꿔 끼울 수 있습니다. 

규모를 키우는 방법은 모델 구조에 따라 다릅니다. DeepSeek 같은 MLA(Multi-head Latent Attention) 모델은 KV 헤드가 하나뿐이어서, 8 GPU에 TP를 걸면 KV 캐시가 모든 GPU에 중복됩니다. 그래서 이런 모델은 어텐션에만 데이터 병렬을 적용하는 DPA를 씁니다. 각 레플리카가 자체 KV 캐시를 가지므로 KV가 중복되지 않고, MoE는 전문가 병렬로 나눕니다. 서버를 여러 대로 늘릴 때는 부하, KV 프리픽스 매치, 세션 친화도로 워커를 고르는 Rust 기반 `sgl-router`를 앞에 두는 구성이 권장됩니다. SGLang v0.4 블로그의 8x A100 벤치마크에서는 캐시 인지 라우팅으로 처리량이 82,665에서 158,596 token/s로 올랐고, 캐시 적중률은 20%에서 75%가 되었습니다. SGLang은 LLM 말고도 이미지·비디오 디퓨전 모델을 서빙합니다. 디퓨전 모델에서는 TP(텐서 병렬), Ulysses(all-to-all로 시퀀스 분할을 어텐션 안에서 헤드 분할로 바꾸는 시퀀스 병렬), Ring(링 어텐션 방식 시퀀스 병렬) 같은 병렬 축을 서로 조합합니다. 노드 간 TP는 통신 비용이 가장 크므로 TP는 노드 안에 두고 다른 축을 바깥에 둡니다. 요청마다 긴 공통 접두사가 반복되는 멀티턴 대화와 에이전트 워크로드가 SGLang의 장점을 가장 크게 살리는 사용처입니다.

## 매 턴 같은 프롬프트를 다시 프리필하는 비용과 SGLang의 자리

멀티턴 대화와 에이전트 요청은 매번 거의 같은 긴 접두사를 다시 보냅니다. 요청마다 프롬프트 전체를 처음부터 프리필(prefill)하는 서빙 방식은 이런 워크로드에서 연산의 대부분을 이미 계산한 KV를 다시 만드는 데 씁니다.

에이전트 요청 하나를 떠올려 보면 구조가 잘 보입니다. 시스템 프롬프트, 툴 정의, 지금까지의 대화 기록이 앞에 고정되어 있고, 새 턴에서 바뀌는 부분은 끝에 붙는 사용자 메시지나 툴 실행 결과 정도입니다. 트랜스포머(transformer)는 앞 토큰이 같으면 그 위치의 KV도 같기 때문에, 이전 턴에서 만든 KV를 보관해 두면 새로 붙은 부분만 계산해도 됩니다.

가상의 숫자로 차이를 계산해 보겠습니다. 시스템 프롬프트와 툴 정의가 3,000토큰이고 턴마다 200토큰이 더해지며, 모델 출력은 계산에서 뺀다고 가정합니다. $$k$$번째 턴의 프롬프트 길이는 $$3000 + 200k$$이므로, 캐시 없이 10턴을 처리하면 프리필하는 토큰은 다음과 같이 늘어납니다.

$$
\sum_{k=1}^{10} (3000 + 200k) = 30000 + 200 \cdot 55 = 41000
$$

접두사를 재사용하면 첫 턴의 3,000토큰과 매 턴 새로 붙는 200토큰만 계산하므로 합계는 $$3000 + 10 \cdot 200 = 5000$$토큰입니다. 10턴 전체의 프리필 토큰 합계가 8배가량 차이 나고, 턴마다 새로 붙은 200토큰만 프리필하면 되므로 각 턴의 첫 토큰 지연(time to first token)도 줄어듭니다. 턴이 길어지거나 여러 에이전트가 같은 툴 정의를 공유하면 격차는 더 벌어집니다.

SGLang은 이 재사용을 애플리케이션이 아니라 서빙 런타임에서 처리합니다. RadixAttention, 프리픽스 캐싱(prefix caching), 멀티 GPU 병렬화를 바탕으로 저지연·고처리량 추론을 목표로 설계되었습니다. 

클라이언트 쪽 인터페이스도 익숙한 형태입니다. SGLang은 Llama, Qwen, DeepSeek 등 폭넓은 모델을 지원하고 Hugging Face 및 OpenAI API와 호환됩니다.  OpenAI SDK로 작성한 에이전트 코드라면 엔드포인트 주소를 SGLang 서버로 바꾸는 것부터 시작합니다.

하드웨어 선택 폭도 넓습니다. NVIDIA, AMD, Intel Xeon, Google TPU, Ascend NPU, Moore Threads MUSA 가속기를 네이티브로 지원합니다. 운영 규모 면에서는 전 세계 40만 개가 넘는 GPU에서 매일 수조 개의 토큰을 생성하는 프로덕션 배포에 쓰이고 있으며, 비영리 오픈소스 조직 LMSYS가 프로젝트를 호스팅합니다.

예제 워크로드는 이런 반복 접두사가 실제로 생기는 형태로 잡았습니다. 에이전트 루프가 돌수록 툴 정의와 대화 기록이 매 요청 앞부분에 반복되므로, 프리픽스 재사용이 겨냥하는 바로 그 형태의 워크로드입니다.

## GPU·CPU·외부 저장소를 잇는 HiRadixTree 기반 3계층 KV 캐시

HiCache는 GPU 메모리에 다 담기지 않는 KV를 CPU 메모리와 외부 저장소까지 내려 보관하고, 요청이 오면 가장 가까운 계층에서 다시 끌어올려 재계산을 세 계층 어디에도 없는 부분으로만 줄입니다. GPU HBM이 L1, CPU DRAM이 L2, 외부 스토리지가 L3입니다.

### 위치까지 기록하는 radix 트리 노드

HiRadixTree는 RadixAttention의 radix 트리를 확장한 구조입니다. 노드 하나가 연속 토큰 구간의 KV를 나타내는 점은 같지만, HiRadixTree는 그 KV가 GPU, CPU, L3 중 어디에 있는지, 또는 여러 계층에 동시에 있는지도 함께 기록합니다. 로컬 계층(L1, L2)은 정확한 저장 주소까지 메타데이터로 유지합니다. L3 메타데이터는 저장하지도, 계속 동기화하지도 않습니다. L3 데이터에 접근할 때마다 백엔드에 실시간으로 질의해 데이터 존재 여부와 위치를 알아냅니다.

계층마다 히트가 났을 때 해야 할 일과 공유 범위가 다릅니다. 세 계층을 나란히 놓으면 차이가 드러납니다.

| 계층 | 매체 | 히트 시 처리 | 인스턴스 간 공유 |
| --- | --- | --- | --- |
| L1 | GPU HBM | 바로 재사용 | 불가 |
| L2 | CPU DRAM | L1으로 적재 | 불가(인스턴스 전용) |
| L3 | 외부 저장소 백엔드 | L2로 가져온 뒤 L1으로 적재 | 백엔드 설정에 따라 가능 |

L2는 한 인스턴스 프로세스가 소유하는 노드 로컬 메모리입니다. 같은 노드의 두 인스턴스라도 서로의 L2를 읽지 못하고, 인스턴스 0이 만든 KV는 L3에 도달한 뒤에야 인스턴스 1에 보입니다. L3를 정말 공유할지는 백엔드 구성이 정합니다. `file` 백엔드는 기본으로 `/tmp/hicache`에 쓰기 때문에, 그 경로가 공유 마운트가 아니면 노드 로컬에 머뭅니다. 나중에 MiniCPM5-2B 서버를 sgl-router 뒤 여러 레플리카로 늘리면, 레플리카끼리 툴 정의 접두사를 나눠 쓰는 통로는 L3뿐입니다.

L2 크기는 `--hicache-ratio`로 정합니다. 디바이스 KV 풀 대비 호스트 풀의 비율이며, 지정하지 않으면 캐시 모드에서 2.0이 됩니다. v0.5.1에서도 기본값은 2.0입니다. `--hicache-size`를 주면 비율 대신 랭크당 GB 단위로 크기를 고정합니다. 다만 크기를 키울수록 히트율이 선형으로 오르지는 않아서, 자주 쓰이는 토큰이 대부분 캐시에 들어간 뒤로는 이득이 작아집니다. HiCache 자체는 `--enable-hierarchical-cache`를 켜야 동작합니다.

### 임계값과 타임아웃이 제어하는 L3 프리페치

로컬 매치가 끝나면 L1과 L2에서 찾지 못한 부분을 놓고 L3에 이어지는 연속 매치 구간의 메타데이터를 질의합니다. L3 히트 길이가 임계값(기본 256토큰)을 넘을 때만 L2로 끌어오는 프리페치(prefetch)가 시작됩니다. 임계값은 `--hicache-storage-backend-extra-config`에 JSON 문자열을 주거나, `@`를 붙인 TOML/JSON/YAML 파일 경로를 넘겨 `prefetch_threshold`로 바꿉니다.

프리페치를 언제 멈출지는 `--hicache-storage-prefetch-policy`로 고릅니다. `best_effort`는 GPU가 프리필을 시작할 수 있게 되면 기다리지 않고 바로 멈춥니다. `wait_complete`는 프리페치가 전부 끝날 때까지 기다립니다. `timeout`은 정해진 시간이 지나거나 완료되면 멈추며, 적절한 타임아웃이 SLO를 맞추는 데 도움이 되므로 프로덕션에 권장됩니다. 어느 정책이든 멈춘 시점까지 가져온 데이터는 로컬 데이터와 합쳐 프리필에 쓰입니다.

`timeout` 정책의 제한 시간은 토큰 수에 비례해 늘어납니다.

```text
timeout = prefetch_timeout_base + prefetch_timeout_per_ki_token * num_token_to_fetch / 1024
```

`prefetch_timeout_base`는 스케줄링이나 동기화처럼 토큰 수와 무관한 오버헤드를 나타내며 기본값은 1초입니다. `prefetch_timeout_per_ki_token`은 1024토큰당 더해지는 시간으로 기본값은 0.25초입니다. 

### 어느 계층으로 언제 내려 쓸지 정하는 세 가지 라이트백 정책

라이트백(write-back)은 자주 쓰이는 KV를 L1에서 L2, L3로 옮겨 더 크고 오래가는 저장과 인스턴스 간 공유를 가능하게 합니다. 정책은 `--hicache-write-policy`로 고르며 선택지는 셋입니다.

- `write_through`: 접근할 때마다 즉시 다음 계층에 씁니다. 대역폭이 충분하면 캐시 이득이 가장 큽니다.
- `write_through_selective`: 히트 횟수를 추적해 접근 빈도가 임계를 넘은 데이터만 씁니다. 뜨거운 데이터만 백업해 I/O를 줄입니다.
- `write_back`: 상위 계층에서 밀려날 때만 다음 계층에 씁니다. 저장 용량이 빠듯할 때 맞습니다.

L2에서 L3로 쓸 때는 L3에 아직 없는 데이터만 전송합니다.

HiCache 플래그를 한데 모으면 대략 아래 모양이 됩니다. 이 조합은 플래그 형태를 보여 주려는 예시입니다.

```text
# excerpt: 서버 실행 명령에 덧붙이는 HiCache 관련 플래그
--enable-hierarchical-cache
--hicache-ratio 2
--hicache-storage-backend file
--hicache-storage-prefetch-policy timeout
--hicache-write-policy write_through_selective
--hicache-io-backend kernel
--hicache-storage-backend-extra-config '{"prefetch_threshold":512, "prefetch_timeout_base": 0.5, "prefetch_timeout_per_ki_token": 0.25}'
```

### TP 랭크끼리 맞추는 히트 길이

MiniCPM5-2B를 TP=1로 띄우면 랭크가 하나라 맞출 상대가 없습니다. TP를 늘리면 랭크마다 L3 질의 결과가 달라질 수 있습니다. 그래서 프리페치 단계에서 `all_reduce(op=min)`으로 모든 랭크의 L3 히트 수를 같게 맞추고, 프리페치를 마치거나 중단한 뒤에도 같은 연산으로 실제 확보한 프리픽스 길이를 일치시킵니다. 최솟값을 쓰므로 가장 적게 찾은 랭크에 맞춰 보수적으로 합의합니다. MHA 모델은 랭크마다 토큰 KV의 `1/tp_size`만 들고 있지만, MLA(Multi-head Latent Attention) 모델은 KV를 랭크별로 나누지 않아 모든 랭크가 토큰별로 동일한 KV 전체를 들고 있습니다. 그래서 MLA에서는 한 랭크만 라이트백을 시작해 중복 저장을 막습니다.

### 전송을 숨기는 오버랩과 L2 메모리 레이아웃

프리필에서 CPU의 KV를 GPU로 옮길 때 HiCache는 계층 N을 계산하는 동안 계층 N+1의 KV를 로드해 전송 지연을 가립니다. 전송 방식은 `--hicache-io-backend`로 고르는데, `direct`는 표준 CUDA 메모리 복사이고 권장되는 `kernel`은 GPU 보조 I/O 커널입니다. 이 커널은 `cudaMemcpyAsync` 기반 방식보다 전송 속도가 최대 3배 빠릅니다.

L3는 KV를 페이지 단위로 저장하고 전송하며, L2 호스트 메모리 레이아웃은 `--hicache-mem-layout`으로 바꿉니다. 이 플래그는 `layer_first`, `page_first`, `page_first_direct`를 받고 각각 아래의 `layer first`, `page first`, `page first direct` 배치에 해당하며, `layer_first`는 GPU 메모리의 기본 배치입니다. 아래 그림은 같은 페이지의 KV가 레이아웃마다 어떻게 배치되는지 비교합니다.

![HiCache L2 호스트 메모리 레이아웃 비교도](https://lmsys.org/images/blog/hicache/hicache_layout.png)

`page first`와 `page first direct`는 한 페이지에 속한 KV 전체를 연속 메모리에 두므로, 페이지 하나를 단일 객체로 제로 카피 전송해 L3에 넘길 수 있습니다. 그런데 GPU는 계층 단위로 계산하므로 본래 `layer first` 배치입니다. 그래서 `page first` 데이터를 L2에서 GPU로 보낼 때는 계층마다 토큰 하나씩 잘게 옮겨야 합니다. `page first direct`는 한 페이지 안에서 같은 계층의 토큰을 모아 두기 때문에, L2→GPU 전송을 페이지-계층 단위로 묶을 수 있습니다.

### 하이브리드 모델의 recurrent 상태 백업

Mamba나 선형 어텐션(attention)이 섞인 하이브리드 모델은 KV 말고도 recurrent 상태 스냅샷을 캐시해야 합니다. 이전에는 기존 접두사에 나중에 생긴 스냅샷이 호스트 백업 없이 GPU에만 남는 경우가 있었습니다. SGLang 블로그가 소개한 개선은 write-through 경로에서 스냅샷이 GPU에는 있고 호스트에는 없으면 그 누락분만 따로 백업하도록 바꾼 것입니다. 개발 버전에서는 하이브리드 Mamba 모델이 호스트 KV 옆에 recurrent 상태용 호스트 풀을 하나 더 둡니다. 개발 버전에서 이 풀이 가득 차면 LRU가 오래된 상태부터 버리고, 그러면 KV가 호스트에 남아 있어도 어떤 요청이 다시 계산할 때까지 그 접두사는 매칭되지 않습니다.

## HiCacheStorage 뒤에서 바뀌는 L3와 인스턴스 사이의 KV 공유

L3는 하나의 추상 인터페이스 뒤에 숨어 있어서 백엔드를 바꿔 끼울 수 있고, prefill·decode 노드와 외부 라우터가 같은 L3 객체 키 규칙을 따르면 한 인스턴스가 만든 KV를 다른 인스턴스가 재사용합니다. 앞서 본 대로 L2는 인스턴스 전용이므로, 아래 내용은 모두 L3를 공유 지점으로 삼는 구성입니다.

### 인터페이스 하나로 교체되는 저장소 백엔드

HiCache는 L3 백엔드의 읽기, 쓰기, 질의를 모두 `HiCacheStorage(ABC)` 클래스에 모아 둡니다. 백엔드가 붙으면 HiCache는 호스트 메모리 풀을 정해진 순서로 넘깁니다. `register_mem_pool_host`가 앵커 풀을 먼저 받고, Mamba 상태나 SWA 같은 나머지 풀은 `register_mem_host_pool_v2`로 들어옵니다. 이 초기 등록이 끝나면 `on_host_pools_registered`가 정확히 한 번 호출됩니다. 원격 캐시 관리자처럼 인스턴스 사양을 미리 확정해야 하는 백엔드는 이 콜백 안에서 사양을 마무리하며, 여기서 예외가 나면 백엔드 연결이 실패합니다.

백엔드는 `--hicache-storage-backend`로 고릅니다. 백엔드별 특징을 모으면 다음과 같습니다.

| 백엔드 | 특징 |
| --- | --- |
| `mooncake` | RDMA와 다중 NIC로 제로 카피 전송을 하는 LLM 추론용 캐시 시스템 |
| `hf3fs` | 오퍼레이터로 배포하는 쿠버네티스 네이티브 분산 저장소 |
| `nixl` | 3FS, GDS, S3 호환 객체 저장소 등 여러 저장소 플러그인을 묶는 통합 API |
| `aibrix` | 엔진 간 재사용을 지원하는 KV 오프로딩 프레임워크 |
| `file` | 시연용 파일 기반 백엔드 |
| `fast_file` | `file` 페이지 형식에 병렬 읽기, 원자적 페이지 게시, 백그라운드 LRU 축출을 더한 로컬 파일시스템 백엔드 |

`dynamic`을 고르면 `--hicache-storage-backend-extra-config`에 `backend_name`, `module_path`, `class_name`을 넣어 직접 만든 백엔드 클래스를 불러옵니다. LMCache는 HiCache를 대신하는 별도의 계층형 캐시이며 `--enable-lmcache`로 켭니다.

### prefill·decode 양쪽에 켜는 HiCache

SGLang은 Mooncake TransferEngine으로 PD 분리(PD disaggregation) 배포를 지원하고, 이 모드에서는 HiCache를 prefill 노드와 decode 노드 모두에 켤 수 있습니다. decode 노드에도 켜면 decode 출력까지 L3에 라이트백됩니다. v0.5.1에서 `--disaggregation-transfer-backend`의 기본값은 `mooncake`입니다. 개발 버전에서는 구성을 두 가지로 나눕니다. 하나는 prefill 노드에만 HiCache를 켜 prefill끼리 KV를 공유하는 구성입니다. 다른 하나는 decode 노드의 비동기 KV 오프로딩까지 켜, 멀티턴 대화에서 prefill 노드가 decode 노드의 KV를 재사용하게 하는 구성입니다. MiniCPM5-2B 서버의 멀티턴 에이전트 대화라면, 직전 턴의 답변 토큰이 다음 턴 prefill에서 히트로 돌아오는 경로가 후자입니다.

### 라우터가 재구성하는 L3 객체 키

KV 인지 라우터를 엔진 앞에 두면, 라우터도 같은 L3 데이터를 질의해 KV를 가장 많이 재사용할 인스턴스로 요청을 보냅니다. 이렇게 하려면 라우터가 백엔드의 객체 키를 정확히 다시 만들어야 합니다. Mooncake의 키는 `{key_prefix}_{page_hash}{suffix}` 형태이고, suffix는 모델의 풀 구성, 병렬화 배치, 확정된 `--page-size`에 따라 달라집니다. 그래서 키 규칙을 라우터마다 추측하게 두지 않고 엔진이 직접 공개합니다. 시작 시 핸드셰이크와 `GET /get_hicache_l3_cache_layout`은 같은 레이아웃 생성기를 씁니다. `/server_info`의 바깥 `hicache_object_layout` 필드에는 `enabled`, `backend`, `page_size`와 안쪽 `hicache_object_layout`(`pools`, `key_prefix`, `is_mla_backend`, `pp_rank`, `pp_size`)이 들어 있습니다. `pools`의 각 항목에는 `pool`, `suffixes`, `hit_policy`가 있고, `trailing_pages`가 붙기도 합니다.

외부 조회는 랭크 간에 복제되는 풀이나 MLA 풀에서만 켜집니다. MHA 풀이나 랭크별로 쪼개진 보조 풀, Mooncake를 쓸 수 없는 경우에는 `enabled: false`와 함께 `reason`이 돌아오고, 이때 라우터는 L3를 등록하면 안 됩니다. 바깥 필드가 아예 없으면 구버전 엔진이므로 레거시 방식으로 대체해도 됩니다. 예를 들어 레플리카를 라우터에 붙이기 전에 아래처럼 레이아웃을 점검할 수 있습니다. 아래 코드는 이 판단 규칙을 옮긴 예시이며, 실행 전에 `pip install requests`로 `requests`를 설치해 둡니다.

```python
import os
import requests

base_url = os.environ["SGLANG_URL"]
info = requests.get(f"{base_url}/server_info").json()
layout = info.get("hicache_object_layout")

if layout is None:
    print("구버전 엔진: 레거시 방식으로 대체")
elif not layout["enabled"]:
    print("L3 등록 금지:", layout.get("reason"))
else:
    inner = layout["hicache_object_layout"]
    print(layout["backend"], layout["page_size"], inner["key_prefix"])
    for pool in inner["pools"]:
        print(pool["pool"], pool["suffixes"], pool["hit_policy"])
```

파이프라인 병렬에서는 단계마다 자기 suffix로 객체를 저장합니다. 그래서 레이아웃은 모든 단계의 풀을 나열하고 `pp_rank`를 `null`로 보고합니다. 일부 단계가 다른 노드에 있어 `pp_size`개 단계를 모두 담지 못하면 레이아웃을 제공하지 않습니다.

### 개발 버전의 buffer_only 모드

개발 버전에는 호스트 풀을 영속 L2 계층이 아니라 GPU와 L3 사이의 스테이징 버퍼로만 쓰는 `buffer_only` 모드가 있습니다. 이 모드에서는 `--hicache-ratio` 기본값이 2.0 대신 1.2로 작아지고, GPU 풀에서 놓친 재사용은 모두 L3가 처리합니다. 대신 개발 버전의 `buffer_only` 모드에서는 L3 히트 동안 고정된 앵커를 축출할 수 없습니다. 같은 모드에서 수십만 토큰의 긴 컨텍스트와 높은 동시성이 겹치면 축출할 노드가 남지 않을 수 있고, 그러면 스케줄러가 메모리 부족으로 실패할 수 있습니다. 개발 버전에서는 고정 상한을 낮추면 이 문제가 줄지만, 너무 낮추면 프리페치 대기가 길어집니다.

SGLang 블로그의 2026년 8월 멀티턴 하이브리드 워크로드 평가에서, Mooncake L3를 추가하자 DeepSeek-V4-Flash의 유효 입력 처리량이 L1만 쓸 때의 9.4K에서 145.5K tokens/s로 올랐고 히트율은 약 98%였습니다. 같은 평가에서 Inkling-Small은 15.5K에서 67.1K로 올랐고 히트율은 96.8%였습니다.

## 하나의 아레나와 페이지 원장으로 묶은 하이브리드 모델 메모리

통합 메모리(unified memory)는 전체 어텐션 KV, 슬라이딩 window 행, recurrent 상태를 하나의 디바이스 영역과 하나의 할당기에 몰아넣습니다. 해제는 즉시 장부에만 반영하고, 실제 페이지는 그것을 읽거나 쓰는 작업이 끝날 때까지 별도 기록으로 지킵니다.

### 선언, 계획, 크기 산정, 빌드로 만드는 단일 아레나

아레나(arena)는 네 단계를 거쳐 만들어집니다.

1. 선언 단계에서는 각 레이어가 무엇을 저장하는지 기술합니다. 레이어마다 전체 어텐션 파트, window 길이별 window 파트, state 파트 가운데 하나를 갖거나, 어텐션 파트와 state 파트를 함께 갖습니다.
2. 계획 단계에서는 `plan.py`의 `plan_kv_storage`가 lifetime과 할당 단위가 같은 파트를 하나의 sub-pool로 묶습니다. 전체 어텐션 소유자가 없는 계획과, 한 sub-pool에 두 가지 기하(geometry)가 섞인 계획은 거부합니다. sub-pool은 lifetime 순서대로 정렬합니다. state가 가장 앞이고, 그다음이 긴 것부터 놓인 window, 마지막이 전체 어텐션입니다. 첫 sub-pool은 위로 자라는 끝을, 마지막 sub-pool은 아래로 자라는 끝을 차지하고, 나머지는 그 사이에 떠 있습니다(float).
3. 크기 산정 단계에서는 `sizing.py`의 `size_plan`이 바이트 예산 하나를 풀어 토큰, window, state 목표치와 동시성, 고정 할당을 정합니다. 배치 크기 1에서 요청 하나를 받을 최소 예산에 못 미치면 거부합니다. 이 목표치는 부팅 시점의 값일 뿐이며, 실행 중에는 어느 sub-pool이든 비어 있는 바이트를 가져다 쓸 수 있습니다.
4. 빌드 단계에서는 `build_kv_storage`가 아레나, sub-pool별 뷰, `ChainAllocator`, `RequestTable`을 만들고 `KVStorage`를 돌려줍니다.

만들어진 `KVArena`는 모든 band를 담는 단일 `uint8` 디바이스 영역입니다. 예를 들어 GDN 레이어와 전체 어텐션 레이어가 섞인 모델이라면 체인은 아래처럼 배치됩니다.

```text
[ state band → ][ window(긴 것) ][ window(짧은 것) ][ ← full-attention band ]
  위로 자라는 끝     float            float            아래로 자라는 끝
```

### 구체적 demand로 판단하는 용량과 admission

모든 sub-pool이 같은 바이트를 나눠 쓰고, 요청이 필요로 하는 양도 토큰 단위(전체 어텐션 토큰, window 행)와 요청 단위(state 슬롯)가 요청마다 다른 비율로 섞입니다. 그래서 "남은 단위가 몇 개"라는 스칼라 하나로는 요청이 들어갈 수 있는지 판단할 수 없습니다. 예를 들어 4,000토큰 프롬프트에 상태 슬롯 1개가 필요한 요청과, 200토큰에 상태 슬롯 5개가 필요한 요청은 같은 빈 바이트를 두고도 들어갈지 여부가 서로 다르게 갈립니다.

모든 band를 관리하는 할당기는 `ChainAllocator` 하나이고, 용량 질의와 체인 할당을 모두 이 할당기가 처리합니다. 질의는 항상 구체적인 demand로 들어옵니다. 할당기는 각 band의 개수와 바이트 경계만 기록한 호스트 전용 스냅샷 위에서 비용을 계산하므로, 이 과정에서 디바이스와 동기화하지 않습니다. 계산할 때는 재배치 단계를 셋 중 하나로 가정합니다. `NO_MOVE`는 band를 제자리에 두고 구멍을 재사용하며 한쪽을 늘리는 방식이고, `FLUSH_ENDS`는 양 끝을 압축하는 방식, `RELAYOUT`은 압축한 양 끝 사이로 float를 옮기는 방식입니다. `available_size` 같은 스칼라 값은 통계, 메트릭, 로그용 추정치로만 씁니다.

admission에서는 `ChainPrefillBudget`이 요청마다 세 가지를 청구합니다. 전체 어텐션 토큰은 입력과 예상 출력을 합한 만큼이고, window sub-pool마다 유지할 window와 이번 pass의 임시 꼬리를 더한 만큼이며, state 슬롯은 필요한 개수 전부입니다. 빈 풀에는 들어가지만 지금은 어떤 청크도 들어가지 않는 요청은 메모리가 반환될 예정이 있을 때만 기다리고, 그런 예정이 없으면 스케줄러가 스케줄 불가로 중단합니다. 우선순위 선점은 통합 메모리에서 꺼져 있습니다. 선점 대상을 내보냈을 때 실제로 공간이 생기는지 admission에 아직 묻지 않기 때문입니다.

### 뒤로 미루는 컴팩션

해제하면 구멍이 남고, 그 구멍은 나중에 컴팩션(compaction)이 메웁니다. 컴팩션은 해당 페이지를 아직 건드릴 수 있는 모든 forward와 전송보다 뒤에 오도록 schedule stream에서 이동을 실행합니다. 두 가지 flush의 차이는 다음과 같습니다.

| 구분 | Opportunistic flush | Urgent flush |
| --- | --- | --- |
| 진입 시점 | overlap 루프의 조기 처리 지점과 유휴 시점 | 할당을 위한 relief |
| 끝나지 않은 forward | 기다리지 않고 멈춤 | 이동할 페이지의 writer를 기다림 |
| 이동 횟수 | band당 최대 `SGLANG_LAZY_COMPACTION_MAX_MOVES_PER_CALL` | 제한 없음 |

float band는 압축하지 않고 구멍을 제자리에서 재사용합니다. `Band.prewarm_compaction`은 시작할 때 페이지 복사 경로를 한 번 미리 실행합니다. 그래서 서빙 중 첫 이동이 커널을 컴파일하거나, 아레나가 가득 찬 상태에서 풀 밖 메모리를 쓰는 일이 없습니다.

### 즉시 처리하는 논리 해제와 대기 중인 물리 페이지

해제는 가상 id와 물리 id의 연결을 끊고 가상 id를 바로 돌려주며, stream wait를 발행하지 않습니다. 이렇게 해도 안전한 이유는 스케줄러의 write-after-read 배리어에 있습니다. 이 배리어는 schedule stream이 실행 중인 forward의 공유 읽기가 끝날 때까지 기다리게 만듭니다.

물리 페이지는 바로 풀리지 않습니다. 기록된 forward가 아직 처리되지 않은 상태에서 해제된 페이지는 band의 `PendingPages` 배치에 들어갑니다. 이 배치의 키는 처리되지 않은 forward 가운데 가장 최근 것과 그 이벤트입니다. 배치 안의 페이지는 용량 계산에서는 free로 셉니다. 페이지가 free 리스트로 돌아가는 경로는 두 가지입니다. 하나는 스케줄러가 해당 forward를 처리하는 경우이고, 다른 하나는 pending 페이지가 먼저 필요한 할당이 GPU에서 이벤트를 기다려(settle) 배치를 구멍으로 바꾸는 경우입니다. overlap 스케줄러와 파이프라인 병렬을 모두 쓰지 않을 때는 아무것도 기록하지 않으므로, 해제된 페이지가 곧바로 free 리스트로 갑니다.

### 밴드별 PageUsage 원장과 CLEARANCE 규칙

pending 배치는 해제만 다룹니다. 그 밖의 페이지 사용은 band마다 하나씩 있는 페이지 원장(page ledger) `PageUsage`가 맡습니다. 원장은 아직 끝나지 않은 사용마다 `PageUse` 기록을 하나씩 둡니다. 기록 종류는 forward 쓰기, 호스트 복사(HiCache 백업이나 로드), 네트워크 전송(PD 송수신), 비워진(vacated) 페이지와 fence된 바이트, 고정 페이지입니다. forward는 스케줄러가 그것과 그 이전 forward를 모두 처리했을 때, 또는 stream wait가 그 이벤트를 지났을 때 retire됩니다. retire와 전송 해제는 논리적인 사건이라 모든 랭크에서 똑같이 일어납니다.

페이지에 다음으로 쓰는 쪽(`Consumer`)은 원장에 남은 `Hazard`를 모두 해소해야 하며, 해소 방법은 `CLEARANCE`라는 규칙 하나로 정해져 있습니다. 표의 행은 다음 writer이고 열은 남아 있는 hazard입니다.

| Consumer | `FORWARD` | `COPY_READ`, `COPY_WRITE` | `NETWORK` | `FIXED` |
| --- | --- | --- | --- | --- |
| `FORWARD`: the next forward | none: the forward stream orders it | stream wait | host wait | excluded |
| `SCHEDULE_COPY`: a move or a state copy | stream wait | stream wait | host wait | excluded |
| `ZERO`: zeroing on hand-out | stream wait | stream wait | host wait | excluded |
| `HOST_LOAD`: a HiCache load | none: its copy stream waits the forward stream first | stream wait | host wait | excluded |
| `NETWORK_RECEIVE`: a PD receive | after retire: the page id reaches the peer only after the forward | stream wait | host wait | excluded |

`NETWORK` 열이 모두 host wait인 이유는 전송 엔진이 CUDA stream 밖에서 돌기 때문입니다. 표의 `FORWARD` hazard는 이동으로 비워진 페이지의 옛 바이트를 실행 중인 forward가 아직 읽을 수 있는 상황을 가리킵니다. 앞서 본 HiCache 백업은 `COPY_READ` 열에, PD 송수신은 `NETWORK` 열에 해당합니다.

### PD decode 노드의 수신 row

decode 노드는 요청의 수신 row를 확보한 뒤, 물리 id가 게시될 때까지 `KVStorage.hold_receive_rows`로 붙잡아 둡니다. opportunistic 컴팩션은 이 row를 건드리지 않습니다. relief는 네트워크가 잡고 있는 row를 제자리에 고정한 상태로 먼저 배치를 계획하고, 그런 배치가 없을 때만 row를 옮깁니다. `SGLANG_ENABLE_DISAGG_DECODE_DEFERRED_PUBLISH`를 켜면 decode 노드는 페이지 id 게시를 이후 iteration으로 미룹니다. 이 설정은 PP 없는 CUDA 환경에서 overlap 스케줄러와 함께 쓰입니다.

전송 대기 자체에는 deadline이 없고, 10초마다 아직 진행 중인 전송을 경고로 알립니다. 프로토콜 타임아웃으로 실패한 전송도 성공한 전송과 마찬가지로 대기를 끝냅니다. 실패하거나 시간 초과된 전송의 페이지는 원격 전송 엔진이 더는 그 페이지에 접근하지 않는다는 확인 없이 해제됩니다. 또 상태 체크포인트가 정체되면 요청이 산정된 것보다 많은 window row를 쥘 수 있습니다. 둘 다 알려진 한계입니다.

### mamba 상태 슬롯이 정하는 동시성 상한

Qwen3.8-Flash-Next는 Gated DeltaNet(GDN) 레이어와 Qwen Sparse Attention(QSA) 전체 어텐션 레이어를 섞은 GDN/QSA 하이브리드 MoE 모델입니다. 이런 하이브리드 모델은 실행 중인 요청마다 mamba 상태 슬롯을 예약합니다. 스케줄러는 `--max-running-requests`를 상태 풀이 수용할 수 있는 값으로 제한하며, 실제 적용된 값은 `/get_server_info`가 아니라 시작 로그에서 확인해야 합니다. RTX PRO 6000 Blackwell 한 장에 NVFP4 체크포인트를 TP=1로 올린 환경에서 mamba 상태 슬롯을 줄여 동시성을 올리는 수단은 세 가지입니다.

- `--mamba-radix-cache-strategy extra_buffer_lazy`: 요청당 4슬롯
- `SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK=1`: 3슬롯. 디코드 중에 prefix 상태가 radix tree에 고정되지 않아 축출될 수 있으며, 수치가 아니라 캐시 유지를 내주는 선택입니다.
- `--mamba-ssm-dtype bfloat16`: 상태를 bfloat16으로 저장

`--disable-radix-cache`를 켜면 요청당 슬롯이 줄어 동시성이 늘어납니다. 대신 모든 프롬프트를 처음부터 다시 prefill합니다. 프리픽스 재사용이 핵심인 멀티턴 에이전트 워크로드라면 동시성을 위해 캐시 자체를 끄기보다, 위의 세 가지 수단을 먼저 쓰는 편이 맞습니다.

## MLA 모델을 위한 DP 어텐션과 캐시 인지 sgl-router

DeepSeek 같은 MLA·MoE 모델을 여러 GPU에 올릴 때는 어텐션은 데이터 병렬로, MoE는 전문가 병렬로 나누는 구성이 권장됩니다. 서버를 여러 레플리카로 늘릴 때는 인스턴스 내장 DP보다 캐시 인지 정책을 갖춘 `sgl-router`로 요청을 분배하는 편이 권장됩니다.

### 텐서 병렬화가 MLA에서 KV 캐시를 복제하는 문제

추론에서 가장 흔한 텐서 병렬화(tensor parallelism, TP)는 MLA(Multi-head Latent Attention) 모델과 잘 맞지 않습니다. MLA는 키와 값을 하나의 잠재(latent) 표현으로 압축해 저장하므로, 헤드마다 따로 KV를 두지 않고 잠재 KV 헤드 하나만 남습니다. DeepSeek 모델은 MLA를 쓰기 때문에 KV 헤드가 하나뿐입니다. 이 모델을 8 GPU에 TP로 나누면 같은 KV 캐시가 모든 GPU에 중복으로 저장되고, 그만큼 메모리를 더 써서 배치 크기가 줄어들며 처리량도 떨어집니다.

가상의 숫자로 따져 보겠습니다. GPU마다 KV 캐시에 40GB를 쓸 수 있다고 하면, TP=8에서는 8장이 모두 같은 KV를 보관하므로 시스템 전체가 담을 수 있는 요청은 40GB 분량에 그칩니다. 같은 8장을 서로 다른 요청을 맡는 어텐션 그룹 8개로 나누면, 각 GPU의 40GB가 서로 다른 요청의 KV를 담아 합계 320GB 분량의 문맥을 동시에 유지합니다. DP 어텐션(DPA)은 이 두 번째 방식을 구현합니다.

### 어텐션만 데이터 병렬로 나누는 DPA와 전문가 병렬화

DP 어텐션(data parallelism attention, DPA)은 데이터 병렬을 어텐션 부분에만 적용합니다. 각 DP 레플리카는 서로 다른 배치를 독립적으로 처리합니다. 레플리카마다 prefill, decode, idle 가운데 다른 forward 모드에 있을 수 있고, 자기 KV 캐시를 따로 가지므로 중복이 생기지 않습니다. 이렇게 아낀 메모리로 훨씬 큰 배치를 돌릴 수 있습니다. 전문가 병렬화(expert parallelism, EP)와 함께 쓸 때 통신은 두 단계로 이뤄집니다. All2All dispatch가 게이팅 결정에 따라 토큰을 전문가 하위 그룹으로 보내고, All2All combine이 전문가가 계산한 결과를 원래 토큰 위치로 다시 모읍니다.

아래 구조도에서는 어텐션 블록이 DP 레플리카마다 따로 놓여 있고, MoE 계층으로 넘어가는 지점에서만 dispatch/combine 화살표가 전문가 그룹들을 가로지르는 모습을 보면 됩니다.

![DP 어텐션과 전문가 병렬 결합 구조도](https://mintcdn.com/lmsysorg/lCXzAEQmak7oHiXq/images/dpa.png?fit=max&auto=format&n=lCXzAEQmak7oHiXq&q=85&s=8a553be0ceb61b8d20241372e3b00370)

DPA는 `--attn-dp-size`(별칭 `--attention-data-parallel-size`)로 명시적으로 켭니다. 이 플래그는 TP 그룹 안에 어텐션 데이터 병렬 그룹 N개를 만들고 그룹마다 스케줄러를 하나씩 두며, FFN은 그대로 텐서 병렬로 남깁니다. 값이 1인 기본 상태에서는 DPA가 꺼져 있습니다. 1보다 커야 동작하고, `tp_size % attn_dp_size == 0`도 만족해야 합니다. DeepSeek-V3에 권장되는 구성은 DPA와 EP에 DeepEP all-to-all 백엔드와 `deep_gemm` 러너를 더한 형태입니다.

```bash
python -m sglang.launch_server \
--model-path deepseek-ai/DeepSeek-V3 \
--tp 8 \
--attn-dp-size 8 \
--ep 8 \
--moe-a2a-backend deepep \
--moe-runner-backend deep_gemm
```

v0.5.1에서 DeepEP 모드의 기본값은 `auto`입니다. 이 모드는 decode 배치에는 `low_latency`를, prefill 배치에는 `normal`을 씁니다. v0.5.1에서는 DP 워커의 실시간 토큰 부하로 분산하는 최소 토큰 로드밸런싱을 DP 어텐션을 쓸 때만 고를 수 있습니다.

DP 랭크 수, 곧 스케줄러 수는 `dp_size × attn_dp_size`이고 두 값 중 하나는 항상 1입니다. `/server_info`는 `dp_size`와 `attn_dp_size`를 따로 보고하므로 DPA 구성에서는 `dp_size`가 1로 나옵니다. 새 클라이언트는 DPA 여부를 `attn_dp_size`로 판단해야 합니다. 반면 KV 이벤트 descriptor, PD prefill 서버 정보, 부하 스냅샷처럼 `--attn-dp-size`보다 먼저 생긴 와이어 포맷은 DP 랭크 수를 여전히 `dp_size` 키에 담습니다.

### 레플리카와 섞을 수 없는 네이티브 DP

`--dp-size`는 모델 레플리카 수만 정합니다. 레플리카(`--dp-size` > 1)와 DPA를 함께 쓰는 구성은 지원하지 않습니다. DSA, MLA, DeepSeek-V4 prefill CP 같은 DeepSeek 컨텍스트 병렬 구성에서는 1보다 큰 `--dp-size`를 거부하므로, 이때는 `--attn-dp-size N`으로 어텐션 DP를 써야 합니다.

네이티브 DP는 SGLang 인스턴스 하나 안에서 `DataParallelController`가 `dp-size`만큼 워커 프로세스를 띄우는 방식입니다. 부하 분산은 `round_robin`, `total_requests`, `total_tokens` 같은 프로세스 내장 방식만 쓸 수 있습니다. 캐시 인지 라우팅이 없고, 관측성이 제한적이며, 장애 허용이나 서킷 브레이커도 없습니다. 네이티브 DP는 프로덕션용이 아니며, 현재는 일부 오래된 RL 프레임워크만 이 방식을 씁니다.

### 부하, 프리픽스, 세션을 보고 서버를 고르는 sgl-router

`sgl-router`는 라우팅 오버헤드를 낮추려고 Rust로 작성한 SGLang 라우터입니다. 모델 하나를 맡아 그 모델의 SGLang 서버들에 요청을 나눠 보내며, 요청마다 실시간 부하, KV 캐시 프리픽스 일치, 세션 친화도를 보고 서버를 고릅니다. 네이티브 DP와 비교하면 캐시 인지 분산, 멀티노드 지원, 서킷 브레이커, 재시도와 admission 한도, Prometheus 메트릭, 쿠버네티스 서비스 디스커버리를 통한 워커 핫 추가·제거를 더 제공합니다. 라우터가 고를 수 있는 정책은 네 가지입니다.

| 정책 | 동작 | 적합한 경우 |
| --- | --- | --- |
| `cache_aware` | 캐시 지역성과 부하 분산을 결합 | 대부분의 워크로드에 권장 |
| `round_robin` | 워커를 순서대로 순환 | 단순하고 예측 가능한 분배 |
| `random` | 워커를 무작위로 선택 | 기준선, 테스트 |
| `power_of_two` | 워커 둘을 뽑아 덜 바쁜 쪽 선택 | 저지연 요구 |

`cache_aware` 정책은 워커들이 발행한 KV 캐시 이벤트로 워커별 캐시 프리픽스 radix tree를 만들어 둡니다. 새 요청이 오면 프롬프트와 가장 긴 프리픽스가 일치하는 워커로 보내되, 일치 길이가 `--cache-affinity-min-matched-tokens` 이상일 때만 그렇게 합니다. 조건을 만족하는 워커가 없거나 선호 워커가 admission 한도에 도달했으면 `power_of_two`로 넘어갑니다. `--affinity-mode balanced`로 두면, 선호 워커가 다른 후보보다 훨씬 바쁠 때도 다른 워커로 전환합니다. 이 판단 기준은 `--affinity-load-factor`와 `--affinity-load-gap`으로 조정합니다. 예를 들어 임계값이 1024이면, 공통 시스템 프롬프트가 300토큰뿐인 요청은 프리픽스 친화도가 적용되지 않고 부하 기준으로 분배됩니다.

이 트리를 만들려면 워커 쪽에서 이벤트를 발행해야 합니다. `--kv-events-config`는 `cache_aware`가 프리픽스 트리를 만들 때 쓰는 KV 캐시 이벤트를 발행하고, `--load-publish-endpoint auto`는 부하 인지 라우팅이 읽는 부하 보고를 발행합니다. 한 노드에 서버 여러 개를 띄울 때는 서버마다 GPU(`--base-gpu-id`), `--port`, KV 이벤트 엔드포인트 포트를 따로 지정합니다.

```bash
# 각 노드에서 레플리카 하나씩
python -m sglang.launch_server \
--model-path openbmb/MiniCPM5-2B \
--tp 1 \
--kv-events-config '{"publisher":"zmq","endpoint":"tcp://*:5557","topic":"kv"}' \
--load-publish-endpoint auto \
--port 8000

# 라우터
sgl-router \
--model-id openbmb/MiniCPM5-2B \
--worker-urls http://node1:8000 http://node2:8000 \
--policy cache_aware \
--host 0.0.0.0 \
--port 30000
```

`--model-id`는 서버의 `--served-model-name`과 같아야 하며, 그 플래그가 없으면 `--model-path`와 같아야 합니다. 라우터는 이 이름으로 Hugging Face에서 토크나이저를 받아 오므로, 로컬 체크포인트라면 `--tokenizer-path`로 `tokenizer.json` 경로를 넘깁니다. 워커 등록이 끝났는지는 앞서 본 `/readiness` 확인으로 판단합니다. `sgl-router`는 SGLang Docker 이미지의 `PATH`에 이미 들어 있고, 그 밖의 환경에서는 `pip install sgl-router`로 설치하거나 `lmsysorg/sgl-router` 이미지를 쓰면 됩니다.

워커가 수시로 늘고 줄어드는 쿠버네티스 환경에서는 고정 `--worker-urls` 목록 대신 EndpointSlice로 워커를 찾게 합니다. `--selector`에는 워커 Service의 레이블을 지정합니다.

```bash
sgl-router \
--model-id openbmb/MiniCPM5-2B \
--policy cache_aware \
--service-discovery \
--service-discovery-namespace default \
--selector app=sglang-minicpm \
--host 0.0.0.0 \
--port 30000
```

### 긴 공유 프리픽스에서 측정한 캐시 인지 라우팅

공유 프리픽스가 많은 워크로드에서 캐시 인지 라우팅의 효과를 보여 주는 수치는 SGLang v0.4 블로그의 벤치마크입니다. 조건은 8x A100 80GB, dp-size=8, 긴 프리픽스 그룹이 여러 개인 워크로드입니다.

| 지표 | 캐시 인지 미사용 | 캐시 인지 라우팅 |
| --- | --- | --- |
| Throughput (token/s) | 82,665 | 158,596 (+92%) |
| Cache Hit Rate | 20% | 75% (+275%) |

처리량이 두 배 가까이 오른 결과는 적중률이 20%에서 75%로 오른 결과와 함께 봐야 합니다. 프리픽스 그룹이 레플리카 사이에 흩어지지 않고 한 워커로 모이면, 앞서 본 RadixAttention 재사용이 레플리카 단위에서도 유지됩니다. 라우터 뒤에 둔 레플리카의 TTFT와 TPOT를 `/metrics`와 PromQL로 확인하는 방법은 프로덕션 운영 부분에서 다룹니다.

## 축별 제약에 따라 조합하는 디퓨전 병렬화 스택

SGLang Diffusion은 DiT 연산을 서로 다른 차원으로 쪼개는 여러 병렬 축을 곱해서 쓰고, 어느 축을 노드 안에 둘지는 각 축의 통신 패턴에 따라 정합니다. 텐서 병렬화(TP)는 어텐션 head를 나누므로 head 수가 나누어떨어져야 하고, 블록마다 all-reduce를 하므로 노드 밖으로 내보내면 비용이 가장 큽니다. Ulysses 교환은 단일 호스트에서 어텐션 계산과 파이프라이닝해 지연을 숨깁니다.

### 무엇을 쪼개는지로 구분되는 일곱 축

축마다 나누는 대상과 통신 방식, 켜는 플래그가 정해져 있습니다.

| 전략 | 나누는 대상 | 통신 | 플래그 |
| --- | --- | --- | --- |
| CFG parallel | guidance 분기 | denoise 스텝당 한 번의 combine | `--cfg-parallel-size` |
| Tensor parallel (TP) | 가중치와 어텐션 head | 트랜스포머 블록당 all-reduce | `--tp-size` |
| Ulysses SP | 어텐션 밖에서는 시퀀스, 안에서는 head | 어텐션당 all-to-all 두 번 | `--ulysses-degree` |
| Ring SP | 어텐션 안의 시퀀스 행 | 이웃 간 K/V 회전, 계산과 오버랩 | `--ring-degree` |
| K/V-gather CP | 어텐션 안의 시퀀스 행 | 어텐션당 K/V all-gather 한 번 | `--kv-gather-degree` |
| Pipeline parallel (PP) | 스테이지별 DiT 블록 | forward마다 스테이지 경계당 residual stream 전송 한 번과 출력 broadcast 한 번 | `--pp-size` |
| Data parallel | 요청 | 레플리카 간 없음 | `--dp-size` |

시퀀스 병렬화(sequence parallelism, SP)는 이 가운데 Ulysses, Ring, K/V-gather 세 가지입니다. `--ulysses-degree`는 DeepSpeed-Ulysses 방식, `--ring-degree`는 USP의 ring attention 방식 SP 정도를 지정합니다.

조합 규칙은 단순합니다. 두 전략이 서로 다른 차원을 나누면 함께 쓸 수 있습니다. TP와 Ulysses는 둘 다 head를 건드리지만 직렬로 조합됩니다. TP가 projection 가중치를 나누고, Ulysses는 TP 로컬 head의 활성값을 다시 나눕니다. Ring은 행을, Ulysses는 head를 나누므로 이 둘도 조합됩니다. 반면 Ring과 K/V-gather는 "한 랭크의 query 행이 원격 K/V를 어떻게 보는가"라는 같은 문제에 대한 답입니다. 그래서 둘은 서로를 보완하지 않고, 한 슬롯을 놓고 고르는 대안입니다.

`tp_size = T`, `ulysses_degree = U`, `ring_degree = R`일 때 어텐션 한 번에서 텐서 모양은 아래처럼 바뀝니다.

```text
[B, S/(U·R), H/T, D] sequence-sharded activations
│ Ulysses input all-to-all (inside each Ulysses group)
▼
[B, S/R, H/(T·U), D] full sequence of this ring block, few heads
│ ring attention (R−1 neighbor hops; Q never moves, K/V rotate)
▼
[B, S/R, H/(T·U), D]
│ Ulysses output all-to-all (inverse)
▼
[B, S/(U·R), H/T, D]
```

Ring의 online softmax 병합이 성립하려면 같은 ring 그룹의 모든 랭크가 같은 head를 서로 다른 행에 대해 들고 있어야 하고, 그룹 구성이 이 조건을 보장합니다. K/V-gather는 같은 슬롯을 다르게 채웁니다. R−1번의 오버랩 hop 대신 K/V를 한 번에 all-gather하고, 로컬 Q 행을 전체 시퀀스와 한 번에 계산합니다. 전송 횟수는 줄고 한 번의 전송량은 커지며, 그 대가로 랭크마다 전체 K/V를 보관합니다.

### head 나눗셈과 시퀀스 나눗셈이 정하는 합법 조합

head 제약은 두 줄입니다. `num_attention_heads % tp_size == 0`이어야 하고, `(num_attention_heads / tp_size) % ulysses_degree == 0`이어야 합니다. 두 번째 조건은 `H % U == 0`만으로 충족되지 않습니다. head가 56개이면 `tp=2, ulysses=4`는 로컬 head가 28개라서 통과하지만, `tp=4, ulysses=4`는 로컬 head가 14개라서 실패합니다. Ring은 행을 나누므로 head 제약을 더하지 않습니다. 대신 모델별 packing 정렬까지 포함한 시퀀스 길이가 `ulysses × ring`으로 나누어떨어져야 합니다.

Ming-Image의 DiT로 계산해 보겠습니다. 이 DiT는 어텐션 head가 30개이므로 TP와 Ulysses의 곱이 30을 나눠야 합니다. 4 GPU에서 `tp=2, ulysses=2`를 시도하면 로컬 head 15개를 2로 나눌 수 없어 불가능합니다. head 제약에 막혀 원하는 Ulysses degree를 쓸 수 없을 때는 행을 나누는 슬롯, 즉 ring이나 `--kv-gather-degree`로 우회합니다. 위 예에서 `ulysses=2, ring=2`로 바꾸면 head 쪽 조건은 15로 나눌 필요가 없어지고, 시퀀스 길이가 4로 나누어떨어지는지만 남습니다. Ming-Image에서 검증된 범위는 두 대의 H200에서 돌린 DiT TP2, Ulysses2, FlashAttention 기반 Ring2, CFG 병렬, 인코더 폴딩, 공간 VAE 디코딩입니다.

런처는 `num_gpus`가 `dp_size × tp_size × pp_size`로 나누어떨어지는지 검사합니다. CFG 병렬을 쓰면 `cfg_parallel_degree`도 이 곱에 들어갑니다. 아울러 `num_gpus`가 `sp_degree`로 나누어떨어지는지, `sp_degree = ulysses_degree × ring_degree`인지(또는 `kv_gather_degree`와 같은지)도 확인합니다. `--sp-degree`를 비워 두면 각 degree의 곱이 `num_gpus`가 되도록 런처가 값을 정합니다. SP degree를 명시하지 않았을 때의 기본값도 정해져 있습니다. `sp_degree=2`는 측정상 유리했던 `kv_gather_degree=2`가 되고, 그보다 큰 degree는 DiT head 수가 `sp_degree`로 나누어떨어지면 Ulysses, 그렇지 않으면 K/V gather가 됩니다.

Ring에는 커널 쪽 조건이 하나 더 있습니다. hop마다 병합할 softmax LSE가 필요해서, `supports_ring_rotation()`을 선언한 어텐션 백엔드만 쓸 수 있습니다. 이 메서드를 선언한 백엔드는 `fa`, `sage_attn`, `aiter`이고, 백엔드를 지정하지 않으면 런처가 `fa`를 고릅니다. HunyuanVideo가 쓰는 `USPAttention`의 일반 varlen 경로와 Wan VSA 변형이 쓰는 레거시 `UlyssesAttention` 계층은 ring에서 `NotImplementedError`를 냅니다.

### 어텐션 뒤에 숨는 Ulysses 교환

Ulysses는 어텐션마다 q/k/v 활성값 전체를 두 번 교환합니다. 피어 간 P2P 접근이 되는 단일 호스트에서는 이 교환을 head 그룹 단위로 어텐션과 파이프라이닝합니다. 그룹 g가 어텐션을 계산하는 동안 그룹 g+1의 q/k/v가 copy engine으로 이동하고, 계산을 마친 그룹은 뒤 그룹이 계산하는 동안 출력을 돌려보냅니다. 형상마다 첫 호출에서는 순차 교환과 파이프라인 교환을 모두 실행하고, 모든 랭크에서 바이트가 같을 때만 파이프라인을 유지합니다. 덕분에 결과가 바뀌지 않습니다. Ring 어텐션, 불균등 시퀀스 shard(`seq_lens`), K/V-gather 모드는 순차 교환을 씁니다.

이 동작은 환경 변수로 조정합니다. `SGLANG_DIFFUSION_ULYSSES_PIPELINE_GROUPS`의 기본값 `-1`은 자동 선택입니다. `0`으로 두면 순차 교환을 쓰고, `N >= 2`로 두면 그룹 수를 `N`으로 강제합니다. `SGLANG_DIFFUSION_IPC_A2A_MAX_BUFFERS`(기본 `16`)는 유지하는 staging 쌍의 수로, 여러 해상도를 서빙할 때 늘립니다. `SGLANG_DIFFUSION_IPC_A2A_TIMEOUT_MS`(기본 `10000`)는 스텝 예산이 아니라 피어 대기의 교착 방지 장치입니다. copy engine all-to-all이나 파이프라인 교환에서 이 시간이 지나면 요청은 denoising 단계 뒤에 실패하고, 재시작할 때까지 `/health`가 서버를 unhealthy로 보고합니다.

랭크 배치도 성능을 좌우합니다. Ulysses 그룹은 연속 랭크에, ring 그룹은 stride 간격의 랭크에 배치됩니다. 노드 우선 랭크 매핑에서는 이 배치 덕분에 Ulysses 트래픽이 노드 내부 NVLink에 머물고, ring hop이 느린 인터커넥트를 건넙니다. 배치가 잘못돼도 수치 결과는 맞게 나오고 성능만 조용히 떨어지므로, 샤딩한 실행이 예상보다 느리면 배치부터 확인합니다.

### 노드 경계를 견디는 정도로 줄 세운 축

축마다 통신량, 빈도, 계산 뒤에 숨길 수 있는지가 다르고, 이 조합에 따라 NVLink에서 노드 간 패브릭으로 내려갔을 때 버틸 수 있는지가 갈립니다. 가장 유리한 축은 레플리카끼리 아무것도 주고받지 않는 DP입니다. CFG 병렬과 PP는 좋은 후보이지만, 노드 간 실행은 아직 측정하지 않았거나 같은 노드에서만 검증했습니다. K/V-gather는 오버랩이 없는 burst라서 노드 사이에서는 ring을 쓰고, 작은 degree를 노드 안에서 쓸 때만 gather를 고르는 편이 낫습니다. Ulysses는 full-bisection 대역폭이 필요하므로 노드 안에 둡니다. 가장 나쁜 축은 TP입니다. 빈도가 가장 높고 오버랩이 없으며, NVLink에서도 이미 샤딩된 커널 시간의 약 70%를 차지합니다. 이미지 DiT에서 TP를 2랭크보다 늘리면 블록당 all-reduce가 GEMM 절감보다 빨리 커져 지연이 거의 개선되지 않습니다.

노드 간 실행 플래그 `--nnodes`, `--node-rank`, `--dist-init-addr`는 머지되었습니다. 그러나 노드를 넘어 end-to-end로 실행한 구성은 MiniMax H3 레시피 하나이고, 다른 모델은 같은 노드에서만 검증했습니다. 이는 노드 간 실행이 금지되었다는 뜻이 아니라 아직 테스트되지 않았다는 뜻입니다.

PP와 DP에는 범위 제약이 따로 있습니다. PP를 쓰려면 DiT가 블록 리스트를 `_pp_layers`로 명명하고 `run_stage_blocks`로 실행해야 합니다. 현재 이를 지원하는 모델은 Wan2.1과 Wan2.2뿐이고, 다른 DiT는 `--pp-size > 1`을 거부합니다. 또한 PP는 아직 `--dit-layerwise-offload`, FSDP 추론, breakable CUDA graph, Cache-DiT와 함께 쓸 수 없습니다. `--dp-size N`은 `num_gpus / N`개 GPU를 쓰는 엔진 레플리카 N개를 띄웁니다. 생성 요청은 round-robin으로 분배하고, realtime 세션은 상태를 가진 레플리카에 고정하며, 가중치·LoRA·종료 같은 제어 작업은 모든 레플리카에 적용합니다. DP는 monolithic 서빙 전용이고 ingress가 로컬 호스트에 바인딩되므로, 노드당 레플리카 하나를 두려면 레플리카별 호스트 주소 지정이 먼저 필요합니다.

### 8 GPU 비디오 모델에 적용한 조합

긴 비디오처럼 시퀀스가 긴 입력은 head 나눗셈 한계까지 Ulysses를 쓰고, 남은 배수를 ring으로 채우는 구성이 권장됩니다. MOVA-720p 벤치마크 서버가 이 원칙을 따릅니다. H200 8장에서 TP는 1로 두고, Ulysses 4와 ring 2를 곱해 SP degree 8을 만듭니다.

```bash
uv pip install --prerelease=allow "sglang[diffusion]>=0.5.12"
```

```bash
sglang serve --model-path OpenMOSS-Team/MOVA-720p --port 30002 \
--num-gpus 8 --ring-degree 2 --ulysses-degree 4 \
--tp-size 1 --enable-torch-compile
```

같은 서버에 프롬프트 20개를 동시성 20으로 보내 고동시성 부하를 확인합니다.

```bash
python3 -m sglang.multimodal_gen.benchmarks.bench_serving \
--task image-to-video --dataset vbench --num-prompts 20 --max-concurrency 20 \
--port 30002
```

이 수치들은 규칙이 아니라 측정에서 나온 지침입니다. 합법적인 조합이라고 해서 이득이 보장되지는 않습니다. 두 GPU에 단일 분기 이미지 모델을 올리는 경우만 봐도, 통신량이 많은 DiT는 Ulysses가, 작은 DiT는 TP가 빨랐습니다. 그러니 둘 다 측정하고, 한 모델에서 이긴 구성을 다른 모델에 그대로 옮기지 않습니다. true-CFG처럼 분기가 여럿인 모델에서는 계층별 통신이 전혀 없는 CFG 병렬을 가장 먼저 고려합니다.

## 단일 GPU MiniCPM5-2B 서버에서 에이전트용 하이브리드 MoE까지

작은 dense 모델 하나를 단일 GPU에 띄우면 OpenAI 클라이언트만으로 thinking과 툴 호출을 바로 쓸 수 있습니다. 같은 API로 대형 하이브리드 MoE를 서빙할 때는 클라이언트 코드는 그대로 두고 서버 플래그를 더합니다.

### uv 한 줄과 dev 이미지로 끝나는 설치

Python 환경이라면 uv로 `sglang>=0.5.12`를 설치합니다.

```bash
pip install --upgrade pip
pip install uv
uv pip install --prerelease=allow "sglang>=0.5.12"
```

컨테이너를 쓴다면 `docker pull lmsysorg/sglang:dev`로 이미지를 받고, 그 안에서 `sglang serve`를 실행합니다.

### TP=1로 충분한 MiniCPM5-2B

MiniCPM5-2B는 2.5B 파라미터 dense 모델입니다. 지원하는 모든 카드에서 TP=1, 즉 GPU 한 장으로 돌아갑니다. 체크포인트가 표준 `LlamaForCausalLM` 아키텍처라서 커스텀 커널이나 모델 코드 포크 없이 SGLang의 기본 Llama 경로로 로드됩니다. 카드별 실행 명령에는 `qwen3` 추론 파서(reasoning parser)와 `minicpm5` 툴 호출 디텍터가 이미 들어 있습니다. 함께 배포되는 `openbmb/MiniCPM5-2B-DSpark`는 투기적 디코딩용 BF16 드래프트 모델이며, 단독으로 서빙하지 않습니다.

권장 생성값은 `temperature=1.0`, `top_p=0.95`입니다. 다만 SGLang이 체크포인트의 `generation_config.json`을 읽으므로 이 값을 클라이언트 코드에 하드코딩하지 않습니다. 속도 수치는 RTX 5090과 DGX Spark에서 random 1024/1024 입력으로 잰 Mean 값만 있습니다. 나머지 카드는 측정 전이고, 정확도 수치는 아직 어느 플랫폼에서도 측정하지 않았습니다.

### 요청마다 켜고 끄는 thinking

thinking은 채팅 템플릿의 `enable_thinking` 플래그로 제어하며, 요청마다 `chat_template_kwargs`에 담아 보냅니다. 서버의 `qwen3` 추론 파서는 `<think>` 구간을 `message.reasoning_content`로 떼어 내고, 최종 답은 `message.content`에 남깁니다. 파서 플래그를 빼면 생각 텍스트가 닫는 태그까지 포함된 채 `content`에 인라인으로 남습니다. 아래 코드는 같은 질문을 thinking을 켠 상태와 끈 상태로 한 번씩 보냅니다.

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:30000/v1", api_key="EMPTY")

# Thinking on (chat-template default).
resp = client.chat.completions.create(
    model="openbmb/MiniCPM5-2B",
    messages=[{"role": "user", "content": "What is 15% of 240?"}],
    extra_body={"chat_template_kwargs": {"enable_thinking": True}},
)
msg = resp.choices[0].message
print("Reasoning:", getattr(msg, "reasoning_content", None))
print("Answer:", msg.content)

# Thinking off — a direct answer, no deliberation segment.
resp = client.chat.completions.create(
    model="openbmb/MiniCPM5-2B",
    messages=[{"role": "user", "content": "What is 15% of 240?"}],
    extra_body={"chat_template_kwargs": {"enable_thinking": False}},
)
print("Without thinking:", resp.choices[0].message.content)
```

thinking을 끈 두 번째 응답에서는 `reasoning_content`가 `None`이고, 답이 바로 `content`에 들어옵니다.

### XML 툴 호출을 `tool_calls`로 바꾸는 디텍터

MiniCPM5-2B는 툴 호출을 `<function name="..."><param name="...">` 형태의 XML로 출력합니다. 내장 `minicpm5` 디텍터가 이를 OpenAI 호환 `tool_calls`로 바꾸며, 병렬 호출도 처리합니다. 추론 파서가 켜져 있으면 툴 호출 턴의 생각은 `reasoning_content`로 가고 `content`는 빌 수 있습니다. 그래서 응답의 세 필드를 모두 출력해 확인합니다.

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:30000/v1", api_key="EMPTY")

tools = [{
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the current weather for a city.",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string", "description": "City name"},
                "date": {"type": "string", "description": "YYYY-MM-DD"},
            },
            "required": ["city"],
        },
    },
}]

resp = client.chat.completions.create(
    model="openbmb/MiniCPM5-2B",
    messages=[{"role": "user", "content": "What is the weather in Beijing today?"}],
    tools=tools,
)

msg = resp.choices[0].message
print("Reasoning:", getattr(msg, "reasoning_content", None))
print("Content:", msg.content)
for call in (msg.tool_calls or []):
    print("Tool:", call.function.name, call.function.arguments)
```

예제 출력에서는 `Content`가 비어 있고, 호출은 `Tool: get_weather {"city": "Beijing"}` 한 줄로 나옵니다.

### 같은 클라이언트, 더 많은 서버 플래그가 필요한 Qwen3.8-Flash-Next

Qwen3.8-Flash-Next는 총 파라미터 176B(이 중 51B는 N-gram 임베딩 테이블)에 토큰당 6B가 활성화되는 멀티모달 MoE입니다. GDN+QSA 하이브리드 어텐션을 쓰며, SGLang v0.5.22 이상 빌드가 필요합니다. 컨텍스트는 기본 262,144 토큰이고 YaRN으로 1,000,000 토큰까지 늘어납니다. 클라이언트 쪽에서는 추론 깊이를 `reasoning_effort`로 정합니다. 값은 `xhigh`(기본), `medium`, `low` 가운데 하나이고 다른 값은 거부됩니다. thinking을 끄면 이 값은 효과가 없습니다.

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:30000/v1", api_key="EMPTY")
resp = client.chat.completions.create(
    model="Qwen/Qwen3.8-Flash-Next",
    messages=[{"role": "user", "content": "What is 15% of 240?"}],
    reasoning_effort="xhigh",  # xhigh (default) | medium | low
)
msg = resp.choices[0].message
print("Reasoning:", getattr(msg, "reasoning_content", None))
print("Answer:", msg.content)
```

생성 파라미터도 모드에 따라 다르게 다룹니다. `generation_config.json`에 thinking 프리셋(`temperature=1.0`, `top_k=20`, `top_p=0.95`)이 들어 있으므로 thinking 모드에서는 값을 비워 둡니다. 이 프리셋은 instruct 프리셋과 맞지 않으므로 `enable_thinking: false`로 실행할 때는 값을 명시합니다.

에이전트용으로 서빙하려면 아래 서버 쪽 설정을 더합니다.

| 설정 | 하는 일 | 조건 |
| --- | --- | --- |
| `--tool-call-parser auto` | 툴 호출을 `message.tool_calls`로 구조화합니다 | 배포 셀에 기본 포함되지 않아 직접 추가합니다 |
| `--enable-strict-thinking` | 추론이 닫히기 전에 `<\|im_end\|>`가 나와 답이나 툴 호출 없이 응답이 끝나는 현상을 막습니다 | 토큰을 거르는 문법 백엔드가 필요하며 기본값 `xgrammar`가 그 백엔드입니다 |
| `--moe-runner-backend flashinfer_cutlass` | `nvidia/Qwen3.8-Flash-Next-NVFP4`의 MoE 러너를 고정합니다 | 이 export에는 `--quantization`을 넘기지 않습니다 |
| `SGLANG_GDN_REPLAYSSM_VERIFY_NUM_STAGES` | GDN ReplaySSM 타깃 verify의 단계 수를 정합니다(기본 `2`) | 측정하지 않은 구성에서는 기본값을 쓰거나 두 값을 비교합니다 |

이 수치는 NEXTN MTP를 켠 Intel GPU 두 장에서 잰 것이고, 배포 셀에서는 아직 측정되지 않았습니다. 하이브리드 모델의 동시성 상한은 앞서 본 mamba 상태 슬롯 산정을 따릅니다.

에이전트 워크로드는 턴마다 긴 프롬프트 접두사를 재사용합니다. KV를 둘 곳은 세 가지입니다. GPU에 그대로 두거나, HiCache로 호스트 RAM에 내리거나, Mooncake로 외부 저장소에 내립니다. Mooncake를 쓰려면 빌드가 `--enable-unified-cache-external-linker`를 지원해야 합니다.

## sglang generate·serve로 돌리는 이미지·비디오 디퓨전 모델

디퓨전 모델은 `sglang generate`로 오프라인 생성을 하고 `sglang serve`로 HTTP 서빙을 합니다. 빠르게 만드는 옵션 가운데 상당수는 픽셀이나 재현성을 바꾸므로, 워크로드에서 품질을 확인한 뒤에 켭니다.

### 용도마다 서버를 따로 띄우는 Ming-Image

Ming-Image는 용도에 따라 체크포인트가 나뉩니다. 생성과 편집에는 Design을, 이미지 분해에는 Design-Layer(0.2 또는 0.1)를 쓰고, 두 체크포인트는 서버를 따로 띄웁니다. 모든 체크포인트는 네이티브 Bailing 멀티모달 MoE 인코더, 쿼리 커넥터, 조인트 DiT, 네 채널 Qwen 스타일 VAE로 구성됩니다. 원격 모델링 코드는 실행하지 않습니다. 처음 띄울 때는 Linux/CUDA 환경의 H200 한 장부터 시작합니다.

Design의 기본 해상도는 2048×2048입니다. 아래 명령처럼 해상도를 낮추면 지연과 활성화 메모리가 줄어듭니다.

```bash
sglang generate --model-path inclusionAI/Ming-Image-0.1-Design \
--prompt "A minimalist exhibition poster with a red geometric sculpture" \
--height 1024 --width 1024 --save-output
```

분해는 참조 이미지 한 장을 받아 레이어로 나눕니다. 참조 이미지를 여러 장 넘기는 기능은 지원하지 않습니다.

```bash
sglang generate --model-path inclusionAI/Ming-Image-0.2-Design-Layer \
--image-path /path/to/input.png \
--prompt "Decompose this image into 4 layers." --save-output
```

로컬 체크포인트에는 `model_index.json`이 없습니다. 그래서 SGLang은 디렉터리 이름으로 모델을 인식합니다. 디렉터리 이름을 바꿨다면 원래 저장소 이름으로 심볼릭 링크를 만들어 그 경로로 서빙합니다.

```bash
ln -s /models/layer-v2 /models/Ming-Image-0.2-Design-Layer
sglang serve --model-path /models/Ming-Image-0.2-Design-Layer
```

### 프롬프트가 정하는 레이어 수와 투명도

`sglang generate`에는 `--num-layers` 플래그가 없습니다. 레이어 수는 프롬프트에 적고, 프롬프트에 개수가 없으면 4개로 나눕니다. HTTP 요청에서는 `num_layers` 필드로 보낼 수도 있습니다. 프롬프트에 `into N layers`나 `Number of layers: N`이 함께 있으면 프롬프트 값이 이깁니다.

응답은 RGBA 네 채널을 보존한 base64 PNG입니다. 다만 채널이 넷이라고 배경이 투명해지지는 않습니다. 투명 배경이 필요하면 프롬프트 앞에 `RGBA, 4-channel, transparent background`를 붙입니다.

분해 응답의 이미지 하나하나는 순서가 정해진 레이어입니다. 내부 합성 프레임은 응답에서 빠지므로, 첫 이미지만 저장하지 말고 `data`의 모든 항목을 저장합니다. `n`은 독립 생성(분해라면 레이어 묶음)의 개수이고, 각 생성은 순차로 처리됩니다.

샘플링 기본값은 12 스텝입니다. guidance는 Design이 1, Design-Layer가 2입니다. 모델은 0으로 채운 무조건 임베딩을 쓰고, 커스텀 네거티브 프롬프트는 지원하지 않습니다.

### 무손실 eager 경로와 정확한 shape만 잡는 CUDA graph

기본 eager 경로는 근사 캐싱이나 양자화 어텐션을 쓰지 않습니다. 양자화하지 않은 BF16 DiT라면 조건에 맞는 CUDA norm·scale·residual 연산을 자동으로 융합하며, 이 융합은 결과를 바꾸지 않습니다. Cache-DiT와 SageAttention은 이 무손실 경로 밖에 있으므로 워크로드마다 품질을 따로 검증해야 합니다.

VAE 타일링은 공식 추론 경로와 맞추려고 기본으로 꺼 두었습니다. 디코딩 메모리가 부족할 때 `--vae-tiling true`로 켜는데, 켜면 픽셀이 달라질 수 있습니다.

Breakable CUDA graph(BCG)는 프롬프트 shape를 정확히 일치하는 형태로만 캡처합니다. 캡처하지 않은 shape이 들어오면 eager로 실행됩니다. 프롬프트가 다른 요청끼리는 동적 배치로 묶이지 않습니다. 시드를 고정해도 어텐션 백엔드, GPU 종류, 병렬 토폴로지가 다르면 출력이 비트 단위로 같다는 보장이 없습니다. 재현성 테스트는 이 세 조건을 고정한 상태에서 비교합니다.

### 비디오와 오디오를 함께 만드는 MOVA와 Cache-DiT

MOVA는 양방향 cross-attention으로 연결된 비대칭 듀얼 타워 모델입니다. 비디오와 오디오를 한 번에 생성합니다. 공개 체크포인트는 `OpenMOSS-Team/MOVA-360p`와 `OpenMOSS-Team/MOVA-720p` 두 가지이고, 둘 다 최대 8초까지 생성합니다. 아래 명령은 이미지 한 장을 조건으로 GPU 8장에서 720p 클립을 만듭니다. ring과 Ulysses degree는 앞서 본 시퀀스 병렬 축입니다.

```bash
sglang generate \
--model-path OpenMOSS-Team/MOVA-720p \
--prompt "A man in a blue blazer and glasses speaks in a formal indoor setting, \
framed by wooden furniture and a filled bookshelf. \
Quiet room acoustics underscore his measured tone as he delivers his remarks. \
At one point, he says, \"I would also believe that this advance in AI recently wasn't unexpected.\"" \
--image-path "<YOUR-IMAGE-PATH>" \
--adjust-frames false \
--num-gpus 8 \
--ring-degree 2 \
--ulysses-degree 4 \
--num-frames 193 \
--fps 24 \
--seed 67 \
--num-inference-steps 25 \
--enable-torch-compile \
--save-output
```

`--adjust-frames`는 프레임 수를 자동으로 조정하는 옵션입니다. MOVA에서는 이미 `false`가 기본값입니다. CPU 오프로드와 함께 쓰는 `--pin-cpu-memory`는 "CUDA error: invalid argument"가 날 때만 임시 우회로 넣습니다.

Cache-DiT는 DiT용 캐싱 가속 엔진으로, 최대 7.4배까지 빨라지며 품질 손실은 작습니다. 서버를 띄울 때 `SGLANG_CACHE_DIT_ENABLED=true`를 주면 켜집니다.

```bash
SGLANG_CACHE_DIT_ENABLED=true sglang serve --model-path OpenMOSS-Team/MOVA-720p
```

캐시를 얼마나 공격적으로 쓸지는 DBCache 파라미터로 조절합니다. DBCache는 Cache-DiT에서 블록 단위 캐싱 동작을 제어합니다. `SGLANG_CACHE_DIT_RDT`는 residual 차이 임계값이고 기본값은 0.24입니다. `SGLANG_CACHE_DIT_MC`는 연속으로 캐시를 쓸 수 있는 최대 스텝 수이고 기본값은 3입니다. 앞서 말한 품질 검증은 기본값에서 벗어날수록 더 중요해집니다.

### 기능 확인에 그치는 검증 범위

SGLang은 Ming-Image를 B300 한 장에서도 검증했습니다. 범위는 앞의 오프라인 예제와 같은 해상도의 Design 텍스트-이미지, 12 스텝, BF16 무손실 조건이며, eager norm 융합, 시드를 바꾼 상태의 BCG 리플레이, 캡처하지 않은 shape의 폴백을 포함합니다. 이 검증은 기능이 동작하는지 확인한 것입니다. 손실이 있는 최적화가 품질 면에서 동등하다는 주장은 아닙니다. 그 밖의 GPU 계열과 양자화 체크포인트는 아직 검증하지 않았습니다.

## Prometheus 메트릭·PromQL·덤프로 하는 프로덕션 운영

운영 중인 SGLang은 `--enable-metrics` 하나로 Prometheus 메트릭을 내보냅니다. 지연은 PromQL로, 장애는 요청 덤프와 크래시 덤프로 재현해서 다룹니다.

### `/metrics` 엔드포인트와 트래픽 확인

앞서 띄운 MiniCPM5-2B 서버라면 `<your_model_path>` 자리에 그 체크포인트 경로를 넣습니다. `--enable-mfu-metrics`는 아래에서 다룰 MFU 추정 카운터에 필요하므로 함께 켭니다.

```bash
python -m sglang.launch_server \
--model-path <your_model_path> \
--port 30000 \
--enable-metrics \
--enable-mfu-metrics
```

서버를 `0.0.0.0`에 바인딩한다면 `--api-key`도 함께 설정합니다. 수집 상태는 `curl`로 직접 확인합니다.

```bash
curl http://localhost:30000/metrics
```

메트릭은 요청이 들어와야 쌓입니다. 아래 벤치마크로 트래픽을 흘려 보낸 뒤 Grafana 대시보드에 값이 나타나는지 확인합니다.

```bash
python3 -m sglang.benchmark.server_traffic \
--backend sglang \
--dataset-name random \
--num-prompts 3000 \
--random-input 1024 \
--random-output 1024 \
--random-range-ratio 0.5
```

출력에는 접두사 캐시 적중률 게이지 `sglang:cache_hit_rate`도 들어 있습니다. 스케줄러 게이지에는 `model_name`, `engine_type`, `tp_rank`, `pp_rank`, `moe_ep_rank` 라벨이 붙습니다. 토큰 카운터와 지연 히스토그램에는 `model_name`, `engine_type`, `is_streaming` 라벨이 붙습니다. 아래 쿼리처럼 `sum by (model_name, ...)`으로 묶으면 레플리카 전체를 하나의 분포로 볼 수 있습니다. 라우터 자체도 Prometheus 메트릭을 제공합니다.

### 요청 단위로 세는 TTFT와 TPOT

`sglang:time_to_first_token_seconds`는 API 서버가 요청을 만든 시점부터 첫 토큰까지의 시간입니다. 측정이 끝나는 시점은 스트리밍 여부에 따라 다릅니다. 스트리밍 요청은 디토크나이즈를 거친 첫 출력이 나갈 때 끝나고, 비스트리밍 요청은 스케줄러가 첫 토큰을 만들 때 끝납니다. 두 경우를 섞어 보지 않도록 `is_streaming` 라벨로 나눠서 봅니다.

`sglang:request_time_per_output_token_seconds`는 성공적으로 끝난 요청마다 TPOT를 한 번 기록합니다.

$$
\text{TPOT} = \frac{t_{\text{finished}} - t_{\text{first token}}}{n_{\text{completion}} - 1}
$$

여기서 $$t_{\text{finished}}$$는 요청이 끝난 시각, $$t_{\text{first token}}$$는 첫 토큰이 나온 시각, $$n_{\text{completion}}$$은 생성 토큰 수입니다. 첫 토큰의 지연은 TTFT에 속하므로 계산에서 뺍니다. 출력 토큰이 둘 미만인 요청, 첫 출력에서 끝난 스트리밍 요청, 중단된 요청, PD prefill 워커는 이 메트릭에 들어가지 않습니다. 토큰 가중치로 세는 `sglang:inter_token_latency_seconds`와 달리, 이 메트릭은 조건을 만족하는 요청마다 같은 가중치를 줍니다. 모델별 p95는 다음 쿼리로 구합니다.

```promql
histogram_quantile(
0.95,
sum by (model_name, is_streaming, le) (
rate(sglang:request_time_per_output_token_seconds_bucket[5m])
)
)
```

요청 하나의 디코드 속도(tokens/s)는 TPOT의 역수입니다. 그래서 p5 TPS는 `1 / p95 TPOT`로 구할 수 있습니다. 반면 평균 TPOT의 역수는 평균 TPS가 아닙니다. 실제 평균 TPS는 100과 33.3의 평균인 약 66.7 tokens/s입니다. 대시보드에 처리량을 표시할 때는 분위수끼리 뒤집어서 변환합니다.

### 누적 카운터로 추정하는 MFU

`sglang:estimated_flops_per_gpu_total`, `sglang:estimated_read_bytes_per_gpu_total`, `sglang:estimated_write_bytes_per_gpu_total`은 GPU별 추정 카운터입니다. `--enable-metrics`와 `--enable-mfu-metrics`를 모두 켜야 나옵니다. 값이 누적되므로 `rate(...)`로 초당 값을 구합니다. GPU당 평균 TFLOPS는 아래 쿼리로 얻습니다. 이 값을 GPU의 피크 TFLOPS로 나누면 MFU 추정치가 됩니다.

```promql
rate(sglang:estimated_flops_per_gpu_total[1m]) / 1e12
```

추정 메모리 대역폭(GB/s)은 읽기와 쓰기 카운터를 더해서 구합니다.

```promql
(rate(sglang:estimated_read_bytes_per_gpu_total[1m]) +
rate(sglang:estimated_write_bytes_per_gpu_total[1m])) / 1e9
```

### 과부하를 드러내는 Rust 프론트엔드 큐

Rust 프론트엔드(`sglang-server`)에는 과부하 신호가 따로 있습니다. `sglang:frontend_queue_depth`는 `stage` 라벨이 붙은 게이지로, 단계별 큐에서 대기 중인 요청 수를 나타냅니다. `intake` 큐는 요청을 거절하지 않고 자리가 날 때까지 기다립니다. `stage="mm_family"`는 성격이 다릅니다. `SGLANG_MM_FAMILY_ADMISSION_HIGH_WATER` 기준으로 `mm` 큐의 high-water를 넘어 429로 돌려보낸 멀티모달 생성 수입니다. 디퓨전 서버도 같은 `--enable-metrics`로 요청, 큐, 스테이지, LoRA 메트릭을 노출합니다.

### 로깅, 요청 덤프, 크래시 덤프로 하는 재현

요청 내용은 기본적으로 로그에 남지 않습니다. `--log-requests`로 기록을 켜고, 상세도는 `--log-requests-level`로 조절합니다. 로그 레벨은 실행 중에도 바꿀 수 있습니다. 다만 `/configure_logging`은 관리자 엔드포인트이므로, 서버를 `SGLANG_ADMIN_API_KEY`(또는 `--admin-api-key`)를 설정한 상태로 띄워야 합니다.

```bash
python3 -m sglang.srt.managers.configure_logging --url http://localhost:30000 --log-level=debug
```

같은 도구로 요청 덤프도 시작합니다. 아래 명령을 보내면 서버가 요청 100개마다 pickle 파일을 하나씩 씁니다. 저장된 덤프는 `scripts/playground/replay_request_dump.py`로 리플레이합니다.

```bash
python3 -m sglang.srt.managers.configure_logging --url http://localhost:30000 --dump-requests-folder /tmp/sglang_request_dump --dump-requests-threshold 100
```

서버가 죽는 상황에 대비하려면 실행할 때 `--crash-dump-folder /tmp/crash_dump`를 줍니다. 크래시가 나면 버퍼에 남아 있던 완료 요청과 처리 중이던 요청이 pkl 파일로 저장되고, 서버 인자와 실행 명령도 함께 담깁니다. NVIDIA CUDA에서는 이 옵션이 CUDA 초기화 전에 기본 환경변수를 설정합니다. 그 결과 CUDA 예외가 나면 디바이스 코어덤프가 남고, 살아 있는 스케줄러 프로세스의 코어덤프도 트리거됩니다. 코어덤프는 `/tmp/crash_dump/<hostname>/core.cuda.<timestamp>.<pid>`에 쓰입니다. 사용자가 직접 설정한 CUDA 코어덤프 환경변수(예: `CUDA_COREDUMP_FILE`)가 있으면 그 값이 우선합니다. OS 프로세스 코어덤프는 이 옵션이 설정하지 않습니다.

### 쿠버네티스 배포의 모델 캐시와 GPU 기반 확장

워커 발견은 앞서 본 sgl-router의 `--service-discovery`와 `--selector`가 맡습니다. 이 글에 따르면 HuggingFace 캐시 경로에 PersistentVolumeClaim을 마운트하면 모델 다운로드 비용은 첫 파드만 치르고, 공유 메모리는 메모리 기반 emptyDir로 제공합니다. GPU 메모리가 남아 있는데도 OOMKilled가 나면 호스트 메모리가 부족한 것이므로 `resources.limits.memory`를 늘리라고 권합니다. 오토스케일링은 DCGM에서 Prometheus를 거쳐 어댑터로 GPU 사용률 커스텀 메트릭을 노출하고, HPA가 CPU나 메모리 대신 이 GPU 부하를 기준으로 레플리카 수를 조절하는 구성을 예로 듭니다. 같은 글은 이 단일 파드 패턴이 모델이 GPU 한 장에 들어가지 않는 멀티노드 텐서 병렬화에는 맞지 않는다고 보고하며, 작성 시점에 공식 SGLang Helm 차트가 없었다고 적고 있습니다.

## 프리픽스 재사용이 많은 서빙을 위한 선택과 그 한계

요청 사이에 겹치는 접두사가 많고 하드웨어와 배포 방식을 자유롭게 고르고 싶다면 SGLang이 맞습니다. 반대로 NVIDIA GPU만 쓰고 원시 처리량이 가장 중요하다면 TensorRT-LLM이 앞설 수 있습니다.

### vLLM과 갈리는 지점은 프리픽스 비중

Learn AI의 TensorRT-LLM 페이지(2026-12-12)는 2026년 H100에서 측정한 독립 벤치마크를 인용합니다. 프리픽스 비중이 큰 Llama 3.1 8B 워크로드에서 SGLang은 초당 약 16,000 토큰, vLLM은 12,500 토큰을 냈고, 차이는 약 29%였습니다. 같은 페이지는 이 차이를 RadixAttention이 캐시된 계산을 재사용한 결과로 봅니다. 이 비교는 프리픽스가 많이 겹치는 조건에서 나온 것이므로, 접두사가 거의 겹치지 않는 워크로드에서도 같은 격차가 난다고 보기는 어렵습니다.

공식 수치 가운데 이 해석과 맞닿는 것은 앞서 본 캐시 인지 라우팅 벤치마크입니다. 그 벤치마크에서도 적중률이 오르자 처리량이 두 배 가까이 늘었습니다. 이득의 크기를 정하는 변수는 결국 적중률입니다.

### TensorRT-LLM: 처리량을 얻는 대신 유연성을 내준다

같은 페이지는 TensorRT-LLM이 NVIDIA 하드웨어에서 SGLang과 vLLM보다 원시 처리량이 15~30% 높다고 적습니다. 대신 설정 시간이 길고 NVIDIA 하드웨어에서만 돌아가므로, 배포 속도와 유연성이 우선인 환경에서는 SGLang이 유리하다고 평가합니다. SGLang은 앞서 본 대로 NVIDIA 밖의 여러 가속기를 네이티브로 지원합니다. 이기종 가속기를 섞어 쓰는 조직이라면 이 차이가 처리량 격차보다 크게 작용합니다.

설계 방향도 같은 페이지의 설명을 기준으로 비교할 수 있습니다. TensorRT-LLM 런타임은 in-flight 배칭으로 생성 스텝마다 새 요청을 배치에 넣고, 끝난 요청의 자원을 바로 해제합니다. KV 캐시는 고정 크기 페이지로 나눠 시퀀스가 길어질 때마다 할당하고, 공통 프리픽스를 가진 요청끼리 페이지를 공유합니다. SGLang의 HiRadixTree가 GPU·CPU·외부 저장소에 걸쳐 접두사를 관리하는 방식과 비교하면, 공유의 범위가 어디까지인지가 다릅니다. 멀티 GPU 구성은 노드 안에서 텐서 병렬화, 노드 사이에서 파이프라인 병렬화를 조합하는 방식을 예로 듭니다. H100에서 KV 캐시를 FP16에서 FP8로 바꾸면 배치 크기가 2~3배 커지고 처리량은 약 1.5배가 된다는 수치도 이 페이지의 TensorRT-LLM 설명에 속합니다. 따라서 이 수치를 SGLang에 그대로 옮겨 적용하면 안 됩니다.

### 고르기 전에 알아야 할 실패 모드

앞선 내용에서 다룬 제약 가운데 선택을 바꿀 만한 것은 다음과 같습니다.

- 하이브리드 모델의 상태 슬롯 동시성 상한(앞서 본 mamba 슬롯 산정)과 통합 메모리에서 꺼진 우선순위 선점. 앞서 본 `--disable-radix-cache`로 상한을 우회하면 SGLang을 고른 이유가 사라집니다.
- 개발 버전 `buffer_only`의 OOM 위험(앞서 본 고정 앵커 문제).
- 앞서 본 `--dp-size` 레플리카와 DPA의 조합 제약.
- 디퓨전 노드 간 실행의 좁은 검증 범위와 CUDA graph의 재현성 한계(앞서 본 디퓨전 구성).
- 코딩 에이전트 서빙에 필요한 `--enable-strict-thinking`(앞서 본 Qwen3.8 플래그).
- 모델 카드의 속도·정확도 수치 공백과 기능 확인에 그친 디퓨전 검증.

이 글의 판단은 이렇습니다. MiniCPM5-2B처럼 에이전트용 툴 호출과 멀티턴 대화가 대부분인 서비스라면 SGLang으로 시작하는 편이 낫습니다. sgl-router 뒤로 레플리카를 늘린 다음에는 앞서 본 `sglang:cache_hit_rate`와 p95 TPOT를 함께 지켜보며 판단합니다. 적중률이 낮게 유지되고 GPU가 NVIDIA 한 종류뿐이라면 TensorRT-LLM을 같은 트래픽으로 직접 벤치마크해 볼 만합니다. 위의 15~30%나 29% 같은 서드파티 수치를 그대로 믿고 결정하기보다, 운영하는 워크로드에서 직접 잰 값을 기준으로 삼아야 합니다.

- - -

### Sources
* [Welcome to SGLang - SGLang Documentation](https://docs.sglang.io/)
* [HiCache System Design and Optimization - SGLang Documentation](https://docs.sglang.io/docs/advanced_features/hicache_design)
* [DP, DPA and sgl-router - SGLang Documentation](https://docs.sglang.io/docs/advanced_features/dp_dpa_router_guide)
* [Parallelism Overview - SGLang Documentation](https://docs.sglang.io/docs/sglang-diffusion/parallelism)
* [Unified Memory Design - SGLang Documentation](https://docs.sglang.io/docs/advanced_features/unified_memory_design)
* [Qwen3.8-Flash-Next - SGLang Documentation](https://docs.sglang.io/cookbook/autoregressive/Qwen/Qwen3.8-Flash-Next)
* [Ming-Image - SGLang Documentation](https://docs.sglang.io/cookbook/diffusion/inclusionAI/Ming-Image)
* [MOVA - SGLang Documentation](https://docs.sglang.io/cookbook/diffusion/MOVA/MOVA)
* [MiniCPM5-2B - SGLang Documentation](https://docs.sglang.io/cookbook/autoregressive/OpenBMB/MiniCPM5-2B)
* [Observability - SGLang Documentation](https://docs.sglang.io/docs/advanced_features/observability)
* [Production Metrics - SGLang Documentation](https://docs.sglang.io/docs/references/production_metrics)
* [HiCache in SGLang: hybrid-model caching with up to 15.5× input throughput &#124; SGLang Blog](https://www.sglang.io/blog/hicache)
* [Deploy SGLang on Kubernetes for Production LLM Inference &#124; Markaicode](https://markaicode.com/howto/how-to-deploy-sglang-production-kubernetes/)
* [TensorRT-LLM - Learn AI](https://ai.miraheze.org/wiki/TensorRT-LLM)
* [sglang/docs/advanced_features/server_arguments.md at v0.5.1 · sgl-project/sglang · GitHub](https://github.com/sgl-project/sglang/blob/v0.5.1/docs/advanced_features/server_arguments.md)
* [sglang/docs/docs/advanced_features/hicache_best_practices.mdx at main · sgl-project/sglang · GitHub](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/hicache_best_practices.mdx)
