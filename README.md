# Memristor AI Gauge Lab — 판정 안정성 연구 시뮬레이터

> **중요:** 이 프로젝트의 모든 결과는 MNIST 데이터와 **가상 멤리스터 모델**로 만든 시뮬레이션입니다. 실제 반도체 칩을 측정한 값이 아닙니다.
> 전도도 범위(1.4–3.5 mS), 64단계, 편차 수준(0/1/2/5/10/20%), 학습 조건은 연구 계획서를 바탕으로 한 **잠정 설정값**입니다.

고등학생 4인 연구팀을 위해 만든 재현 가능한 연구 프로젝트입니다. 멤리스터 기반 AI 반도체가 손글씨 숫자를 판정할 때 **읽기 편차**와 **소자 간 편차**가 정확도·재현성·판정 일치도에 어떤 영향을 주는지 Python으로 실험하고, 그 결과를 React 대시보드 5개 화면으로 보여줍니다.

- **연구 계산의 기준:** Python 연구 엔진이 생성한 JSON (`results/`, `web/public/data/`)
- **대시보드:** Python이 내보낸 가중치와 실험 결과를 읽어 표시하고, 화면 2의 실시간 추론은 검증된 TypeScript 모듈이 브라우저에서 직접 계산
- **요약 보고서:** [results/SUMMARY_REPORT.md](results/SUMMARY_REPORT.md)

---

## 1. 대시보드 화면

| 번호 | 화면 | 주요 내용 |
| --- | --- | --- |
| 01 | 멤리스터 계산 원리 | 옴의 법칙 `I = V × G` 슬라이더, 1.4–3.5 mS·64단계 전도도 스트립, 0.580 mA 합산 예시, 차동 멤리스터 쌍(`G_eff = G₊ − G₋`), 3입력 × 2출력 교차 어레이 행렬 계산 |
| 02 | 직접 AI 판정 | 280×280 캔버스에 손글씨를 그리면 MNIST 형식(20px 상자, 무게중심 정렬)으로 전처리 후 브라우저에서 멤리스터 추론. 읽기/소자 간 편차 0–20%, 새 칩 생성, 확률 막대, 1등−2등 판정 여유, 읽기 이력, 디지털 float 기준 비교, 클리핑 기록 |
| 03 | 칩 비교 | 검증 이미지 30장 × 6개 가상 칩 × 5회 반복(Python 생성 `chip_lab.json`). 조건·이미지·칩을 바꾸며 칩별 다수결, 반복 변화, 평균 판정 여유, 칩별 전도도 오프셋·클리핑 비교 |
| 04 | AI 칩 건강검진 | 30장 × 10칩 × 5회 = 1,500회 판정 여유의 Gauge R&R(분산 4성분), κ(Cohen/Fleiss), 진단과 실험 2 근거 기반 권고, 난이도별 표, 숨겨진 조건 5세트 블라인드 진단 연습 |
| 05 | 연구 결과 | 실험 1~4 그래프와 선택 조건 비교, 실험 1 전체 표, 최종 평가(공식 test 10,000장), 데이터 정책, 실험 5 보류 안내 |

디자인은 반도체 실험실 대시보드 스타일(다크 사이드바 + 라이트 워크스페이스, IBM Plex Mono 숫자, Noto Sans KR 본문)이며 모바일·태블릿·데스크톱에 대응합니다. 해시 라우팅(`#/principle`, `#/draw`, `#/compare`, `#/health`, `#/results`)을 사용합니다.

---

## 2. 빠른 시작

### Python 연구 엔진

프로젝트 루트에서 실행합니다. Python 3.12.3, CPU 전용 PyTorch(`torch 2.15.0+cpu`, `torchvision 0.29.2+cpu`)에서 검증했습니다.

```bash
python3.12 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate

pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r python/requirements.txt
pip install -e python
```

MNIST 다운로드와 전체 실험 실행:

```bash
python -m memristor_ai.cli all
```

CPU 환경에서 전체 실행은 수 분 이상 걸릴 수 있습니다. 단계별로 실행하거나 캐시를 무시하려면 `--force`를 붙입니다.

```bash
python -m memristor_ai.cli prepare-data   # MNIST 다운로드 + 50k/10k/10k 분리
python -m memristor_ai.cli train          # 일반 MLP + 편차 고려 학습 모델
python -m memristor_ai.cli tune           # 검증 데이터로 적응형 임계값 조정
python -m memristor_ai.cli exp2           # 해결 방법 비교 (실험 3 권고 근거 연결)
python -m memristor_ai.cli exp3           # AI 칩 Gauge R&R 건강검진
python -m memristor_ai.cli exp4           # 3σ 재판정 규칙 (실험 3 σ 사용)
python -m memristor_ai.cli exp1           # 편차와 판정 재현성
python -m memristor_ai.cli blind          # 블라인드 진단 세트
python -m memristor_ai.cli figures        # 논문용 그림 재생성
python -m memristor_ai.cli export-web     # web/public/data 로 내보내기
python -m memristor_ai.cli report         # results/SUMMARY_REPORT.md 생성
```

`python -m memristor_ai.cli --config <경로> <명령>`으로 다른 설정 파일을 지정할 수 있습니다. 모든 상대 경로는 프로젝트 루트 기준입니다. 실행에 성공하면 `data/`, `artifacts/`, `results/`, `web/public/data/`가 갱신됩니다(`data/`와 `artifacts/`는 `.gitignore` 대상).

### React 대시보드

Node 24.22.1에서 검증했습니다.

```bash
cd web
npm install
npm run dev       # http://localhost:3000
```

| 명령 | 내용 |
| --- | --- |
| `npm run dev` | Vite 개발 서버 (`0.0.0.0:3000`) |
| `npm test` | Vitest: Python–TypeScript 일치 테스트 9개 (`src/test/parity.test.ts`) |
| `npm run build` | `tsc --noEmit && vite build` → `web/dist/` |
| `npm run preview` | 빌드 결과를 `0.0.0.0:3000`에서 미리보기 |

대시보드는 `web/public/data/*.json`을 실행 시 `fetch`로 읽습니다. 큰 모델 JSON을 번들에 넣지 않으며, Vite `base: './'` 설정으로 정적 호스팅 하위 경로에서도 동작합니다. 파일을 `index.html`로 직접 열면 `fetch`가 막히므로 반드시 개발 서버나 정적 서버로 실행하세요. 데이터를 다시 만들었다면 `python -m memristor_ai.cli export-web` 후 브라우저를 새로고침합니다.

### 공개 배포

같은 대시보드를 GitHub Pages와 Freebuff Sites에서 제공합니다.

- GitHub Pages: https://rlazmq.github.io/-/ (화면 경로: `#/principle`, `#/draw`, `#/compare`, `#/health`, `#/results`)
- Freebuff Sites 운영: https://memristor-ai-gauge-lab-nlzcy3.freebuff.site
- Freebuff Sites 미리보기: https://memristor-ai-gauge-lab-nlzcy3-preview.freebuff.site

GitHub Pages는 `main`에 푸시하면 `.github/workflows/pages.yml`이 `web` 테스트와 빌드를 거쳐 `web/dist`를 자동 배포합니다. 저장소 Settings → Pages의 Source는 GitHub Actions로 설정되어 있어야 합니다.

배포 대상은 `web/dist/`의 빌드 산출물뿐입니다. `sites/worker.js`는 `env.ASSETS.fetch(request)`로 정적 자산을 서비스하고, `sites/manifest.json`은 업로드할 Worker 모듈과 자산 폴더를 지정합니다. 사이트 ID는 `sites/site-id.txt`에 있습니다. 로컬 workerd 검증은 프로젝트 루트에서 다음과 같이 실행합니다.

```bash
npm --prefix web run build
npx wrangler@4 dev --config sites/wrangler.jsonc
```

웹 소스를 수정하면 `main` 푸시 시 GitHub Pages에 자동 배포됩니다. Freebuff Sites 주소에도 반영하려면 `web/dist/`를 다시 빌드하고 Freebuff Sites로 재배포해야 합니다. Python 재실험 결과를 반영하려면 `export-web` 후 다시 빌드합니다.

### 테스트

```bash
python -m pytest python/tests -q
cd web && npm test && npm run build
```

- Python 테스트 22개: 자동 테스트 1~8(옴의 법칙·64단계 격자, 0% 편차 양자화, 시드 재현성, 읽기 편차 매 읽기 새로움, 소자 간 편차 칩 고정, 클리핑과 절단 정규분포 모멘트, 데이터 분리 누수 검사, 웹 JSON 일치)와 투표·중단 규칙·κ·Gauge ANOVA(statsmodels 교차검증)·권고 진단·보고서 단위 회귀 테스트
- 웹 테스트 9개: Python이 저장한 `parity_fixtures.json`을 TypeScript 멤리스터 추론으로 다시 계산해 판정·확률·로짓·여유가 허용 오차 안에 일치하는지 확인

---

## 3. 모델과 편차 정의

### 데이터 분리

- MNIST 공식 train 60,000장을 seed `20261215`로 학습 50,000장 / 검증 10,000장으로 분리했고, 학습·검증 인덱스 교집합은 0입니다.
- 공식 test 10,000장은 **최종 평가 전용**입니다. 학습, 조기 종료, 임계값 조정, 난이도 선정, Gauge 이미지 선정 어디에도 사용하지 않았습니다.
- 검증 데이터는 조기 종료, 적응형 임계값 조정(2,000장), 난이도별 Gauge 이미지 30장 선정, `chip_lab` 30장 비교에만 사용했습니다.

### 신경망

- 구조: `784 → 128 (ReLU) → 10`
- 편향(bias)은 교차 어레이 읽기 뒤 디지털로 더합니다.
- 학습: Adam, lr 0.001, weight decay 0.0001, batch 256, 최대 18 epoch, StepLR(step 6, gamma 0.5), 조기 종료 patience 4, CPU 전용.
- 체크포인트 선택: 검증 데이터의 **clean 멤리스터 정확도** 최고 epoch.
- 편차 고려 학습 모델: 학습 중 읽기 편차 5% + 소자 간 편차 5%를 경험합니다. 소자 간 잡음은 epoch마다 칩 1개를 고정 생성하고, 읽기 잡음은 미니배치마다 새로 만들며, 64단계 차동 전도도 양자화는 straight-through estimator로 통과시킵니다.

### 멤리스터 가중치 사상

| 항목 | 값 / 규칙 |
| --- | --- |
| 전도도 범위 | 1.4–3.5 mS (`span = 2.1 mS`) |
| 양자화 | 64단계, 양 끝 포함, `step = 2.1 / 63 ≈ 0.0333 mS`, 가장 가까운 단계로 반올림 후 클리핑 |
| 가중치 기준 | 층별 `W_ref = max(abs(W))` |
| 정규화 | `r = clip(W / W_ref, −1, 1)` |
| 차동 쌍 목표 | `G₊* = G_min + (1 + r)/2 × span`, `G₋* = G_min + (1 − r)/2 × span` |
| 유효 전도도 | `G_eff = (W_ref / span) × (G₊ − G₋)` |
| 가중치 클리핑 | `G₊*, G₋*`가 64단계 격자 밖이면 반올림·클리핑 |

화면 1의 3입력 × 2출력 예시 전도도는 모두 이 64단계 격자 값입니다.

### 읽기 편차와 소자 간 편차

편차 수준 `level_pct`는 전도도에 곱하는 상대 잡음 `ε ~ Normal(0, (level_pct/100)²)`의 표준편차(%)입니다. 전도도 범위 1.4–3.5 mS에 대한 %가 아닙니다.

- **소자 간 편차(칩 생성 시 고정):** `G_chip = clip(G_prog × (1 + ε_device), G_min, G_max)`. 칩을 만들 때 셀마다 한 번 뽑고, 그 칩의 모든 읽기에서 **고정**됩니다. 새 칩 시드로 만들면 다른 오프셋이 생깁니다.
- **읽기 편차(매 읽기 새로움):** `G_read = clip(G_chip × (1 + ε_read), G_min, G_max)`. 같은 칩에서 같은 사진을 다시 읽어도 매번 새 잡음이 생깁니다.
- **클리핑 기록:** 칩 생성 시 실제로 잘린 셀 수와 비율, 읽기 1회당 기대 클리핑 셀 수를 기록합니다.
- **대규모 평가 근사:** 실험 1~4는 셀별 절단 정규분포의 1·2차 모멘트를 계산해 층별 사전활성화 잡음을 가우시안으로 전파하는 `ChipReadModel`을 사용합니다. 정확한 셀 샘플링(`exact_read_probs`)은 테스트와 소규모 검증에 씁니다. 절단 정규분포 평균·분산 공식은 몬테카를로 테스트로 확인합니다.
- **난수와 재현성:** Python과 TypeScript 모두 Mulberry32 + Box–Muller를 같은 연산 순서로 구현했습니다. 시드를 고정하면 같은 칩·같은 읽기 편차가 재현되고, 시드가 다르면 달라집니다. 웹에는 소수 8자리로 반올림한 가중치를 내보내며, 같은 입력·시드에서 확률·로짓·판정 여유가 허용 오차 안에 일치하는지 테스트합니다.

---

## 4. 실험 설계와 핵심 결과

전체 18개 조건 표, 모든 방법 조합, 그림은 [results/SUMMARY_REPORT.md](results/SUMMARY_REPORT.md)에 있습니다. 아래는 대표 수치입니다.

### 최종 평가 (공식 test 10,000장, 0% 편차)

| 모델 | 최종 평가 정확도 |
| --- | --- |
| 일반 MLP (float) | 97.39% |
| 기준 멤리스터 (64단계 차동 전도도, 편차 0%) | 97.40% |
| 편차 고려 학습 멤리스터 (편차 0%) | 96.90% |

- 양자화 차이(기준 멤리스터 − float): **+0.01%p**
- 편차 고려 모델 − 기준 모델(0% 편차): **−0.50%p**
- 검증 선택 정확도: 일반 97.23%(epoch 17), 편차 고려 97.09%(epoch 14)

### 실험 1 — 편차와 판정 재현성

공식 test 10,000장. 주 칩 1개에서 이미지마다 10회 반복(평균 읽기 정확도·뒤집힘), 별도로 10개 칩에서 이미지마다 1회(칩 불일치)를 측정했습니다.

| 조건 | 평균 읽기 정확도 | 10회 다수결 정확도 | 반복 뒤집힘 | 칩 불일치 | 클리핑(칩 생성 / 읽기 1회 기대) |
| --- | --- | --- | --- | --- | --- |
| 읽기 5% | 95.09% | 97.18% | 15.58% | 15.40% | 0 / 7.4셀 |
| 소자 간 5% | 92.89% | 92.89% | 0.00% | 16.27% | 11 / 0.0셀 |
| 둘 다 5% | 92.65% | 95.75% | 23.08% | 38.23% | 9 / 13.5셀 |

- 읽기 편차만 있으면 같은 칩의 반복 판정이 흔들리지만(뒤집힘 15.6%), 여러 번 읽어 다수결하면 정확도가 회복됩니다(95.09% → 97.18%).
- 소자 간 편차만 있으면 반복 뒤집힘은 0이지만, 칩이 바뀌면 판정이 달라집니다(칩 불일치 16.3%). 반복 읽기로는 고정된 칩 오차를 줄일 수 없습니다.
- 20%에서는 두 편차 모두 판정을 무너뜨립니다(읽기 20% 평균 40.61% / 다수결 74.60%, 소자 간 20% 31.32%, 둘 다 20% 23.13% / 31.14%).

### 실험 2 — 해결 방법 비교

공식 test 10,000장 × 가상 칩 5개 × 조건마다 10회 독립 판정 시행. 적응형 다수결 임계값은 검증 데이터 2,000장에서만 조정했습니다(최고 정확도 −0.2%p 이내 후보 중 평균 읽기 최소).

| 조건 | 고정 1회 | 적응형 다수결 | 편차 고려 학습 | 편차 고려 + 3회 다수결 |
| --- | --- | --- | --- | --- |
| 읽기 5% | 95.06% (1회) | 96.47% (1.24회) | 96.32% (1회) | 96.66% (3회) |
| 소자 간 5% | 95.71% (1회) | 95.71% (1회) | 96.27% (1회) | 96.27% (3회) |
| 둘 다 5% | 90.99% (1회) | 93.79% (2.06회) | 95.49% (1회) | 95.94% (3회) |
| 둘 다 10% | 63.71% (1회) | 74.72% (3.53회) | 85.81% (1회) | 90.41% (3회) |
| 둘 다 20% | 24.10% (1회) | 28.05% (3.34회) | 39.16% (1회) | 46.20% (3회) |

- 읽기 편차가 지배적이면 반복 다수결(고정 3·5회, 적응형)이 효과적입니다.
- 소자 간 편차가 지배적이면 반복 읽기는 도움이 되지 않고, 편차 고려 학습이 더 나은 경우가 많습니다. 다만 학습 잡음이 5%+5%로 고정되어 있어 실제 편차가 1~2%로 작으면 오히려 손해일 수 있습니다(예: 소자 간 1%에서 −0.39%p).
- 둘 다 10%처럼 강한 복합 편차에서는 편차 고려 학습과 3회 다수결을 조합한 전략이 가장 높았습니다(90.41%).
- `정확도/읽기 = accuracy / mean_reads`는 참고용 비율이며 단독 품질 점수가 아닙니다.

### 실험 3 — AI 칩 Gauge R&R 건강검진

검증 데이터에서 기준 모델의 clean 판정 여유 순으로 고른 이미지 30장(난이도별 10장), 가상 칩 10개, 반복 5회 = 조건마다 1,500회 관측입니다. 응답 변수는 각 읽기의 **판정 여유(소프트맥스 1등 확률 − 2등 확률)**입니다.

- 모형: `y_ijk = μ + image_i + chip_j + (image × chip)_ij + error_ijk`, 균형 이원 확률효과 ANOVA.
- 음의 분산 추정은 0으로 절단합니다. statsmodels OLS 교차검증(기본 조건 `both_5`)의 SS 최대 절대 차이는 `1.492e-12`입니다.
- **%GRR(총분산)** = `100 × σ_gauge / σ_total` (AIAG 방식의 study variation, 참고용).
- **Gauge 분산 기여** = `100 × σ²_gauge / σ²_total`. 진단 규칙의 "Gauge 분산 10% 미만" 기준은 이 분산 기여를 씁니다. 두 정의는 다릅니다.
- `gauge = chip + interaction + repeat`, `칩 관련 = chip + interaction`.
- **판정 능력 지수(SNR)** = `σ_image / σ_gauge` (이 프로젝트에서 정의한 신호 대 잡음비, AIAG 표준 아님), `ndc = floor(1.41 × σ_image / σ_gauge)`.

| 조건 | %GRR(총분산) | Gauge 분산 기여 | Gauge 중 반복 share | Gauge 중 칩 관련 share | SNR | ndc | 반복 뒤집힘 | 칩 불일치 | 칩 내 Fleiss κ | 칩 간 Fleiss κ | 정답 대비 Cohen κ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 읽기 5% | 50.8% | 25.8% | 99.2% | 0.8% | 1.70 | 2 | 34.0% | 33.3% | 0.729 | 0.774 | 0.755 |
| 소자 간 5% | 48.8% | 23.8% | 0.0% | 100.0% | 1.79 | 2 | 0.0% | 33.3% | 1.000 | 0.726 | 0.746 |
| 둘 다 5% (기본) | 68.5% | 46.9% | 83.4% | 16.6% | 1.06 | 1 | 32.3% | 36.7% | 0.764 | 0.726 | 0.716 |
| 둘 다 10% | 94.0% | 88.4% | 90.0% | 10.0% | 0.36 | 0 | 69.0% | 80.0% | 0.471 | 0.476 | 0.540 |

κ 정의:

- **칩 내 Fleiss κ:** 칩마다 30장 × 5회 반복 판정을 평가자 5명으로 보고 계산한 뒤 10개 칩 평균.
- **칩 간 Fleiss κ:** 이미지마다 10개 칩의 다수결 라벨(동점은 가장 작은 숫자)을 평가자 10명으로 보고 계산.
- **칩 간 쌍별 Cohen κ:** 45개 칩 쌍 각각의 Cohen κ 평균.
- **정답 대비 Cohen κ:** 칩별 다수결 라벨과 실제 정답의 Cohen κ를 10개 칩 평균.

**진단 규칙(발견적 기준, 인증 기준 아님):**

1. Gauge 분산 기여가 전체의 10% 미만이고, 실제 반복 뒤집힘과 칩 불일치가 모두 0일 때만 **안정**.
2. 반복 share ≥ 60% → **읽기 편차 우세** (1차 권고: 적응형 다수결, 후보: 고정 3회·5회).
3. 칩 관련 share ≥ 60% → **칩 간 편차 우세** (1차 권고: 편차 고려 학습, 후보: 편차 고려 + 3회).
4. 반복·칩 관련 share가 모두 ≥ 25%이고 어느 쪽도 60% 미만 → **혼합** (1차 권고: 편차 고려 + 3회 다수결).
5. 그 외에는 상대적으로 큰 성분을 기준으로 판단합니다.

같은 조건의 실험 2 근거를 함께 제시하며, 1차 권고가 기준(`fixed_1`)보다 개선되지 않으면 `evidence_supports_primary=false`로 표시합니다(예: `device_1`, `device_2`). 기본 18개 조건에서는 혼합 진단이 발생하지 않았으며, 혼합 규칙은 단위 테스트로 검증했습니다.

### 실험 4 — 3σ 재판정 규칙

- σ는 실험 3의 같은 조건 반복성 표준편차 `σ_repeat`입니다. 임계값 = `3 × σ_repeat`.
- 첫 읽기와 추가 읽기의 **평균 소프트맥스 확률**로 판정 여유를 계산하고, 여유 > 임계값이면 중단, 아니면 최대 5회까지 하나씩 더 읽어 다수결합니다(동률은 누적 확률합, 그래도 동률이면 작은 숫자).
- 비교 대상: 고정 1·3·5회, 검증 조정 적응형(`adaptive_tuned`), 3σ.

| 조건 | 3σ 임계값 | 3σ 정확도 (평균 읽기) | 조정 적응형 정확도 (평균 읽기) | 고정 1회 정확도 |
| --- | --- | --- | --- | --- |
| 읽기 5% | 0.471 | 96.36% (1.16회) | 96.52% (1.25회) | 95.05% |
| 읽기 10% | 0.719 | 89.67% (1.85회) | 93.11% (3.19회) | 81.16% |
| 소자 간 5% | 0.000 | 94.59% (1.00회) | 94.59% (1.00회) | 94.59% |
| 둘 다 5% | 0.568 | 93.99% (1.31회) | 94.44% (1.85회) | 92.23% |
| 둘 다 10% | 0.805 | 70.62% (2.51회) | 72.97% (3.56회) | 62.20% |

- 3σ는 적은 추가 읽기로 적응형에 가까운 정확도를 얻는 경우가 있지만, 읽기 10%처럼 정확도가 더 낮으면서도 조정 적응형보다 적게 읽는 **정확도–비용 교환**이 나타납니다.
- 소자 간 편차만 있으면 `σ_repeat = 0`이므로 3σ = 0이 되어 판정 여유가 0보다 크면 첫 읽기에서 종료합니다. 이는 버그가 아니라 반복성만 반영하는 규칙의 구조적 한계입니다.
- 3σ는 칩 간 고정 편차·상호작용을 보정하지 않으며, 확률 보정(calibration)을 하지 않고, 정확도를 보장하지 않습니다. σ도 30장·10칩 추정값이라 표본 변동이 있습니다. 자세한 한계 7가지는 요약 보고서와 화면 5에 있습니다.

### 블라인드 진단

- 숨긴 조건 5세트: `both_10`, `read_10`, `device_20`, `device_10`, `both_1`.
- 진단 지표만 담은 `blind_analysis_only.json`과 정답 `blind_answer_key.json`을 분리했습니다.
- 자동 최근접 이웃 분류기(실험 3 참조 격자 기반): 편차 종류·정확한 편차 수준·상대 크기 모두 **5/5(100%)**.
- **한계:** 참조 격자와 블라인드 세트가 같은 30장 이미지·같은 기준 모델을 쓰므로 독립적인 외부 검증이 아닙니다. **사람 블라인드 테스트는 수행되지 않았습니다.** 팀원이 분석 전용 파일만 보고 진단한 뒤 정답 파일과 비교하는 실제 블라인드 테스트가 별도로 필요합니다. 화면 4에는 진단 지표만 보고 연습하는 5세트 블라인드 연습 기능이 있습니다.

### 실험 5 — 소자 비선형성 (보류)

- 상태: `deferred_pending_verified_device_model`
- 연구 계획서의 비선형성 임시 수치(0.84, 0.19)는 검증되지 않은 값입니다. 검증된 비선형성 방정식과 펄스 폭 모델이 없으므로 임의의 물리 수식을 만들지 않았고, 계산에도 사용하지 않았습니다. 물리 모델이 확인되면 구현합니다.

---

## 5. 결과 파일과 웹 데이터

```text
config/experiment.json          모든 설정(시드, 경로, 전도도, 편차, 학습, 실험)
python/memristor_ai/            Python 연구 엔진
python/tests/                   pytest 테스트 22개
results/
  SUMMARY_REPORT.md             전체 실험 요약 보고서
  test_metrics.json             최종 평가 지표
  data_manifest.json            데이터 분리·해시·정책
  recommendations.json          조건별 진단·권고·실험 2 근거
  tuning/threshold_tuning.json  적응형 임계값 조정 결과
  exp1/ exp2/ exp3/ exp4/       설정, 지표 CSV, 추론 CSV(gz), 요약 JSON
  blind/                        분석 전용 파일, 정답 파일, 측정 원자료
  figures/                      논문용 그림 PNG 10장
web/
  src/lib/                      TypeScript 멤리스터 모델, RNG, MNIST 전처리, 타입
  src/components/ui.tsx         공통 UI 컴포넌트
  src/screens/                  5개 화면 컴포넌트
  src/test/parity.test.ts       Python–TypeScript 일치 테스트
  public/data/                  대시보드가 fetch로 읽는 JSON (Python export-web 산출물)
sites/
  worker.js                     정적 자산 서비스 Worker (env.ASSETS.fetch)
  manifest.json                 Freebuff Sites 배포 manifest
  wrangler.jsonc                로컬 workerd 테스트 설정
  site-id.txt                   배포 사이트 ID
```

`web/public/data/`의 6개 파일:

| 파일 | 내용 |
| --- | --- |
| `manifest.json` | 프로젝트 메타데이터, 설정 요약, 데이터 정책, 최종 평가 지표, 그림 목록 |
| `models.json` | 전도도 사양과 두 모델(기준·편차 고려)의 층별 가중치·편향(소수 8자리) |
| `experiments.json` | 실험 1~4 조건별 지표, 임계값 조정, 블라인드, 실험 5 상태 |
| `gauge_images.json` | Gauge 이미지 30장(라벨, 난이도, clean 여유, 784 uint8 픽셀) |
| `chip_lab.json` | 6개 칩 × 30장 × 5회 판정 결과와 시나리오 18개, 칩별 통계 |
| `parity_fixtures.json` | Python–TypeScript 일치 테스트용 고정 입력·시드·기대값 |

웹 대시보드는 `manifest.json`, `models.json`, `experiments.json`, `gauge_images.json`, `chip_lab.json`을 실행 시 읽습니다. 화면 5의 실험 수치는 Python JSON을 그대로 표시하며, 화면 2의 실시간 추론만 동일한 TypeScript 멤리스터·RNG 모듈로 계산합니다.

---

## 6. 주요 설정 (`config/experiment.json`)

| 키 | 값 / 설명 |
| --- | --- |
| `seed` | 20261215 (데이터 분리, 실험 기본 시드) |
| `data` | `train_size` 50000, `validation_size` 10000, `test_size` 10000, `test_policy` |
| `model` | 784 → 128(ReLU) → 10, 편향 디지털 가산 |
| `training` | epochs 18, batch 256, lr 0.001, weight_decay 0.0001, early_stopping_patience 4, `plain_seed` 20261215, `variation_aware_seed` 20261216, 편차 고려 학습 5%+5% |
| `memristor` | `g_min_ms` 1.4, `g_max_ms` 3.5, `quantization_levels` 64, `deviation_levels_pct` [0,1,2,5,10,20], `read_voltage_v` 0.1, 편차·클리핑 정의 |
| `threshold_tuning` | 검증 2,000장, 후보 임계값 15개, `accuracy_slack` 0.002, 최소 평균 읽기 선택 |
| `exp1` | modes 3 × levels 6, 주 칩 반복 10회, 비교 칩 10개 |
| `exp2` | 칩 5개, 결정 시행 10회, 최대 5회 읽기, 방법 6개 |
| `exp3` | 검증 이미지 30장(난이도별 10장), 칩 10개, 반복 5회, 기본 조건 `both`/5%, κ 설정 |
| `exp4` | `sigma_multiplier` 3.0, 최대 5회, 결정 시행 10회, σ 출처 = 실험 3 `σ_repeat` |
| `recommendation` | 안정 기준 10%, 우세 share 60%, 혼합 share 25%, 근거 규칙 |
| `blind` | 세트 5개, 칩 10개, 반복 5회, `selection_seed` 20261225 |
| `exp5` | `deferred_pending_verified_device_model`, 임시 비선형성 값(계산 미사용) |
| `paths.web_data_dir` | `web/public/data` |

설정을 바꾸면 `python -m memristor_ai.cli all --force`로 전체를 다시 계산하고, 웹 테스트로 Python–TypeScript 일치를 다시 확인하세요.

---

## 7. 한계와 주의

- **가상 모델:** 실제 칩 측정이 아닌 시뮬레이션입니다. 전도도 범위, 64단계, 편차 수준, 학습 조건은 잠정 설정값이며 실제 소자 특성으로 검증되어야 합니다.
- **편차 모델의 단순화:** 편차를 전도도에 곱하는 정규 잡음으로 모델링했습니다. 비선형 전도도 변화, 시간 드리프트, 온도, 펄스 프로그래밍 오류 등은 포함하지 않았습니다(실험 5 보류).
- **모멘트 근사:** 실험 1~4의 읽기 클리핑은 셀별 절단 정규분포 모멘트에서 계산한 기대 셀 수이며, 실제 셀 샘플링과 완전히 같지는 않습니다. 웹 화면 2의 실시간 추론은 층별 모멘트 근사를 사용하고, Python과의 일치는 동일한 근사를 공유하는 테스트로 검증합니다.
- **Gauge R&R:** 제조업 측정시스템 분석을 AI 칩 판정에 응용한 것입니다. 이미지 난이도를 넓게 섞어 사진 간 분산이 크므로 %GRR이 낮게 보일 수 있습니다. 10%/60%/25% 임계값과 판정 능력 지수(SNR)는 인증 기준이 아닌 프로젝트 내부 발견적 기준입니다. κ는 범주 유행·평가자 편향·κ 역설에 민감하고 숫자의 순서를 고려하지 않으며, 30장 표본이라 불확실성이 큽니다.
- **확률 보정 없음:** 판정 여유는 소프트맥스 확률 차이이며 보정된 확률이나 통계적 신뢰구간이 아닙니다.
- **블라인드:** 자동 분류 정확도 100%는 같은 참조 격자를 사용한 최소 점검입니다. 사람 블라인드 테스트는 수행되지 않았습니다.
- **혼합 진단:** 진단 규칙과 단위 테스트는 있지만 기본 18개 조건에서는 혼합 조건이 나오지 않았습니다. 다른 편차 조합에서는 검증이 필요합니다.
- **실험 5:** 검증된 소자 물리 모델이 없어 보류했습니다. 0.84/0.19 같은 미검증 수치를 물리 법칙처럼 사용하지 않았습니다.

---

## 8. 라이선스·출처

- 데이터: MNIST (`torchvision.datasets.MNIST`, Yann LeCun 등 원 저작자)
- 수치 계산: NumPy, pandas, SciPy, statsmodels, scikit-learn, PyTorch(CPU)
- 웹: React 18, TypeScript, Vite 5, Tailwind CSS 3, Recharts 2, lucide-react
- 프로젝트 내부 문서: [results/SUMMARY_REPORT.md](results/SUMMARY_REPORT.md) · [config/experiment.json](config/experiment.json) · [results/figures/](results/figures/)
