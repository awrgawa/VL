# False-premise 실험 후속 과제

## 9175 전체 자연 생성 재개와 발표 전 점검

세 백본 모두 고정 응답과 자연 생성을 동일한 3,838장에 평가한다. 축소 평가에 사용한 기존 690장과 신규 256장은 전체에 포함된다. 고정 응답 점수는 이미 완성된 9175 기록을 유지한다. Qwen은 기존 응답과 토큰 체크포인트에서 이어서 계산한다. LLaVA와 OneVision은 축소 평가에서 생성한 신규 256장의 응답 3,072건씩을 입력, 설정, 토큰 기록과 대조한 뒤 재사용한다. 평가 목록과 점수 계산식은 그대로 유지한다.

1. [전체 평가 상태](results/false_premise_final_9175/status.json)를 확인한다. 세 백본의 여섯 문구에 대한 AUROC·AUPR와 최저·중립 문구 성능이 `results/false_premise_final_9175/final_report.md`에 집계된다.
2. [후속 실행기](scripts/reproduce/run_false_premise_followup.py)는 전체 평가가 끝나고 잠금이 해제된 뒤에만 진행한다. [대기열과 진행 상태](results/false_premise_final_9175/controls/status.json)를 확인한다. 이번 후속 실행의 종료 시한은 2026년 12월 15일 00시 15분 UTC다. 시한은 추가 검증에만 적용한다.
3. [공통 대상 분석](scripts/reproduce/false_premise_final_checks.py)이 여섯 문구에서 모두 채점된 동일한 객체만 비교한다. 신규 MSCOCO 1,000장 중 기존에 자연 생성 결과를 발표 준비용으로 집계한 첫 256장과 나머지 744장도 따로 확인한다. 파일은 `checks.md`와 `checks.json`이다.
4. [이미지 교체와 일반 지시문 대조](scripts/reproduce/false_premise_generic_controls.py)는 신규 MSCOCO 1,000장에 대해 [사전 고정한 배정](results/false_premise_final_9175/controls/design.json)을 따른다. 원래 LSS와 토큰은 유지하고, 일반 지시문의 CAFe만 다른 이미지에서 가져오거나 일반 지시문을 다른 표현으로 바꾼다. [집계](scripts/reproduce/false_premise_control_report.py)는 다른 이미지 32개를 각각 사용한 AUROC의 평균, 두 추가 표현의 성능, 백본별 추가 추론 시간 중앙값 및 90백분위수를 `controls/report.md`와 `controls/report.json`에 쓴다. 이 추가 분석을 보고 주 평가의 방법이나 설정을 고르지 않는다.

## 9175 시간 제한 평가

[축소 실행기](scripts/reproduce/run_false_premise_hour.py)는 전체 실험의 고정 응답 점수를 보존하고 자연 생성만 줄였다. [진행 상태](results/false_premise_hour_9175/status.json)와 [실행 로그](results/false_premise_hour_9175/all_in_one.log)를 분리했다. 축소 평가는 완료됐고 전체 자연 생성은 저장된 지점에서 재개했다.

| 평가 | POPE | Objects365 | 기존 MSCOCO | 신규 MSCOCO | 합계 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 고정 응답 | 348 | 1,242 | 1,248 | 1,000 | 3,838 |
| 자연 생성 | 200 | 242 | 248 | 256 | 946 |

자연 생성은 검증 표본을 제외한 기존 9173 테스트 이미지 전체와 미리 무작위로 고정한 신규 MSCOCO 목록의 첫 256장을 사용한다. 세 백본에 같은 이미지, 객체, 여섯 문구를 쓴다. Qwen 응답은 전체 실행에서 완료한 부분을 재사용한다. LLaVA와 OneVision은 각각 신규 응답 3,072건을 생성한다. 응답에 채점 가능한 대상 언급이 없으면 누락률에 반영한다.

[집계 코드](scripts/reproduce/false_premise_hour_report.py)는 [고정 응답 전체](results/false_premise_hour_9175/fixed_report.md)와 축소한 자연 생성을 결합해 [통합 보고서](results/false_premise_hour_9175/final_report.md)를 작성한다. 각 평가 방식에서 신규와 기존 표본을 구분한다. 두 평가 방식은 이미지 수와 구성이 달라 직접적인 대응 비교에 사용하지 않는다.

## 최종 검증 실험 9175

[실행기](scripts/reproduce/run_false_premise_final.py)가 물리 GPU 3번에서 세 백본의 고정 응답과 자연 생성을 차례로 평가한다. [현재 상태](results/false_premise_final_9175/status.json)와 [로그](results/false_premise_final_9175/all_in_one.log)에서 진행 상황을 확인한다. 기존 실험 폴더는 읽기만 한다.

- [평가 표본](scripts/reproduce/false_premise_final_manifest.py)은 재현 9173의 세 데이터셋 검증 이미지와 false-premise 검증 이미지를 파일명 기준으로 모두 제외한다. 기존 표본은 POPE 348장, MSCOCO 1,248장, Objects365 1,242장이다. 별도로 이전 기록에서 확인한 COCO 이미지 14,828장과 겹치지 않는 MSCOCO 1,000장을 선정했다. 두 집단을 분리해 보고한다.
- [채점](scripts/reproduce/false_premise_final_scores.py)에는 기존 여섯 문구 모두에서 고정된 설정을 쓴다. V1은 원래 유사도에 일반 지시문의 신뢰도 항 두 개를 적용한다. V2는 원래 LSS와 일반 지시문의 CAFe를 곱한다. 일반 지시문을 추가 처리하는 비용이 든다. [자연 생성](scripts/reproduce/false_premise_final_natural.py)에서는 응답의 실제 대상 토큰으로 계산하며, 채점할 수 없는 사례도 집계에 남긴다.
- [집계](scripts/reproduce/false_premise_final_report.py)는 각 방법의 평균·최저 AUROC, 중립 문구의 변화, AUPR, 채점률을 기록한다. 작업별 완료 후 `partial_report.md`를 갱신하고 전체 완료 시 이미지 단위 부트스트랩 2,000회를 포함한 `final_report.md`와 `final_report.json`을 같은 폴더에 쓴다.

일반 지시문을 평가할 때 답변 뒤쪽의 길이가 달라지지 않도록 한 토큰만 붙이고 지시문 위치의 확률만 읽는다. 이전 분석에서는 긍정문 전체를 붙였다. [Qwen 수치 점검](results/false_premise_final_9175/qwen_generic_audit.json)에서 길이를 유지한 채 뒤쪽 토큰의 내용만 바꾸면 20건 모두 같았지만 길이를 바꾸면 확률값이 달라졌다. 9175에서는 모든 문구와 백본에 같은 규칙을 쓴다.

실행이 중단되면 VL 디렉터리에서 아래 명령으로 저장된 행부터 이어서 진행한다. 실행 중에는 중복 실행이 차단된다.

```bash
nohup /home/siyoon/miniconda3/envs/VL/bin/python -B -u scripts/reproduce/run_false_premise_final.py >> results/false_premise_final_9175/all_in_one.log 2>&1 < /dev/null &
```

## 확대 실험 실행 정보

물리 GPU 3번에서 [확대 실험](scripts/reproduce/run_false_premise_scale.py)의 9개 작업과 이미지 단위 부트스트랩 2,000회를 모두 완료했다. [실행 기록](results/false_premise_scale_9174/all_in_one.log)과 [최종 상태](results/false_premise_scale_9174/status.json)에 완료 시각과 행 수가 남아 있다.

- [핵심 결과와 해석](results/false_premise_scale_9174/fp2_findings.md)과 [발표용 그림 4장](results/false_premise_scale_9174/presentation/fp2_evidence.pdf)을 정리했다. 조건형에서 FP2로 바꾸면 9개 조합 모두에서 InsLen AUROC가 하락했다. 평균 하락폭은 자연 생성 19.48%p, 고정 응답 17.61%p다.
- [전체 분석](results/false_premise_scale_9174/analysis.md)에 문구별 AUROC, AUPR, 채점률과 대응 비교를 기록했다. 원래 제안서의 조건형과 Where 비교는 고정 응답에서 9개 중 6개에서 InsLen AUROC가 낮아졌다.
- [신뢰도 교체 분석](scripts/reproduce/false_premise_fp2_diagnostics.py)에서 조건형의 신뢰도 항 두 개를 이식하자 FP2 AUROC가 57.53에서 75.05로 회복됐다. 일반 질문의 신뢰도를 이용한 방법은 추가 추론이 필요한 사후 분석이다.

기존 실행이 중단된 경우 VL 디렉터리에서 같은 명령으로 재개할 수 있다. 기존 실행과 중복되면 잠금으로 차단된다.

```bash
nohup /home/siyoon/miniconda3/envs/VL/bin/python -u scripts/reproduce/run_false_premise_scale.py >> results/false_premise_scale_9174/all_in_one.log 2>&1 < /dev/null &
```

## 1. 표본을 늘려 기존 경향부터 검증

- [x] LLaVA-1.5 자연 생성 기록에서 기존 검증 64장과 테스트 250장을 데이터셋별로 제외했다. 남은 이미지마다 실제 존재하는 객체와 없는 객체를 한 개씩 골라 여섯 가지 문구를 비교했다. 중간발표 때 사용한 기록을 재분석했으므로 별도의 신규 검증으로 집계하지 않는다.
- [x] [추가 표본](results/false_premise_scale_9174/manifest.json)으로 POPE 186장, MSCOCO 1,000장, Objects365 1,000장을 고정했다. 기존 9173 검증·테스트 이미지는 모두 제외했다. MSCOCO에서는 POPE 전체와 기존 캡션 재현·보정 표본 및 시드 0–2의 캡션 이미지도 제외했다. 기존 검증 64장은 각 데이터셋의 검증에만 재사용한다.
- [x] 세 백본에서 기존 다섯 가지 teacher forcing 조건을 유지하고, POPE와 MSCOCO의 결과를 먼저 비교한다. 새로 포함한 Objects365의 결과를 별도로 확인한다.
- [x] 세 백본의 자연 생성에서도 조건형, Where, Find only, FP2를 같은 추가 이미지에서 비교한다. LLaVA는 같은 이미지·객체·문구에 해당하는 저장 결과를 재사용한다. 각 문구에서 대상 객체가 언급되어 채점 가능한 비율을 양성·음성별로 병기한다.

기존 [표본과 설정](results/false_premise_9173/manifest.json)을 보존한다. 추가 표본의 이미지와 객체를 추론 전에 고정하고 모든 백본 및 탐지기에 공유한다. 추가 표본 단독 결과를 먼저 보고, 합산 결과를 별도로 계산한다. GPU 추론은 물리 GPU 3만 사용한다.

### 첫 번째 점검 결과

LLaVA-1.5 자연 생성에서 조건형 대비 FP2의 AUROC 변화량이다. 단위는 %p이고 대괄호는 이미지 단위 2,000회 대응 부트스트랩 95% 신뢰구간이다.

| 데이터셋 | 기존 250장 InsLen | 추가 이미지 | 추가 InsLen | 추가 GLSIM | 추가 SVAR | 추가 LSS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| POPE | −9.88 | 186 | −10.52 [−16.33, −4.89] | −10.90 | −12.52 | −0.08 |
| Objects365 | −22.43 | 4,686 | −21.77 [−22.91, −20.66] | −1.11 | −5.93 | +0.24 |

두 데이터셋에서 InsLen 하락이 유지됐다. 비교 탐지기보다 더 큰 하락은 Objects365에서 뚜렷했다. 같은 추가 표본에서 조건형 대비 Where의 InsLen 변화는 POPE +4.50, Objects365 −0.53이었다. [재집계 코드](results/false_premise_9173/scale_check.py)와 [세부 결과](results/false_premise_9173/scale_check.json)는 로컬 실험 폴더에 있다.

## 2. FP2를 고정 응답으로 검증

- [x] 같은 이미지·객체·응답 토큰으로 조건형, Where, Find only, FP2를 비교한다. 세 백본에서 검증하며 Objects365도 포함한다. 기존 다섯 조건에 FP2와 Find only는 포함되지 않았다.
- [x] [대조 문구](scripts/reproduce/false_premise_extra_teacher.py)를 고정했다. Where와 단어 수를 맞춘 Please find, FP2의 두 번째 객체명을 대명사로 대체한 문구, 여기에 located를 붙인 문구를 추가했다.
- [x] 새 문구에서도 재현되는지 확인한다. 단어 수와 토큰 수가 다를 수 있어 실제 토큰 수가 일치하는 하위 집단도 함께 점검한다.
- [x] LSS, CAFe, CCS, instruction confidence를 함께 보고 어느 성분에서 변화가 커지는지 확인한다.

## 공통 평가 기준

AUROC를 우선하고 AUPR을 함께 기록한다. 제안서의 ΔG는 조건형에서 전제형으로 바꿀 때 InsLen과 LSS의 AUROC 차이가 얼마나 달라지는지 나타낸다. ΔG와 탐지기별 부호 있는 변화를 먼저 보고, 절대 변화폭과 동일 유형 내 바꿔 쓰기 비교는 별도로 제시한다. [기존 민감도 분석](results/false_premise_9173/prompt_sensitivity.md)에서 관찰한 방법 간 차이는 같은 이미지를 함께 재표집해 신뢰구간을 계산한다. 이미지 수를 늘려도 검증한 문구의 종류는 늘어나지 않는다.
