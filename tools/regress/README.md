# 회귀 검수 세트 (tools/regress)

예전 작업에서 고친 문제 프레임을 새 코드로 다시 렌더해서, 사용자가 승인한 결과와 비교합니다. 새 프로젝트를 위해 고친 코드가 예전 프로젝트의 문제를 다시 만들지 않게 막는 장치입니다.

## 구성

| 파일 | 내용 |
|---|---|
| `cases.json` | 케이스 목록. 프로젝트, 컷, 프레임 범위, 고친 문제, 엔진 상수(consts), 인물별 값(vals), 고친 자리(spots) |
| `rg.py` | PC에서 실행: 입력 고정(snap), 렌더(run), 비교(compare), 승인(approve), 통과 기록(gate) |
| `pack.py` | 커밋된 코드를 PC용 zip으로 (`dist/regress/<tree>.zip`) |
| `gate.py` | 릴리스 워크플로: 이 `contour/` 코드로 세트를 통과한 기록(`passed.json`)이 없으면 릴리스 중단 |
| `passed.json` | PC의 통과 기록 (`Y:\DIAP_TEST\PC\DIAP_Test\regress\passed\<tree>.json`)을 옮겨 적은 것 |

PC 폴더(12/23부터 NAS, C 드라이브에는 아무것도 만들지 않음): `Y:\DIAP_TEST\PC\DIAP_Test\regress` (`snap` 고정 입력, `code` 코드 zip, `runs` 실행 결과, `baseline` 승인된 결과, `approvals.json` 승인 기록).

## 판정

| 판정 | 뜻 |
|---|---|
| 동일 | 모든 프레임에서 승인 결과와 1레벨(8비트) 넘게 다른 픽셀이 없음 |
| 회귀 | 보정이 빠지거나 약해짐, 보정 세기가 프레임마다 튐, 한 프레임만 크게 다름, 얼굴 밖으로 바뀐 넓이가 늘어남. **릴리스 중단** |
| 변화 | 위에 해당하지 않는 변화. 시트(원본, 승인, 새 결과, 차이 x8)를 보고 승인해야 통과 |
| 입력 바뀜 | 고정한 원본이 승인 때와 다름. 엔진 문제가 아님 |

기준은 자동으로 바뀌지 않습니다. 사용자가 시트를 보고 승인한 결과만 `approve`로 새 기준이 됩니다.

## 순서

1. `python tools/regress/pack.py` → zip을 PC `Y:\DIAP_TEST\PC\DIAP_Test\regress\code\`로
2. PC: `rg.py run <tree> <이름>` → `rg.py compare <이름>` → `runs\<이름>\report.html`
3. 회귀 0, 변화는 시트 확인 후 `rg.py approve <이름> [케이스...]`
4. `rg.py gate <이름>` → `passed\<tree>.json`을 `passed.json`에 추가해서 커밋
5. 릴리스

긴급 수정은 세트를 돌릴지 매번 사용자에게 묻습니다. 돌리지 않기로 하면 커밋 메시지에 `[regress-skip]`을 넣고 릴리스 노트에 적습니다.

## 케이스 추가

오류를 고칠 때마다 그 프레임을 `cases.json`에 넣습니다 (같은 커밋에서). 프로젝트 상수(`CONTOUR_ENGINE_CONST`)나 메모리에서만 넣은 렌더 값이 있었다면 `consts`, `vals`에 그대로 적습니다. 그다음 `rg.py snap`으로 입력을 고정합니다.

부위 레이어(`PART_MASKS`, `track.partlayer`)를 프로젝트 폴더 밖에 둔 작업은 `projects`의 그 프로젝트에 `"parts": "<레이어 폴더>"`를 적습니다. `snap`이 컷별 레이어를 `snap\<프로젝트>\parts\`로 고정하고, 실행은 거기서 읽습니다 (`DIAP_PARTS_DIR`). 프로젝트에 저장된 상수(프로젝트, 컷)는 스냅샷의 프로젝트 파일에 그대로 들어 있으므로 `consts`에 다시 적지 않습니다.

## 잡티 유지 (spotkeep, 12/07)

`spotkeep.py run CODE RUN` + `spotkeep.py measure RUN` 을 rg.py `compare RUN` 전에 돌리면 report에 "잡티 유지" 표가 붙습니다
(세트별 유지 비율, 풀림 프레임, 놓친 잡티를 baseline/keep.json 과 비교). 유지 비율이 5%p 넘게 떨어지거나 풀림이 3프레임 넘게 늘거나
놓친 잡티가 늘면 회귀로 gate에서 막힙니다. 기준 정하기: `rg.py keep_approve RUN`.
