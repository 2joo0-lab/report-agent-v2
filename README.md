# Report Agent v2

Day30 Basic 실습 프로젝트. 기존 PostgreSQL 보고서 DB에서 기술 보고서의 근거를 검색하고, 현재 인덱싱 상태와 리비전을 조회하는 LangChain Agent를 FastAPI로 구현했다.

## 구현 흐름

1. FastAPI에 `GET /health`와 `POST /api/v1/agent/ask`를 연결했다. Pydantic으로 질문과 카테고리를 검증하고 공통 오류 형식을 적용했다.
2. 기존 `report_agent_lab`에 읽기 전용 트랜잭션으로 연결했다. 보고서 ID로 상태를 조회하고, 리비전·모델·차원·원문 해시가 일치하는 벡터로 검색 범위를 제한했다.
3. CUDA에서 multilingual E5로 질문을 정규화된 384차원 벡터로 변환했다. pgvector로 후보를 찾고 BGE Cross-Encoder로 동일 후보를 재정렬했다.
4. 상위 보고서 원문과 출처 ID를 RAG 문맥으로 만들었다. LangChain Runnable로 답변을 생성하고 본문 인용, 출처 목록, 실제 문맥을 대조했다.
5. `create_agent()`에 `rag_search`와 `lookup_status`를 등록했다. 모델이 호출할 도구를 선택하고, 서버가 도구 결과와 실행 기록을 검증해 최종 응답을 구성한다.

| 위치 | 역할 |
|---|---|
| [app/main.py](app/main.py), [app/api/agent.py](app/api/agent.py) | 서버 시작, 요청 검증, API 라우팅 |
| [app/core/runtime.py](app/core/runtime.py) | DB, RAG, Agent 구성 |
| [app/db/](app/db/) | 읽기 전용 연결, 조회, 벡터 검색, DB 스냅샷 |
| [app/rag/](app/rag/) | 임베딩, 검색, 재정렬, 문맥 구성과 답변 생성 |
| [app/agent.py](app/agent.py), [app/tools/](app/tools/) | 도구 등록과 호출, 복합 질문 처리 |
| [app/services/](app/services/) | 인용·도구 기록 검증, 호출 상한, 오류 응답 |
| [test/](test/), [tests/](tests/) | 단계별 실측 스크립트와 Basic pytest |

## 로컬 실행

기존 `report_agent_lab` DB와 CUDA가 동작하는 PyTorch 환경이 필요하다. 아래 PowerShell 명령은 CUDA PyTorch가 현재 Python에 설치되어 있음을 전제로 한다.

```powershell
python -m venv --system-site-packages .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

`.env`의 `DATABASE_URL`에 기존 DB 연결 문자열을, `OPENAI_API_KEY`와 `LLM_MODEL`에 실제 모델 설정을 입력한다. 보고서 ID는 [읽기 전용 SQL](common/sql/01_read_only_check.sql)로 확인한다. 모델 가중치는 처음 실행할 때 내려받거나 로컬 캐시에서 불러온다.

```powershell
.\.venv\Scripts\python.exe -m test.001_test
.\.venv\Scripts\python.exe -m test.004_test
.\.venv\Scripts\python.exe -m pytest tests -q
.\.venv\Scripts\python.exe -m app.main
```

서버 실행 후 [Swagger UI](http://127.0.0.1:8000/docs) 또는 [상태 확인](http://127.0.0.1:8000/health)을 연다. 복합 질문 예시는 “보고서 63의 핵심 내용과 인덱싱 상태를 함께 설명해 줘.”이다. 실제 모델에 질문하면 API 사용료가 발생할 수 있다. Postman 요청은 [컬렉션과 환경 파일](common/postman/)을 사용한다.

## 검증 결과

| 검증 | 실측 결과 |
|---|---|
| 환경과 DB | RTX 5080 Laptop GPU에서 `cuda:0` 연산 확인. pgvector 0.8.7, 카테고리 6종, 유효 벡터 181개 |
| 검색·재정렬 | E5 벡터 384차원 및 정규화 확인. Cross-Encoder가 동일한 후보 8개를 재정렬 |
| 실제 LLM과 HTTP | `TEST 013`~`015` 통과. 복합 질문은 HTTP 200과 `completed`를 반환했고 두 도구가 실행됨. 출처 `RPT-63`, DB 상태 `ready`, 리비전 1 확인 |
| 입력 오류와 근거 부족 | 컬렉션의 무료 요청 4개를 httpx로 검증. 잘못된 입력 3개는 422. 미존재 ID와 무관 질문은 실제 LLM에서 HTTP 200, `insufficient_evidence`, 출처 0개 반환 |
| 회귀·DB 보존 | Basic pytest 41개 통과. `TEST 016`에서 테이블 10개의 행 수와 SHA-256 해시가 시작 기준과 일치 |

Basic 수용 체크리스트 T-01~T-10은 통과로 기록했다. 무관 질문이 초기에 출력 검증에서 500으로 차단돼 RAG에 JSON 응답 형식을 적용한 후 다시 확인했다. 실패와 재실행 기록, DB 스냅샷은 로컬 `outputs/`에 두었다.
