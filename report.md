# Observability report

## Что изменено

### 1. Убраны дубли LLM spans

Ручной wrapper `TracedChatOllama` больше не включается неявно для отдельных ролей. Теперь он активируется только через явный флаг:

```env
ORCHESTRATOR_MANUAL_LLM_SPANS=true
```

По умолчанию проект полагается на OpenInference/LangChain auto-instrumentation, чтобы не получать дублирующиеся spans вокруг одного и того же LLM-вызова.

Также исправлена ошибка в фабрике LLM: `num_predict` теперь берется из `LLM_NUM_PREDICT`, а не из `LLM_TOP_P`.

### 2. Добавлены полезные атрибуты в spans

В spans графа и узлов добавлены диагностические атрибуты:

- `workshop.thread_id`
- `workshop.model`
- `workshop.stream`
- `workshop.recursion_limit`
- `workshop.messages.in_count`
- `workshop.messages.out_count`
- `workshop.response.length`
- `workshop.branch_path`
- `graph.node.name`
- `llm.temperature`
- `llm.num_ctx`
- `llm.top_p`
- `llm.top_k`
- `llm.num_predict`

Это должно упростить поиск медленных или проблемных запросов в Phoenix.

### 3. Улучшен tracing для streaming

Для SSE-ответов добавлен отдельный span `stream.sse`.

Он фиксирует:

- старт стрима через event `stream.started`;
- первый токен через event `stream.first_token`;
- время до первого токена в `stream.first_token_ms`;
- завершение стрима через event `stream.completed`;
- общее время стрима в `stream.total_ms`;
- ошибки через `record_exception` и статус `ERROR`.

Раньше часть ошибок в streaming могла молча проглатываться. Теперь они попадут в traces и логи.

### 4. Нормализованы error spans

Добавлен единый helper `record_span_error`, который одинаково помечает span ошибочным:

- вызывает `record_exception`;
- выставляет `StatusCode.ERROR`;
- добавляет `error.type`;
- добавляет `error.message`.

Helper подключен на основных границах выполнения:

- HTTP middleware;
- non-stream chat completion;
- stream response setup;
- graph execution / graph stream;
- graph node execution;
- manual LLM spans;
- performance tracking context managers.

Теперь ошибки видны в Phoenix не только как упавшие операции, но и как полноценные error spans с типом и сообщением исключения.

## Измененные файлы

- `src/main.py`
- `src/api/services/chat_completion_service.py`
- `src/api/services/stream_service.py`
- `src/infrastructure/llm/factory.py`
- `src/infrastructure/observability/tracing.py`
- `src/infrastructure/observability/performance_metrics.py`
- `src/graph/workflow.py`
- `src/graph/nodes/base_node.py`
- `src/graph/nodes/god_node.py`
- `src/api/services/streaming.py`
- `report.md`
