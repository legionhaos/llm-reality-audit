# llm-reality-audit

Переиспользуемый агентский навык (`SKILL.md`) и CLI-инструмент на Python 3.11+ для проверки подлинности, честности и качества любых LLM API и сторонних прокси-релеев (OpenAI, Anthropic, Gemini, DeepSeek, локальные шлюзы).

Выявляет подмену модели на более слабую (включая скрытый роутинг на DeepSeek/Qwen под видом GPT/Claude), гибридный роутинг по длине запроса, тихую обрезку контекста, фейковый reasoning / `encrypted_content`, подмешанные системные промпты и сломанный `tool_calls`.

---

## Возможности

### Поддерживаемые протоколы (`scripts/adapters/`)
- **`openai_chat`** (`/v1/chat/completions`) — SSE-стриминг (`TTFT`, `tokens/sec`), `reasoning_effort`, детект `reasoning_content`, авто-совместимость `max_completion_tokens` / `temperature` / `stream_options`.
- **`openai_responses`** (`/v1/responses`) — `reasoning.effort`, `include: ["reasoning.encrypted_content"]`, `previous_response_id`, stateless-реплей `encrypted_content`, отлов ошибок внутри SSE `response.failed`, фильтрация фейковых keepalive-чанков (`sub2api_placeholder`).
- **`anthropic`** (`/v1/messages`) — `thinking.budget_tokens`, `tool_use` / `tool_result`, `cache_read_input_tokens`.
- **`gemini`** (`/v1beta/models/{model}:generateContent` и `:streamGenerateContent?alt=sse`) — `thinkingConfig`, санитизация JSON Schema под ограничения Gemini, `thoughtsTokenCount`.
- **`--protocol auto`** — автоопределение рабочего протокола с минимальным расходом токенов.

### Модули проверок (`scripts/suites/`)
| Модуль | Что проверяет | Ключевые красные флаги |
| :--- | :--- | :--- |
| `forensics` | Сверка `response.model`, инфляция `input_tokens` / `cached_tokens` / `instructions`, реакция на `reasoning.effort` / `thinking.budget_tokens`, стабильность под параллельной нагрузкой | `hidden_system_prompt`, `effort_ignored`, `suspected_fallback` |
| `fingerprint` | PRC-цензурные пробы (нейтральные исторические темы), гибридный роутинг на ~22k токенах, RU/EN/TT мультиязычность и утечка CJK, tamper-проба `encrypted_content` на `/v1/responses` | `suspected_deepseek_spoof`, `hybrid_routing_detected`, `cjk_leakage`, `fake_encrypted_reasoning` |
| `tools` | Строгая JSON Schema, параллельные вызовы (3 одновременно), multi-turn восстановление после ошибки инструмента, конфликт с навязанным промптом прокси | `tool_calls_broken`, `hidden_system_prompt` |
| `coding` | 6 алгоритмических и security-задач (DP, RFC-4180 CSV, thread-safe LRU+TTL, sandbox path resolver, Kahn topo-sort + cycle, SemVer 2.0) со скрытыми `pytest`-тестами в песочнице | — (оценка реализации) |
| `reasoning` | Логика с ограничениями, пошаговый шифр, комбинаторика/модульная арифметика, строгий raw JSON с инвариантами | — (оценка точности и формата) |
| `context` | Needle-in-a-Haystack от `16k` до `128k` (начало 5%, середина 50%, конец 93%) + сверка `usage.input_tokens` | `context_truncated` |

---

## Установка

Требуется Python 3.11+ и [`uv`](https://docs.astral.sh/uv/).

### Как standalone CLI
```bash
git clone https://github.com/legionhaos/llm-reality-audit.git
cd llm-reality-audit
uv sync
```

### Как агентский навык (Antigravity / Codex / Claude)
Положите репозиторий в директорию навыков:
- Глобально (Linux/macOS): `~/.gemini/config/skills/llm-reality-audit`
- Глобально (Windows): `%USERPROFILE%\.gemini\config\skills\llm-reality-audit`
- Или в конкретный проект: `.agents/skills/llm-reality-audit`

---

## Быстрый старт

Скопируйте `.env.example` в `.env` при необходимости или передавайте параметры флагами.

### 1. Stage 1 — экономная проверка (по умолчанию `--budget-safe`)
Запускает только `forensics` + `fingerprint` + `tools`, не сжигая баланс на длинном контексте:

```bash
# Linux / macOS
uv run python scripts/audit.py \
  --base-url "https://proxy.example.com/v1" \
  --api-key "$API_KEY" \
  --model "gpt-5" \
  --protocol auto \
  --profile codex
```

```powershell
# Windows (PowerShell)
uv run python scripts/audit.py `
  --base-url "https://proxy.example.com/v1" `
  --api-key "$env:API_KEY" `
  --model "gpt-5" `
  --protocol auto `
  --profile codex
```

### 2. Stage 2 — полный аудит с проверкой длинного контекста
```bash
uv run python scripts/audit.py \
  --base-url "https://proxy.example.com/v1" \
  --api-key "$API_KEY" \
  --model "gpt-5" \
  --full \
  --max-context 128000
```

### Полезные флаги
- `-H "Key: Value"` — произвольный заголовок (флаг повторяемый, например `-H "User-Agent: codex_cli_rs/0.1.0"`).
- `--profile raw | codex | claude-code` — готовые наборы клиентских заголовков.
- `-s forensics -s tools` — запуск выбранных модулей.
- `--hybrid-tokens 24000` — размер контекста для теста на гибридный роутинг.
- `--output-dir ./results` — куда сохранять `raw.jsonl`, `report.md` и `report.json` (API-ключи в логах автоматически маскируются).

---

## Безопасность и песочница

- При запуске модуля `coding` сгенерированный моделью Python-код исполняется изолированно:
  - **Linux:** `bubblewrap` (`bwrap --unshare-all --new-session`) — без сети, без доступа к `$HOME` (Telegram `tdata`, `~/.ssh`, браузеры скрыты за пустым `tmpfs`).
  - **macOS:** нативный `sandbox-exec` (Seatbelt) — запрет сети `(deny network*)` и запрет чтения/записи домашнего каталога, кроме `.venv`, Python runtime и временной рабочей папки.
  - **Windows:** Win32 `JobObject` (лимит процессов, автозавершение дерева процессов) + очищенный `env` с подменой `USERPROFILE`, `APPDATA`, `LOCALAPPDATA`, `TEMP`, `TMP` на временную папку. Для жёсткой изоляции сети и ФС на Windows при проверке ненадёжных прокси лучше запускать через **WSL2** (там работает `bwrap`) или **Docker Desktop**.
- **Важно про сторонние прокси:** любой релей видит весь отправляемый ему контекст. Не передавайте неизвестным прокси закрытые ключи, `.env` и коммерческую тайну, а при подключении CLI-агентов (Codex / Claude Code) запускайте их в контейнере (Docker / OrbStack) или изолированном профиле (в Windows — Sandbox / WSL2 / отдельный пользователь) без доступа к `%APPDATA%\Telegram Desktop\tdata`, `~/Library` и `~/.ssh`.

---

## Тестирование

```bash
uv run pytest -v
```

См. также подробный разбор красных флагов в [`references/red_flags.md`](./references/red_flags.md).
