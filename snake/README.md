# Battlesnake на Go

Один сервер для Constrictor, Royale, Standard и Duels на Battlesnake Arena. Исходная проверенная версия зафиксирована на [69c1080](https://github.com/AMaftuna/LLM/tree/69c1080ca3509cbf5bf982161c6a2ad417798e19/snake). Сборка требует Go 1.24 или новее и использует стандартную библиотеку.

## Локальный запуск

Из директории `snake/` в ветке `battlesnake-v3`.

```bash
GOMAXPROCS=1 go test -p 1 ./...
GOMAXPROCS=1 go build -o snake-v3 .
PORT=8001 GOMAXPROCS=1 VERBOSE=1 ./snake-v3
```

Сервер принимает Battlesnake API и возвращает ход через `POST /move`. `VERBOSE=1` пишет режим, число активных запросов, завершённую глубину и время поиска. При тайм-ауте игры 500 мс одиночный запрос получает до 175 мс поиска и 64 000 узлов. При появлении 2 или 4 активных запросов новый запрос получает до 117 или 70 мс соответственно. Можно уменьшить бюджет через `SEARCH_MS`. Точка входа устанавливает `GOMAXPROCS=1`.

```bash
docker build -t battlesnake-v3 .
docker run --rm --cpus=1 -p 127.0.0.1:8001:8000 battlesnake-v3
```

## Стратегии

- **Constrictor.** Общий поиск моделирует рост и одновременные ходы. Оценка учитывает контролируемую территорию, доступную компоненту, узкие проходы и чётность графа. В изолированной области ограниченный DFS ищет длинный простой путь. Поиск по всем ближайшим ответам снижает риск преждевременно отрезать свою область.
- **Royale.** Стратегия учитывает известные hazards и здоровье, освобождение тел и стоимость пути до еды. По текущему прямоугольнику и периоду сжатия оценивает возможные направления следующего сжатия. При низком здоровье дороже оценивается маршрут в hazards, а еда в опасной клетке восстанавливает здоровье по правилам Arena.
- **Standard.** Совместный переход рассчитывает ходы и столкновения всех четырёх участников. На первом слое перебираются возможные ответы. Глубже ширина поиска сокращается по оценке правдоподобия, а выбор учитывает плохой сценарий, типичный ответ, жизнь и место.
- **Duels.** Проверенная стратегия maximin с alpha-beta, iterative deepening и таблицей транспозиций остаётся основной. Экспериментальная сортировка ответов соперника и отдельные веса доступны через симулятор.

Режим определяется по ruleset, карте, явным метаданным и составу в начале матча. Идентификатор игры сохраняет различие Standard и Duels после выбывания игроков. Если сервер впервые видит позднюю позицию без явного режима, для стандартной карты выбирается Standard. [Правила Arena](https://github.com/BattlesnakeOfficial/arena/tree/main/rules/src)

## Эксперименты

В [отчёте](V3_EVALUATION.md) приведены анализ 200 реальных поражений, сравнение по режимам, тесты задержки и ограничения данных. [strategy-params.json](strategy-params.json) фиксирует итоговые параметры, а [tuned.json](tuned.json) хранит веса baseline.

```bash
./snake-v3 arena -mode constrictor -seed 83000 -seeds 25 -nodes 1400
./snake-v3 arena -mode constrictor -seed 73100 -seeds 10 -nodes 900 -no-dfs
./snake-v3 arena -mode royale -seed 94000 -seeds 1 -nodes 64000 -wall 175ms -head-to-head
./snake-v3 arena -mode constrictor -seed 41000 -seeds 3 -nodes 500 -climb 5 -restarts 2 \
  -weights '[1.15,0.67,0,0,0,0.85,0.48]'
./snake-v3 arena -mode standard -seed 97000 -samples 24 -load 4
./snake-v3 arena -mode standard -seed 97000 -samples 24 -load 4 -baseline-load
```

Hill Climbing меняет от одного до трёх весов логнормальными множителями и оценивает кандидата на одинаковых seed. Скаляром служит удвоенная доля побед минус среднее место. Ширина мутации увеличивается после принятия и уменьшается после отклонения. Независимые старты, отдельные validation seed и финальные test seed снижают риск переобучения. Для каждой позиции участники проходят все стартовые места. Интенсивность поиска в тесте с бюджетом по времени зависит от машины и фоновой нагрузки.

## Render после разрешения владельца

1. В существующем сервисе зафиксировать ID текущего успешного deploy и его SHA. Сверить привязанную ветку и убедиться, что автоматические обновления отключены.
2. Опубликовать только проверенную ветку. Выбрать её точный SHA в **Manual Deploy → Deploy a specific commit** текущего сервиса. В Arena сохраняются текущие URL и регистрация змейки.
3. Проверить метаданные `GET /`, первые игры и задержки. При проблеме на странице **Deploys** выбрать **Rollback** у сохранённого успешного deploy. [Deploy на Render](https://render.com/docs/deploys) · [Rollback на Render](https://render.com/docs/rollbacks)

Эквивалентные команды для владельца после явного разрешения. `RENDER_SERVICE_ID`, `RENDER_API_TOKEN` и `RENDER_GOOD_DEPLOY_ID` передаются через окружение.

```bash
set -e
candidate_commit=$(git rev-parse battlesnake-v3)
curl --fail-with-body --request PATCH \
  --header "Authorization: Bearer ${RENDER_API_TOKEN:?}" \
  --json '{"autoDeployTrigger":"off"}' \
  "https://api.render.com/v1/services/${RENDER_SERVICE_ID:?}"

git push origin battlesnake-v3:refs/heads/battlesnake-v3
curl --fail-with-body --request POST \
  --header "Authorization: Bearer ${RENDER_API_TOKEN:?}" \
  --json "{\"commitId\":\"$candidate_commit\"}" \
  "https://api.render.com/v1/services/${RENDER_SERVICE_ID:?}/deploys"
```

Команда отката на заранее сохранённый deploy.

```bash
curl --fail-with-body --request POST \
  --header "Authorization: Bearer ${RENDER_API_TOKEN:?}" \
  --json "{\"deployId\":\"${RENDER_GOOD_DEPLOY_ID:?}\"}" \
  "https://api.render.com/v1/services/${RENDER_SERVICE_ID:?}/rollback"
```

[Настройки автозапуска](https://api-docs.render.com/reference/update-service) · [Запуск deploy](https://api-docs.render.com/reference/create-deploy) · [Откат deploy](https://api-docs.render.com/reference/rollback-deploy)
