# Changelog

Формат — [Keep a Changelog](https://keepachangelog.com/ru/1.1.0/), версии — [SemVer](https://semver.org/lang/ru/). Публичный API 1.x не удаляется: устаревшее помечено `[Obsolete]` и будет удалено в 2.0. Что проверить при обновлении, описано в [docs/MIGRATION.md](docs/MIGRATION.md), подробности исправлений — в [docs/CODE_REVIEW.md](docs/CODE_REVIEW.md).

## [2.0.0] — не выпущена

### Изменено

- API 1.x перенесён из пакета NN.Eva в новый пакет NN.Eva.Legacy с теми же пространствами имён. Замените ссылку на NN.Eva ссылкой на NN.Eva.Legacy и пересоберите проект ([docs/MIGRATION.md](docs/MIGRATION.md)). NN.Eva.RL теперь зависит от NN.Eva.Legacy той же версии, а MySql.Data — зависимость NN.Eva.Legacy, а не NN.Eva.
- Пакет NN.Eva — ядро 2.0. Оно в разработке. На `netstandard2.0` ядро зависит от System.Memory (`Span<T>`), на `net10.0` внешних зависимостей нет.

### Добавлено

- Ядро 2.0: `Shape` — неизменяемая форма тензора, и `Tensor` — форма и непрерывные данные `float` с доступом через `Span<float>`. `Reshape` и `Slice` по первому измерению создают представления без копирования данных.
- `RandomGenerator` — генератор случайных чисел xoshiro256** с seed. Он даёт одинаковые числа на .NET и .NET Framework, x64 и x86: это проверяют тесты. В Unity это ещё не проверено. Методы: равномерные целые и `float`, нормальное распределение, заполнение `Span<float>`, перемешивание. Производные потоки (`DeriveSeed`, `Reset`) не выделяют память.

## [1.1.0] — 2026-12-10

### Безопасность

- Запросы к БД параметризованы, строка подключения собирается через `MySqlConnectionStringBuilder`; зависимости обновлены, точные версии убраны.

### Исправлено

- Обучение: гонка в ParallelRProp, пороги RProp, производные функций активации, трактовка смещения, статистика и метрика, зависания при неверных параметрах, генетический алгоритм (ошибка популяции не уменьшалась).
- Память: атомарное сохранение с резервной копией, однократная загрузка памяти и датасетов, проверка памяти и датасетов.
- Переносимость: пути через `Path.Combine`, числа в `InvariantCulture`, библиотека работает на Linux без WMI и System.Drawing.
- Агент RL: исследование больше не подменяет цели обучения, ошибки сообщаются вместо нулевых Q-значений, хвосты эпизода ограничены.
- Консольный пример работает без файлов, которых нет в репозитории, и не ждёт нажатия клавиши.
- Устаревший консольный `ServiceWeightsGenerator.GenerateMemory(dataPath)` при закрытом вводе бросает `InvalidOperationException`, а не `NullReferenceException`.
- Совместимость с 1.0.3.4: методы `NetworksTeacher` и `DatasetChecker`, удалённые в 1.0.3.5, восстановлены; `TrainNet(config, n, true)` снова означает то же, что в 1.0.3.4.

### Добавлено

- Отмена обучения (`TrainingConfiguration.CancellationToken`) и прогресс (`TrainingConfiguration.Progress`).
- Логирование через `ILogger` (`Logger.Target`).
- Воспроизводимость: seed разбиения датасета и генетического алгоритма (`ValidationSplitSeed`, `GeneticAlgorithmSettings.Seed`).
- Платформа `net10.0` рядом с `netstandard2.0`.
- Пакет NN.Eva.RL (зависит от той же версии NN.Eva). В пакетах — лицензия, README, XML-документация, символы и SourceLink; публичное API сверяется с опубликованной версией при `dotnet pack`.
- README, CHANGELOG, CI на Windows и Linux, `.editorconfig`, документация агента RL ([docs/RL.md](docs/RL.md)).
- Юнит-тесты на NUnit 4 с анализаторами и сбором покрытия.
- Качество сборки: предупреждения — ошибки, анализаторы .NET (набор recommended), анализ null в коде библиотеки (публичное API без аннотаций до 2.0), C# 14 для обеих платформ.

### Устарело

- Публичные классы, которые станут внутренними в 2.0 (`NetworksTeacher`, `DatasetChecker`, `RLManager` и другие), параметры `unsafeTrainingMode` и `ProcessPriorityClass`, глобальная папка памяти. Замены — в [docs/MIGRATION.md](docs/MIGRATION.md).

## [1.0.3.5]

Последняя версия до ревью кода; на nuget.org не публиковалась, последняя опубликованная — 1.0.3.4. Удалила и изменила часть публичных методов `NetworksTeacher` и `DatasetChecker` (см. [docs/MIGRATION.md, раздел 1](docs/MIGRATION.md#1-методы-изменённые-в-1035-и-networksteachertrainnet)).
