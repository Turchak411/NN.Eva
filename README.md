# NN.Eva

Нейронные сети для .NET без нативных зависимостей. Сейчас идёт разработка версии 2.0 ([план](https://github.com/Turchak411/NN.Eva/blob/master/docs/GENERATIVE_PLAN.md)): новое ядро пишется в пакете NN.Eva. API 1.x — полносвязная сеть, обучение на датасетах из файлов, сохранение памяти сети в файл или MySQL — перенесён в пакет NN.Eva.Legacy. Пакет NN.Eva.RL добавляет агента обучения с подкреплением на сети 1.x.

## Пакеты и платформы

| Пакет | Что внутри |
|---|---|
| NN.Eva | Ядро 2.0. В разработке: пока есть только тензоры (`Shape`, `Tensor`), генератор случайных чисел (`RandomGenerator`), параметры слоёв (`Parameter`) с инициализацией (`Initializer`), интерфейс слоя (`ILayer`), полносвязный слой (`Dense`), функции активации (`Activation`), функции потерь (`ILoss`, `Loss`), оптимизаторы (`IOptimizer`, `Sgd`, `Adam`), граф и модель (`Graph`, `Node`, `Model`, `ModelBuilder`) и проверка градиентов (`GradientChecker`). В 1.x в этом пакете был API 1.x |
| NN.Eva.Legacy | API 1.x: сеть (`ServiceEvaNN`), алгоритмы обучения BProp, RProp, ParallelRProp и генетический алгоритм, сохранение памяти в файл и БД. Появился в 2.0, удаляется в 3.0 |
| NN.Eva.RL | Агент RL на сети 1.x (`ServiceEvaRL`), см. [docs/RL.md](https://github.com/Turchak411/NN.Eva/blob/master/docs/RL.md) |

Целевые платформы: `netstandard2.0` (.NET Framework, .NET Core, .NET 5+) и `net10.0`. Библиотека работает на Windows и Linux. Ядро NN.Eva зависит только от System.Memory, и только на `netstandard2.0`. Зависимости NN.Eva.Legacy: MySql.Data (сохранение в БД) и Microsoft.Extensions.Logging.Abstractions (логирование).

```sh
dotnet add package NN.Eva.Legacy --prerelease   # API 1.x в 2.0; ставит NN.Eva той же версии
dotnet add package NN.Eva.RL --prerelease       # агент RL; ставит NN.Eva.Legacy той же версии
```

Пакеты выпускаются вместе и зависят друг от друга ровно с той же версией, а не «этой или новее». NN.Eva.RL пользуется внутренним API NN.Eva.Legacy, а NN.Eva.Legacy будет импортировать память 1.x в модели NN.Eva.

Последний выпуск 1.x — 1.1.0: в нём API 1.x находится в пакете NN.Eva (`dotnet add package NN.Eva --version 1.1.0`).

### API 1.x в 2.0

Пространства имён не изменились (`NN.Eva`, `NN.Eva.Models`, `NN.Eva.Services` и другие), поэтому код на API 1.x собирается с 2.0, если заменить ссылку на пакет NN.Eva ссылкой на NN.Eva.Legacy. Ссылку на NN.Eva.RL менять не нужно: он сам ставит NN.Eva.Legacy. Сборка теперь называется `NN.Eva.Legacy.dll`, поэтому код, собранный под 1.x, нужно пересобрать. Члены, помеченные в 1.x `[Obsolete]` (предупреждение CS0618), к выпуску 2.0.0 удаляются. Что их заменяет, описано в [docs/MIGRATION.md](https://github.com/Turchak411/NN.Eva/blob/master/docs/MIGRATION.md).

Версии следуют [семантическому версионированию](https://semver.org/lang/ru/): исправления повышают третье число, новое API и пометки `[Obsolete]` — второе, удаление устаревшего API — первое (2.0). При упаковке публичное API сравнивается с базовой версией своей major-ветки — для 1.x это 1.1.0, для 2.x будет 2.0.0: удалённый или изменённый член ломает `dotnet pack`.

## Быстрый старт (API 1.x)

Датасеты — текстовые файлы: одна строка — один пример, числа через пробел в инвариантной культуре (`0.25 0.5`). Строки входного и выходного файлов идут в одном порядке.

```csharp
using NN.Eva;
using NN.Eva.Models;

var structure = new NetworkStructure
{
    InputVectorLength = 10,             // длина входного вектора
    NeuronsByLayers = new[] { 16, 1 }   // нейроны скрытых слоёв и выходного слоя
};

var service = new ServiceEvaNN();

// Папка памяти: сеть загружается из неё, если память уже есть, и сохраняется в неё после обучения.
// false - причина в логе
if (!service.CreateNetwork("Memory", structure))
{
    return;
}

var config = new TrainingConfiguration
{
    InputDatasetFilename = "TrainingSets/inputSets.txt",
    OutputDatasetFilename = "TrainingSets/outputSets.txt",
    TrainingAlgorithmType = TrainingAlgorithmType.RProp,
    EndIteration = 300,
    ValidationSetSize = 10              // процент строк для проверки, они не участвуют в обучении
};

// Блокирует поток; для отмены - config.CancellationToken, для прогресса - config.Progress
service.Train(config, printLearnStatistic: true);

double[] answer = service.Handle(new double[10]);   // null - ошибка, причина в логе
```

Полный пример — прогноз временного ряда: [SimulationForecast.cs](https://github.com/Turchak411/NN.Eva/blob/master/NN.Eva.Test/SimulationExamples/SimulationForecast.cs). Пример агента RL, который учится играть в упрощённый блэкджек: [SimulationBlackJack.cs](https://github.com/Turchak411/NN.Eva/blob/master/NN.Eva.Test/SimulationExamples/SimulationBlackJack.cs).

## Логирование

По умолчанию сообщения пишутся в консоль, а ошибки, предупреждения и результаты обучения — ещё и в папку `.logs` текущей папки. Чтобы получать их в логгере приложения, задайте его один раз при запуске:

```csharp
NN.Eva.Services.Logger.Target = loggerFactory.CreateLogger("NN.Eva");
```

## Сборка, тесты и примеры

Нужен .NET SDK 10.

```sh
dotnet build NN.Eva.sln
dotnet test NN.Eva.NUnitTest   # тесты API 1.x
dotnet test NN.Eva.Tests       # тесты ядра 2.0
dotnet test NN.Eva.Tests -f net10.0 -p:CoreTargetFramework=netstandard2.0   # они же со сборкой ядра для netstandard2.0

dotnet run --project NN.Eva.Test -- nn   # прогноз ряда (по умолчанию)
dotnet run --project NN.Eva.Test -- rl   # агент RL
```

Примеры не ждут нажатия клавиши и возвращают код 0 при успехе, поэтому запускаются и в CI. Тесты ядра запускаются на .NET 10, но ядро собирается и для `netstandard2.0`, где часть кода другая (например, нет `MathF`). Поэтому тесты ядра запускаются дважды: со сборкой ядра для `net10.0` и для `netstandard2.0`. Оба запуска идут на среде .NET 10: второй проверяет код сборки для `netstandard2.0`, но не её работу на .NET Framework или Unity. На Windows `dotnet test NN.Eva.Tests` запускает тесты ещё и на .NET Framework 4.8 со сборкой ядра для `netstandard2.0`. Сборку, тесты и оба примера на Windows и Linux проверяет [workflow CI](https://github.com/Turchak411/NN.Eva/blob/master/.github/workflows/ci.yml).

Предупреждения компилятора и анализаторов .NET — ошибки сборки (`TreatWarningsAsErrors`), поэтому новые не накапливаются. Правила, отключённые для 1.x, перечислены с причинами в [.editorconfig](https://github.com/Turchak411/NN.Eva/blob/master/.editorconfig). Ошибкой станет и уязвимость, найденная в зависимостях (`NuGetAuditMode`).

Пакеты собирает `dotnet pack` (при сборке они больше не создаются):

```sh
dotnet pack NN.Eva.sln -c Release -o artifacts   # NN.Eva, NN.Eva.Legacy и NN.Eva.RL, с .snupkg
```

Версия задаётся в [Directory.Build.props](https://github.com/Turchak411/NN.Eva/blob/master/Directory.Build.props), общей для всех пакетов. Пакеты для nuget.org собирает CI по тегу `version-X.Y.Z`, а загружаются они вручную — порядок выпуска описан в [docs/RELEASING.md](https://github.com/Turchak411/NN.Eva/blob/master/docs/RELEASING.md). В пакеты входят README, XML-документация для IntelliSense, символы и SourceLink — отладчик открывает исходники библиотеки с GitHub.

## Документация

- [docs/MIGRATION.md](https://github.com/Turchak411/NN.Eva/blob/master/docs/MIGRATION.md) — что изменилось в 1.x и как подготовиться к 2.0;
- [docs/RL.md](https://github.com/Turchak411/NN.Eva/blob/master/docs/RL.md) — как устроен агент RL и чему он может научиться;
- [docs/database/schema.sql](https://github.com/Turchak411/NN.Eva/blob/master/docs/database/schema.sql) — схема БД для сохранения памяти;
- [docs/CODE_REVIEW.md](https://github.com/Turchak411/NN.Eva/blob/master/docs/CODE_REVIEW.md) — ревью кода и статус исправлений;
- [docs/IMPROVEMENTS.md](https://github.com/Turchak411/NN.Eva/blob/master/docs/IMPROVEMENTS.md) — план версии 2.0;
- [docs/GENERATIVE_PLAN.md](https://github.com/Turchak411/NN.Eva/blob/master/docs/GENERATIVE_PLAN.md) — путь от 1.1.0 к генеративным моделям по пунктам, с зависимостями и статусом;
- [docs/RELEASING.md](https://github.com/Turchak411/NN.Eva/blob/master/docs/RELEASING.md) — ветки, версии и порядок выпуска пакетов;
- [CHANGELOG.md](https://github.com/Turchak411/NN.Eva/blob/master/CHANGELOG.md) — история изменений.

## Лицензия

[MIT](https://github.com/Turchak411/NN.Eva/blob/master/LICENSE)
