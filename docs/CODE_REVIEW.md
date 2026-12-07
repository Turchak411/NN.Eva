# Код-ревью NN.Eva

**Дата:** 7 декабря 2026 · **Ветка:** `dev`, коммит `0572d75` · **Охват:** всё решение — `NN.Eva`, `NN.Eva.RL`, `NN.Eva.Test`, `NN.Eva.NUnitTest` (64 файла, ~6 тыс. строк).

Предложения по дальнейшему развитию вынесены в отдельный документ: [IMPROVEMENTS.md](IMPROVEMENTS.md).

## Содержание

1. [Резюме](#1-резюме)
2. [Как проводилось ревью](#2-как-проводилось-ревью)
3. [Ошибки в логике обучения и API](#3-ошибки-в-логике-обучения-и-api)
4. [Математика алгоритмов обучения](#4-математика-алгоритмов-обучения)
5. [Многопоточность](#5-многопоточность)
6. [Производительность и оптимизация](#6-производительность-и-оптимизация)
7. [Файлы памяти и датасеты](#7-файлы-памяти-и-датасеты)
8. [Работа с базой данных](#8-работа-с-базой-данных)
9. [Безопасность и зависимости](#9-безопасность-и-зависимости)
10. [Кроссплатформенность](#10-кроссплатформенность)
11. [Архитектура и дизайн API](#11-архитектура-и-дизайн-api)
12. [Обработка ошибок и логирование](#12-обработка-ошибок-и-логирование)
13. [Модуль RL](#13-модуль-rl)
14. [Тесты, сборка, публикация](#14-тесты-сборка-публикация)
15. [Стиль кода и мелкие замечания](#15-стиль-кода-и-мелкие-замечания)
16. [Порядок исправлений](#16-порядок-исправлений)
17. [Приложение А. Замеры и эксперименты](#приложение-а-замеры-и-эксперименты)

---

## 1. Резюме

NN.Eva — компактная библиотека многослойного перцептрона на чистом C#. В ней три алгоритма обучения (BProp, RProp и его параллельная версия, генетический алгоритм), экспериментальный RL-модуль и сохранение весов в файлы и MySQL. Код читается легко, у публичных методов есть XML-комментарии, перед обучением проверяются датасеты и файл памяти, недавно появилось разбиение на обучающую и валидационную выборки.

Ревью выявило проблемы, которые стоит закрыть до дальнейшего развития:

- **Работа с БД не функционирует.** Загрузка читает не ту таблицу, удаление не открывает соединение, а публичные методы при этом возвращают `true`. Все SQL-запросы собираются конкатенацией строк: через публичный параметр `networkStructureInfo` возможна SQL-инъекция.
- **ParallelRProp считает градиенты с гонкой данных.** В замере градиенты первых слоёв отличались от эталона на 3–5% по норме, отдельные компоненты — до 93%. После обучения этим алгоритмом сеть в памяти не обновляется.
- **В RProp пороги нейронов после первой смены знака градиента двигаются только в одну сторону** — ошибка в ветке обновления порогов, подтверждена экспериментом.
- **Последний коммит сломал статистику обучения:** с настройками по умолчанию печатается `NaN`, а метрика совпадения векторов делит на целевое значение.
- **Основные накладные расходы — вокруг вычислений, а не в них.** Активное ожидание потока держит ядро CPU занятым всё обучение. Загрузка сети 784-256-128-10 занимает 2,6 с вместо 0,07 с. Датасет перед обучением читается и делится 4 раза.
- **Глобальное статическое состояние** (`FileManager.MemoryFolderPath`) не даёт работать двум сетям в одном процессе. Пути и формат чисел жёстко привязаны к Windows и культуре `ru-RU`.
- **Зависимости:** критическая уязвимость `System.Drawing.Common 5.0.2` и транзитивные уязвимости через `MySql.Data`. Версии закреплены точно (`[x]`), поэтому потребители пакета не могут обновиться сами.
- **Тесты:** 1 из 7 падает (генетический алгоритм не обучается функции AND). Остальные интеграционные и маскируют часть ошибок.

### Топ-10 к исправлению

| # | Проблема | Важность | Пункт |
|---|---|---|---|
| 1 | SQL-инъекция, строка подключения собирается конкатенацией | Критично | 9.1 |
| 2 | Загрузка и удаление памяти в БД не работают, но сообщают об успехе | Критично | 8.1, 8.2 |
| 3 | Уязвимые и жёстко закреплённые зависимости | Критично | 9.2, 9.3 |
| 4 | Гонка данных в ParallelRProp | Высокая | 5.1 |
| 5 | Исключение в потоке обучения завершает процесс-хост | Высокая | 5.2 |
| 6 | Ошибка обновления порогов в RProp | Высокая | 4.1 |
| 7 | Необученная сеть после ParallelRProp; регрессия статистики | Высокая | 3.1, 3.2 |
| 8 | Активное ожидание потока (ядро CPU занято всё обучение) | Высокая | 6.1 |
| 9 | Квадратичная загрузка памяти, четырёхкратная загрузка датасетов | Высокая | 6.2, 6.3 |
| 10 | Глобальное состояние путей, разделитель `\`, культура `ru-RU` | Высокая | 11.2, 10.1, 7.1 |

**Шкала важности**

- **Критично** — уязвимость или неработающая функция, о сбое которой пользователь не узнает. Исправлять немедленно.
- **Высокая** — неверный результат обучения, падение процесса, серьёзная потеря производительности.
- **Средняя** — ошибки в краевых случаях, проблемы сопровождения, заметная неэффективность.
- **Низкая** — стиль, читаемость, мелкие улучшения.

### Сильные стороны

- Простой фасад `ServiceEvaNN` с понятным сценарием «создать → обучить → использовать».
- Проверки перед обучением: структура памяти, длины векторов, число строк в датасетах.
- Обновление весов в RProp (вариант iRprop−) реализовано верно; однопоточный RProp сходится на тестовых данных.
- Мультитаргетинг `netstandard2.0` + `net6.0`, лицензия MIT, примеры использования, в том числе для RL.

---

## 2. Как проводилось ревью

- Прочитан весь код решения.
- Решение собрано (`dotnet build`, SDK 10.0.403): 0 ошибок, 18 предупреждений. Среди них NU1904 (уязвимый пакет), 11 уникальных CA1416 (API только для Windows), NETSDK1138 (`net6.0` вне поддержки).
- Запущены тесты (`dotnet test`): из 7 тестов 6 прошли, `TestGeneticAlg` упал.
- Проверены зависимости: `dotnet list package --vulnerable --include-transitive` и `--outdated`, `dotnet nuget why`.
- Отдельной проверочной программой (вне репозитория, код библиотеки не менялся) проведены эксперименты и замеры: гонка в ParallelRProp, обновление порогов RProp, время загрузки памяти и датасетов, аллокации BProp. Методика и цифры — в [приложении А](#приложение-а-замеры-и-эксперименты).

Ссылки вида `Файл.cs:строка` ведут на код ветки `dev`.

---

## 3. Ошибки в логике обучения и API

### 3.1. После ParallelRProp используется необученная сеть

**Важность: высокая.** [NetworkTeacher.cs:389-402](../NN.Eva/Core/NetworkTeacher.cs#L389-L402), [NetworkTeacher.cs:385](../NN.Eva/Core/NetworkTeacher.cs#L385)

RProp, ParallelRProp и ГА обучают *отдельные* объекты сети и пишут результат в файл, а поле `_net` остаётся прежним. После обучения `_net` перечитывается из файла только для `GeneticAlg` и `RProp`. `ParallelRProp` попадает в ветку `default` и получает `netSubTeacher.Network` — необученную BProp-сеть. В результате `Handle()` после `Train()` с ParallelRProp отвечает необученной сетью.

В тестах ошибка не видна: при `printLearnStatistic = true` метод `PrintLearningStatistic` перечитывает сеть с диска ([NetworkTeacher.cs:116](../NN.Eva/Core/NetworkTeacher.cs#L116)). По той же причине промежуточный `CommonTest(true)` после каждой порции итераций для RProp, ParallelRProp и ГА тестирует сеть, которая ещё не обновлялась.

**Что сделать:** тренер должен возвращать обученную модель (или обновлять общую модель в памяти), а не полагаться на файл. Минимальная правка — добавить `case TrainingAlgorithmType.ParallelRProp:` к ветке перезагрузки.

### 3.2. Регрессия статистики обучения (коммит `2853d71`)

**Важность: высокая.** [NetworkTeacher.cs:127-159](../NN.Eva/Core/NetworkTeacher.cs#L127-L159), [NetworkTeacher.cs:162-181](../NN.Eva/Core/NetworkTeacher.cs#L162-L181), [Logger.cs:27](../NN.Eva/Services/Logger.cs#L27)

1. Статистика теперь считается только по валидационной выборке, а по умолчанию `ValidationSetSize = 0`. Выборка пуста, и `0 * 100 / 0` даёт `NaN`. В прогоне тестов выводится `Percent learned: не число`.
2. `IsVectorsRoughlyEquals` раньше сравнивала с абсолютным допуском ±0,3, теперь — отношением `a / b` с порогом 2%:
   - цель `0` и любой ответ `≠ 0`: деление на ноль → `∞` → «не совпало». Для классификации с метками 0/1 метрика теряет смысл;
   - цель `0` и ответ `0`: `NaN > 1.02` ложно → «совпало»;
   - отрицательные значения: цель `-0.5`, ответ `0.5` → отношение `-1` → «совпало».
3. Тем же коммитом удалён публичный метод `ServiceEvaNN.CalculateStatistic` и изменена сигнатура `CheckDatasetsVectorsSimilarity`. Это ломающее изменение при росте версии 1.0.3.4 → 1.0.3.5 (см. 14.4).

**Что сделать:** при пустой валидационной выборке считать по обучающей или явно сообщать «нет данных». Сравнивать по абсолютному допуску, а для классификации — по `argmax` или порогу 0,5:

```csharp
private static bool IsVectorsRoughlyEquals(double[] expected, double[] actual, double tolerance)
{
    if (expected.Length != actual.Length) return false;
    for (int i = 0; i < expected.Length; i++)
        if (Math.Abs(expected[i] - actual[i]) > tolerance) return false;
    return true;
}
```

В перспективе — отдельные метрики (MSE, MAE, accuracy), см. [IMPROVEMENTS.md](IMPROVEMENTS.md).

### 3.3. `MemoryFolder` по умолчанию `null` — обучение всегда «падает»

**Важность: средняя.** [TrainingConfigurationLite.cs:19](../NN.Eva/Models/TrainingConfigurationLite.cs#L19), [ServiceEvaNN.cs:86](../NN.Eva/ServiceEvaNN.cs#L86), [NetworkTeacher.cs:198-201](../NN.Eva/Core/NetworkTeacher.cs#L198-L201)

Подстановка `"Memory"` срабатывает только для пустой строки. При `null` путь превращается в `"//memory.txt"` (на Windows — некорректный UNC-путь). Проверка памяти возвращает `false`, и пользователь видит `memory.txt - is invalid!` без объяснения причины. Кроме того, метод изменяет переданный пользователем объект конфигурации.

**Что сделать:** `string.IsNullOrWhiteSpace(...)`, значение по умолчанию задать в самой модели, входной объект не менять.

### 3.4. `LastTrainingSuccess` не сбрасывается

**Важность: средняя.** [SingleNetworkTeacher.cs:23](../NN.Eva/Core/SingleNetworkTeacher.cs#L23), [SingleNetworkTeacher.cs:35-69](../NN.Eva/Core/SingleNetworkTeacher.cs#L35-L69), [NetworkTeacher.cs:370-373](../NN.Eva/Core/NetworkTeacher.cs#L370-L373)

Один и тот же `SingleNetworkTeacher` обслуживает все порции итераций. Флаг становится `true` после первой успешной порции и больше не сбрасывается, поэтому сбой в следующих порциях не обнаруживается. Ранние `return` в начале `Train()` (нет сети, данных или итераций) происходят молча.

**Что сделать:** `LastTrainingSuccess = false` в начале `Train()`. Лучше — возвращать результат или бросать исключение вместо флага-состояния.

### 3.5. `iterationsToPause ≤ 0` приводит к бесконечному циклу

**Важность: средняя.** [NetworkTeacher.cs:436-480](../NN.Eva/Core/NetworkTeacher.cs#L436-L480), [ServiceEvaNN.cs:75-78](../NN.Eva/ServiceEvaNN.cs#L75-L78), копия в [RLManager.cs:334-374](../NN.Eva.RL/Services/RLManager.cs#L334-L374)

При `iterationsToPause = 0` (или отрицательном значении, кроме `-1`) позиция не продвигается, условие цикла всегда истинно, и список конфигураций растёт до `OutOfMemoryException`. `StartIteration` и `EndIteration` тоже не проверяются.

**Что сделать:** валидировать параметры в начале `Train` (`ArgumentOutOfRangeException`), порции генерировать циклом `for` с шагом.

### 3.6. Деление обучения на порции сбрасывает состояние RProp и ГА

**Важность: средняя.** [SingleNetworkTeacher.cs:193](../NN.Eva/Core/SingleNetworkTeacher.cs#L193), [SingleNetworkTeacher.cs:215](../NN.Eva/Core/SingleNetworkTeacher.cs#L215), [SingleNetworkTeacher.cs:247-256](../NN.Eva/Core/SingleNetworkTeacher.cs#L247-L256)

Для каждой порции создаётся новый `NeuralNetworkRProp`, поэтому шаги Δ (начальное значение 0,0125) и предыдущие градиенты сбрасываются. ГА начинает каждую порцию с новой популяции. Итог обучения зависит от `iterationsToPause`, хотя параметр задумывался только для промежуточного вывода.

**Что сделать:** создавать тренер один раз на всё обучение, а паузы реализовать колбэком «конец эпохи».

### 3.7. Проверка числа строк сама может упасть

**Важность: средняя.** [DatasetChecker.cs:74-94](../NN.Eva/Services/DatasetChecker.cs#L74-L94), [FileManager.cs:413-442](../NN.Eva/Services/FileManager.cs#L413-L442)

`CheckTrainingSetsCounts` сначала вызывает `LoadTrainingDatasetData`. Тот *до сравнения* размеров (при `ValidationSetSize > 0`) выбирает случайные индексы по входному датасету и берёт по ним строки из выходного. Если выходных строк меньше, вместо сообщения о несовпадении получаем `ArgumentOutOfRangeException`.

В тексте ошибки дважды написано «Output dataset has» ([DatasetChecker.cs:86-87](../NN.Eva/Services/DatasetChecker.cs#L86-L87)), а словом «rows» названа длина вектора, т. е. столбцы ([DatasetChecker.cs:33-34](../NN.Eva/Services/DatasetChecker.cs#L33-L34)).

### 3.8. Отчёт о похожести векторов

**Важность: средняя.** [DatasetChecker.cs:96-199](../NN.Eva/Services/DatasetChecker.cs#L96-L199)

- Сумма начинается с `5.0`, а не с `0` ([DatasetChecker.cs:108](../NN.Eva/Services/DatasetChecker.cs#L108)), что смещает среднее.
- Косинусная *похожесть* названа «distance». Строки с наименьшей средней похожестью (выбросы) помечаются как «Dangerously sets» — смысл отчёта неочевиден.
- Если максимальная средняя похожесть отрицательна или равна нулю, `percent` выходит за [0, 1] и `Color.FromArgb` бросает исключение ([DatasetChecker.cs:172-179](../NN.Eva/Services/DatasetChecker.cs#L172-L179)). При одной строке — деление на ноль ([DatasetChecker.cs:118](../NN.Eva/Services/DatasetChecker.cs#L118)).
- Загруженные `outputSets` не используются.

### 3.9. Прочее

**Важность: низкая.**

- `ServiceEvaNN.Handle` при отсутствии сети логирует `TrainError` «Training failed!» ([ServiceEvaNN.cs:111](../NN.Eva/ServiceEvaNN.cs#L111)); то же в `ServiceEvaRL.UseAgent` ([ServiceEvaRL.cs:89](../NN.Eva.RL/ServiceEvaRL.cs#L89)).
- Время обучения выводится через `ts.Hours` без дней — после 24 часов счётчик начинается заново ([NetworkTeacher.cs:410](../NN.Eva/Core/NetworkTeacher.cs#L410)).
- `CommonTest` выводит только первый выход сети ([NetworkTeacher.cs:76](../NN.Eva/Core/NetworkTeacher.cs#L76)).
- Счётчик `iterationsToPause * (j + 1)` не учитывает `StartIteration` ([NetworkTeacher.cs:377](../NN.Eva/Core/NetworkTeacher.cs#L377)).
- Лог обучения называется по `EndIteration` и перезаписывается при повторных запусках ([Logger.cs:23](../NN.Eva/Services/Logger.cs#L23)).
- В сообщении `filePath + "is missing!"` пропущен пробел ([FileManager.cs:345](../NN.Eva/Services/FileManager.cs#L345)).

---

## 4. Математика алгоритмов обучения

### 4.1. RProp: ошибка обновления порогов

**Важность: высокая.** [NeuralNetworkRProp.cs:273-277](../NN.Eva/Core/ResilientPropagation/NeuralNetworkRProp.cs#L273-L277); для сравнения ветка весов — [NeuralNetworkRProp.cs:247-253](../NN.Eva/Core/ResilientPropagation/NeuralNetworkRProp.cs#L247-L253)

При смене знака градиента у весов обнуляется *предыдущая* производная (`neuronPreviousWeightDerivatives[index] = 0`), а у порогов — *текущая* (`layerThresholdDerivatives[index] = 0`), которая и так обнулится в начале следующей эпохи. Предыдущая производная порога сохраняет старый знак, поэтому произведение `prev * cur` отрицательно каждый раз, когда градиент имеет «новый» знак: шаг уменьшается, а порог не сдвигается. После первой смены знака порог может двигаться только в направлении, которое было до неё.

Эксперимент (сеть 20-32-16-1, 2000 примеров): за эпохи 30–200 **ни один из 49 порогов** не сдвинулся в обе стороны, тогда как это сделали **все 1168 весов**. К 300-й эпохе шаг всех порогов уменьшился до ≤ 1e-5.

```csharp
else if (change < 0)
{
    layerThresholdUpdates[index] = Math.Max(layerThresholdUpdates[index] * EtaMinus, DeltaMin);
    layerPreviousThresholdDerivatives[index] = 0;   // было: layerThresholdDerivatives[index] = 0;
}
```

### 4.2. Ошибки в производных функций активации

**Важность: средняя (пока не проявляется через основной API).** [ActivationFunctions/](../NN.Eva/Core/ResilientPropagation/ActivationFunctions/)

`DerivativeFunction(x)` должна выражать производную через вход `x`, а `Derivative2Function(y)` — через выход `y = f(x)`. Сейчас формулы перепутаны:

| Класс | Метод | Сейчас | Должно быть |
|---|---|---|---|
| `ActivationElliott` | `Derivative2Function(y)` | `α / (2·(1 + abs(α·y))²)` — формула от x | `α/2 · (1 − abs(2y − 1))²` |
| `ActivationElliottSymmetric` | `Derivative2Function(y)` | `α / (1 + abs(α·y))²` — формула от x | `α · (1 − abs(y))²` |
| `ActivationHyperbolicTangent` | `DerivativeFunction(x)` | `1 − x²` — формула от y | `1 − tanh²(x)` |
| `ActivationSoftPlus` | `Derivative2Function(y)` | `σ(y)` | `1 − e^(−y)` |
| `ActivationTangent` | обе | `1 − √x`, `1 − √y` | `1 − tanh²(x)`, `1 − y²` |

`ActivationTangent` к тому же не реализует `IActivationFunction`, дублирует `ActivationHyperbolicTangent` и переполняется: `Math.Exp(2x)` даёт `∞/∞ = NaN` при x > ~354. Класс стоит удалить.

Через `ServiceEvaNN` эти ошибки сейчас не проявляются, потому что `SingleNetworkTeacher` всегда использует `ActivationSigmoid`. Но классы публичные, и при прямом использовании `NeuralNetworkRProp` с ними градиент будет неверным. Нужен юнит-тест «аналитическая производная ≈ численная» для каждой функции.

### 4.3. BProp: функции активации и производные «зашиты» под сигмоиду

**Важность: средняя.** [Neuron.cs:74-118](../NN.Eva/Core/Neuron.cs#L74-L118), [Layer.cs:27](../NN.Eva/Core/Layer.cs#L27), [Layer.cs:45](../NN.Eva/Core/Layer.cs#L45)

- Значения перечисления `ActivationFunction { Sigmoid, Th, SoftPlus }` выбрать нельзя: `Layer` всегда передаёт `Sigmoid`.
- Если бы выбрать было можно, обучение шло бы неверно: производные в `CalcErrorForOutNeuron` и `CalcErrorForHiddenNeuron` всегда сигмоидные.
- `Th` через `(e^{2x} − 1)/(e^{2x} + 1)` даёт `NaN` при x > ~354 — нужен `Math.Tanh`. `SoftPlus` переполняется при x > ~709.
- Существуют две независимые иерархии функций активации: перечисление со `switch` в BProp и ГА и интерфейс `IActivationFunction` в RProp.

### 4.4. Смещение (bias) трактуется по-разному в трёх реализациях

**Важность: средняя.** [Neuron.cs:71](../NN.Eva/Core/Neuron.cs#L71), [Neuron.cs:135](../NN.Eva/Core/Neuron.cs#L135), [LayerRProp.cs:58-60](../NN.Eva/Core/ResilientPropagation/Layers/LayerRProp.cs#L58-L60), [NeuronRProp.cs:95-96](../NN.Eva/Core/ResilientPropagation/NeuronRProp.cs#L95-L96), [LayerGeneticAlg.cs:21-22](../NN.Eva/Core/GeneticAlgorithm/LayerGeneticAlg.cs#L21-L22), [FileManager.cs:261-262](../NN.Eva/Services/FileManager.cs#L261-L262)

| Реализация | Смещение | Обучается |
|---|---|---|
| BProp (`Neuron`) | `offsetValue · offsetWeight` (по умолчанию 0,5 · w) | да |
| RProp (`NeuronRProp`) | `offsetWeight`; `offsetValue` игнорируется при загрузке и сохраняется как 1,0 | да |
| ГА (`NeuronGeneticAlg`) | константа `0,5 · (−1)` | нет; при сохранении все смещения перезаписываются на `0,5` и `−1` |

Последствия:

- после смены алгоритма (BProp → RProp) сеть при загрузке вычисляет уже другую функцию — смещение удваивается;
- обучение ГА после BProp или RProp стирает обученные смещения;
- в BProp градиент по `offsetWeight` не умножается на `offsetValue` ([Neuron.cs:135](../NN.Eva/Core/Neuron.cs#L135)), поэтому смещение обучается с другой скоростью, чем веса.

**Что сделать:** единая модель, в которой смещение — обычный параметр `b`: `z = w·x + b`.

### 4.5. Генетический алгоритм не обучается

**Важность: средняя (тест падает).** [GeneticAlgorithmTeacher.cs](../NN.Eva/Core/GeneticAlgorithm/GeneticAlgorithmTeacher.cs), [FitnessFunction.cs](../NN.Eva/Models/GeneticAlgorithm/FitnessFunction.cs)

`TestGeneticAlg` падает: на функции AND после 200 поколений сеть для входа (1, 1) выдаёт 0,185 вместо 1. Средняя MSE популяции всё время держится около 0,18–0,19. Причины:

1. **Ошибка вычисления даёт лучший фитнес.** Если `Handle` вернул `null`, `CalculateValue` выходит, не присвоив `Value`, — хромосома получает ошибку 0 и становится лучшей ([FitnessFunction.cs:37-41](../NN.Eva/Models/GeneticAlgorithm/FitnessFunction.cs#L37-L41)).
2. **Мутация разрушительна.** С вероятностью 1% на хромосому к *каждому* гену прибавляется равномерный шум ±10 ([GeneticAlgorithmTeacher.cs:267-292](../NN.Eva/Core/GeneticAlgorithm/GeneticAlgorithmTeacher.cs#L267-L292)), хотя веса порядка ±0,5. Обычно мутируют отдельные гены с вероятностью p и небольшим гауссовым шумом.
3. **Лучшее решение может потеряться.** «Катаклизм» перемешивает популяцию и заменяет 60% случайных особей, в том числе лучшую. В конце сохраняется `actualGeneration[0]`, которая после катаклизма — случайная особь ([GeneticAlgorithmTeacher.cs:89-107](../NN.Eva/Core/GeneticAlgorithm/GeneticAlgorithmTeacher.cs#L89-L107), [GeneticAlgorithmTeacher.cs:312-332](../NN.Eva/Core/GeneticAlgorithm/GeneticAlgorithmTeacher.cs#L312-L332)). Лучшая особь за всё время не отслеживается.
4. **Перемешивание не по Фишеру–Йетсу:** элемент 0 всегда меняется местами со случайным, поэтому перестановки неравновероятны ([GeneticAlgorithmTeacher.cs:338-347](../NN.Eva/Core/GeneticAlgorithm/GeneticAlgorithmTeacher.cs#L338-L347)).
5. **«Счастливчики»** выбираются начиная с индекса 6, который уже входит в топ-7, и с повторами ([GeneticAlgorithmTeacher.cs:66-71](../NN.Eva/Core/GeneticAlgorithm/GeneticAlgorithmTeacher.cs#L66-L71)).
6. **Генератор случайных чисел:** `new Random(DateTime.Now.Millisecond)` создаётся в каждом методе. Возможных зёрен всего 1000, а методы, вызванные в одну миллисекунду, получают одинаковые последовательности ([GeneticAlgorithmTeacher.cs:33](../NN.Eva/Core/GeneticAlgorithm/GeneticAlgorithmTeacher.cs#L33), [120](../NN.Eva/Core/GeneticAlgorithm/GeneticAlgorithmTeacher.cs#L120), [206](../NN.Eva/Core/GeneticAlgorithm/GeneticAlgorithmTeacher.cs#L206), [271](../NN.Eva/Core/GeneticAlgorithm/GeneticAlgorithmTeacher.cs#L271), [323](../NN.Eva/Core/GeneticAlgorithm/GeneticAlgorithmTeacher.cs#L323), [340](../NN.Eva/Core/GeneticAlgorithm/GeneticAlgorithmTeacher.cs#L340)).
7. Смещения не входят в хромосому, а `NeuronGeneticAlg` считает сигмоиду без `Alpha` ([NeuronGeneticAlg.cs:46](../NN.Eva/Core/GeneticAlgorithm/NeuronGeneticAlg.cs#L46)). При `Alpha ≠ 1` ГА оптимизирует не ту сеть, которая потом используется.
8. `Parallel.For` с `lock` на всё тело выполняется фактически последовательно ([GeneticAlgorithmTeacher.cs:122-128](../NN.Eva/Core/GeneticAlgorithm/GeneticAlgorithmTeacher.cs#L122-L128)). При популяции из одной особи выбор партнёра зацикливается ([GeneticAlgorithmTeacher.cs:213-217](../NN.Eva/Core/GeneticAlgorithm/GeneticAlgorithmTeacher.cs#L213-L217)).
9. Гиперпараметры (10/5/3, 0,64, 0,01, 0,6) зашиты в код. В логе «learning rate» на самом деле средняя MSE ([GeneticAlgorithmTeacher.cs:85](../NN.Eva/Core/GeneticAlgorithm/GeneticAlgorithmTeacher.cs#L85)), а в XML-комментарии `Value` названа «accuracy».

### 4.6. BProp: что мешает обучению

**Важность: средняя.** [SingleNetworkTeacher.cs:115-148](../NN.Eva/Core/SingleNetworkTeacher.cs#L115-L148), [Generator.cs:134-137](../NN.Eva/Services/WeightsGenerator/Generator.cs#L134-L137)

- Скорость обучения не настраивается и привязана к абсолютному номеру итерации: `0.01 · 0.1^(iteration/150000)`. В примере [Program.cs:32-33](../NN.Eva.Test/Program.cs#L32-L33) обучение начинается с 400 000-й итерации, т. е. со скоростью ≈ 2·10⁻⁵.
- Порядок примеров не перемешивается между эпохами.
- Нет мини-батчей, момента, регуляризации, ранней остановки; функция потерь только MSE.
- Веса инициализируются равномерно в [−0,5; 0,5) без учёта числа входов. При широком входе (например, 784 признака) взвешенная сумма насыщает сигмоиду, и градиенты затухают. Стандартные схемы — Xavier/Glorot для сигмоиды и tanh, He для ReLU.

---

## 5. Многопоточность

### 5.1. Гонка данных в ParallelRProp

**Важность: высокая.** [MultiThreadNeuralNetworkRProp.cs:63-79](../NN.Eva/Core/ResilientPropagation/MultiThreadNeuralNetworkRProp.cs#L63-L79), [LayerRProp.cs:33-49](../NN.Eva/Core/ResilientPropagation/Layers/LayerRProp.cs#L33-L49)

Прямой проход выполняется на общих объектах слоёв: `LayerRProp.Compute` под блокировкой слоя записывает результат в общее поле `_output`. Затем поток под `_lockNetwork` копирует в свои thread-local буферы **ссылки** `Layers[j].Output`. Между вычислением слоя и копированием другой поток успевает пересчитать этот слой для своего примера, и в буфер попадают чужие активации. Ошибка и градиент считаются по выходам другого примера. Чем раньше слой, тем шире окно гонки.

Замер: 4000 примеров, сеть 20-64-32-16-1, сравнение суммарного градиента первой эпохи с однопоточным RProp, 5 прогонов.

| Слой | ‖Δg‖ / ‖g‖ | Максимальное относительное отличие компоненты |
|---|---|---|
| 0 | 2,8–3,2% | до 26% |
| 1 | 4,2–5,0% | до 93% |
| 2 | 0,02–0,05% | до 0,17% |
| 3 (выход) | 0,003–0,015% | до 0,034% |

Если бы различия объяснялись другим порядком суммирования, они были бы порядка 1e-15; здесь же данные испорчены. Каждый прогон даёт свой результат. В этом эксперименте знаки суммарных градиентов не изменились, поэтому RProp (он использует только знак) сделал те же шаги. Но корректность держится на случайности: на других данных или с градиентными оптимизаторами (SGD, Adam) обучение будет искажено и невоспроизводимо.

Дополнительно:

- `lock` в `LayerRProp.Compute` сериализует вычисление каждого слоя между потоками, а при накоплении градиента на каждый пример берутся блокировки каждого нейрона ([MultiThreadNeuralNetworkRProp.cs:179](../NN.Eva/Core/ResilientPropagation/MultiThreadNeuralNetworkRProp.cs#L179), [MultiThreadNeuralNetworkRProp.cs:203](../NN.Eva/Core/ResilientPropagation/MultiThreadNeuralNetworkRProp.cs#L203)).
- `ThreadLocal<T>` не освобождаются: класс не реализует `IDisposable`.
- Однопоточная версия делит ошибку эпохи на 2, многопоточная — нет ([NeuralNetworkRProp.cs:193](../NN.Eva/Core/ResilientPropagation/NeuralNetworkRProp.cs#L193), [MultiThreadNeuralNetworkRProp.cs:60](../NN.Eva/Core/ResilientPropagation/MultiThreadNeuralNetworkRProp.cs#L60)), поэтому значения в логах несравнимы.

**Что сделать:** прямой проход без общего состояния, градиенты накапливать в буферах потока и сводить один раз в конце. Набросок:

```csharp
Parallel.For(0, input.Length,
    () => new WorkerState(Layers),            // активации, дельты и градиенты одного потока
    (i, _, state) =>
    {
        state.Forward(input[i]);              // пишет только в state.Activations
        state.Error += state.Backward(output[i]); // пишет только в state.Gradients
        return state;
    },
    state => { lock (_reduceLock) state.AddTo(WeightsDerivatives, ThresholdsDerivatives); });
```

Для воспроизводимости сводить результаты потоков в фиксированном порядке (например, разбить выборку на фиксированные блоки).

Даже в текущем виде ParallelRProp в замере в ~6 раз быстрее RProp на 12 потоках (8,0 мс против 49,9 мс на эпоху), но часть разницы объясняется LINQ в однопоточной версии (см. 6.5).

### 5.2. Исключение в потоке обучения завершает процесс

**Важность: высокая.** [NetworkTeacher.cs:346-422](../NN.Eva/Core/NetworkTeacher.cs#L346-L422), [NetworkTeacher.cs:366-368](../NN.Eva/Core/NetworkTeacher.cs#L366-L368), [RLManager.cs:292-294](../NN.Eva.RL/Services/RLManager.cs#L292-L294)

Обучение запускается через `new Thread(netSubTeacher.Train)`. `try/catch` в `TrainNet` охватывает только создание потока, но не его тело. Необработанное исключение во вручную созданном потоке .NET завершает весь процесс. В `TrainingRProp`, `ParallelTrainingRProp` и `TrainingGeneticAlg` обработки исключений нет.

Пример: ГА при отсутствующем или нечитаемом `memory.txt`. `LoadWholeMemoryFile` бросает `FileNotFoundException` или возвращает пустой список, после чего `GetRange` бросает `ArgumentException` ([FileManager.cs:306-334](../NN.Eva/Services/FileManager.cs#L306-L334), [LayerGeneticAlg.cs:24](../NN.Eva/Core/GeneticAlgorithm/LayerGeneticAlg.cs#L24)). Для библиотеки, встроенной в чужое приложение, такое падение недопустимо.

**Что сделать:** отдельный поток здесь не нужен (см. 6.1). Вызывать обучение синхронно или через `await Task.Run(...)`, если нужна асинхронность, — тогда исключение дойдёт до вызывающего кода.

### 5.3. Потокобезопасность публичного API не определена

**Важность: средняя.**

- `Neuron.Handle` пишет в `_lastAnswer`, `NeuronRProp.Compute` — в `_output`. Параллельные вызовы `Handle` безопасны лишь случайно, а вызов `Handle` во время `Train` читает частично обновлённые веса.
- Глобальное состояние `FileManager` (см. 11.2) делает небезопасной любую одновременную работу двух экземпляров.

**Что сделать:** задокументировать гарантии (например, «инференс потокобезопасен, обучение — нет») и убрать запись состояния из прямого прохода.

---

## 6. Производительность и оптимизация

Производительность работы с БД и RL-тика разобрана в пунктах 8.3 и 13.3.

### 6.1. Активное ожидание потока: ядро CPU занято всё обучение

**Важность: высокая.** [NetworkTeacher.cs:425-434](../NN.Eva/Core/NetworkTeacher.cs#L425-L434), [RLManager.cs:323-332](../NN.Eva.RL/Services/RLManager.cs#L323-L332)

```csharp
private void Wait(Thread thread)
{
    while (true) { if (!thread.IsAlive) break; }
}
```

Пока идёт обучение, основной поток крутится в пустом цикле и постоянно занимает одно логическое ядро. На 2–4-ядерных машинах это заметно замедляет само обучение (особенно ParallelRProp) и увеличивает энергопотребление. Создавать поток, чтобы тут же его ждать, бессмысленно.

**Что сделать:**

```csharp
// было
Thread thread = new Thread(netSubTeacher.Train);
thread.Start();
Wait(thread);

// стало
netSubTeacher.Train();
```

Если отдельный поток всё-таки нужен — `thread.Join()`.

### 6.2. Загрузка памяти сети: квадратичная сложность

**Важность: высокая.** [FileManager.cs:104-176](../NN.Eva/Services/FileManager.cs#L104-L176), [Layer.cs:24-30](../NN.Eva/Core/Layer.cs#L24-L30), [LayerRProp.cs:56-61](../NN.Eva/Core/ResilientPropagation/Layers/LayerRProp.cs#L56-L61), [MemoryChecker.cs:139-167](../NN.Eva/Services/MemoryChecker.cs#L139-L167)

Для каждого нейрона файл памяти открывается заново и читается с начала до нужной строки, причём каждая строка целиком разбивается `Split`. Кроме того, `new CultureInfo("ru-RU")` создаётся на каждый нейрон, а в `LoadWholeMemoryFile` — на **каждое число**.

Замер (сеть 784-256-128-10, 394 нейрона, файл 4,6 МБ):

| Операция | Время |
|---|---|
| `new NeuralNetwork(...)` — текущий код | **2575 мс** |
| Однократный разбор того же файла | 70 мс |
| `MemoryChecker.IsValid` — ещё один полный разбор | 308 мс |

За `CreateNetwork` + `Train` файл памяти разбирается многократно: `IsValid` чистой памяти в `CheckMemoryIntegrity` и ещё раз в конструкторе `NetworksTeacher`, загрузка весов, `IsValid(memory.txt)` в `CheckMemory`, перезагрузка после обучения и ещё одна — в `PrintLearningStatistic`.

**Что сделать:** читать файл один раз в структуру модели, использовать статический `CultureInfo.InvariantCulture`, проверять структуру по уже загруженной модели.

### 6.3. Датасеты: четырёхкратная загрузка и разбиение за O(n·k)

**Важность: высокая.** [DatasetChecker.cs:16](../NN.Eva/Services/DatasetChecker.cs#L16), [DatasetChecker.cs:46](../NN.Eva/Services/DatasetChecker.cs#L46), [DatasetChecker.cs:76](../NN.Eva/Services/DatasetChecker.cs#L76), [NetworkTeacher.cs:335](../NN.Eva/Core/NetworkTeacher.cs#L335), [FileManager.cs:413-442](../NN.Eva/Services/FileManager.cs#L413-L442)

Каждая из трёх проверок (`CheckTrainingSetsCounts`, `CheckInputDataset`, `CheckOutputDataset`) заново читает оба файла *и делит* их на выборки — только чтобы тут же склеить обратно. Затем `TrainNet` читает и делит данные в четвёртый раз, с другим случайным разбиением. Разбиение удаляет строки по одной через `List.RemoveAt` со сдвигом хвоста списка, т. е. за O(n·k).

Замер (100 000 строк × 10 признаков):

| Операция | Время |
|---|---|
| Загрузка, валидационная выборка 0% | 265 мс |
| Загрузка, валидационная выборка 20% | 751 мс |
| Три проверки `DatasetChecker` перед обучением | 2068 мс |

Ещё ~0,75 с уходит на загрузку в `TrainNet`. С ростом датасета стоимость разбиения растёт квадратично.

Проверка уникальности индексов в `SplitTrainingSets` фактически не работает: цикл `while (!alreadyPickedIndexes.Contains(rndSetIndex))` всегда завершается после первой итерации. Разбиение корректно лишь потому, что выбранная строка сразу удаляется из списка; `alreadyPickedIndexes` — лишний код.

**Что сделать:** загружать один раз, проверять уже загруженные данные, делить один раз через перемешанный массив индексов. Seed разбиения вынести в конфигурацию для воспроизводимости:

```csharp
int[] order = Enumerable.Range(0, rows.Count).ToArray();
for (int i = order.Length - 1; i > 0; i--)          // Фишер–Йетс
{
    int j = rng.Next(i + 1);
    (order[i], order[j]) = (order[j], order[i]);
}
var validation = order.Take(validationCount);
var training = order.Skip(validationCount);
```

### 6.4. BProp: аллокации на каждый пример

**Важность: средняя.** [NeuralNetwork.cs:60](../NN.Eva/Core/NeuralNetwork.cs#L60), [NeuralNetwork.cs:103-109](../NN.Eva/Core/NeuralNetwork.cs#L103-L109), [NeuralNetwork.cs:120-124](../NN.Eva/Core/NeuralNetwork.cs#L120-L124), [Layer.cs:55-155](../NN.Eva/Core/Layer.cs#L55-L155)

`GetWeights()`, `GetNeuronErrors()`, `GetLastAnswers()` и `Layer.Handle()` создают новые массивы для каждого слоя на каждом примере. `Handle` при каждом вызове строит массив через `GetWeights()` только ради проверки длины входа. Замер: **1576 байт мусора на пример** для сети 20-32-16-1 (≈1,5 ГБ на эпоху из миллиона примеров); 100 000 примеров обрабатываются за 556 мс.

**Что сделать:** хранить веса слоя одним массивом (`double[]` построчно или `double[,]`), заранее выделить буферы активаций и дельт, скалярные произведения считать через `Span<double>` с `System.Numerics.Vector<T>` или `TensorPrimitives.Dot` (SIMD). Это убирает аллокации и нагрузку на GC из цикла обучения и ускоряет основную операцию — скалярное произведение.

### 6.5. LINQ и приведения типов во внутренних циклах RProp

**Важность: средняя.** [NeuralNetworkRProp.cs:135-136](../NN.Eva/Core/ResilientPropagation/NeuralNetworkRProp.cs#L135-L136), [NeuralNetworkRProp.cs:187](../NN.Eva/Core/ResilientPropagation/NeuralNetworkRProp.cs#L187), [NeuralNetworkRProp.cs:163-166](../NN.Eva/Core/ResilientPropagation/NeuralNetworkRProp.cs#L163-L166)

- `Select(...).Sum()` внутри цикла по нейронам создаёт делегат и перечислитель на каждый нейрон каждого примера.
- `Compute` реализован через `Aggregate`.
- `as ActivationLayerRProp` с `?.` выполняются в каждой итерации. `as` к тому же маскирует ошибку типа: при `null` цикл молча не выполнится.

В многопоточной версии тот же код написан обычными циклами.

### 6.6. Вывод в консоль в горячих циклах

**Важность: средняя.** [SingleNetworkTeacher.cs:202](../NN.Eva/Core/SingleNetworkTeacher.cs#L202) (RProp — каждую эпоху), [GeneticAlgorithmTeacher.cs:85](../NN.Eva/Core/GeneticAlgorithm/GeneticAlgorithmTeacher.cs#L85) (каждое поколение), [RLManager.cs:204](../NN.Eva.RL/Services/RLManager.cs#L204), [ServiceEvaRL.cs:143-144](../NN.Eva.RL/ServiceEvaRL.cs#L143-L144) (каждый RL-тик)

`Console.WriteLine` синхронизирован и медленный: при коротких эпохах вывод становится узким местом, а в серверном приложении засоряет stdout.

**Что сделать:** `ILogger` с уровнями плюс `IProgress<T>` или колбэки с настраиваемой частотой.

### 6.7. Сохранение памяти: файл открывается на каждый нейрон

**Важность: средняя.** [FileManager.cs:217-232](../NN.Eva/Services/FileManager.cs#L217-L232), [Layer.cs:161-170](../NN.Eva/Core/Layer.cs#L161-L170), [NeuralNetwork.cs:131-144](../NN.Eva/Core/NeuralNetwork.cs#L131-L144)

На каждый нейрон открывается новый `StreamWriter` в режиме дозаписи, на каждый вес — `ToString().Replace('.', ',')` и конкатенация строк. Сохранение к тому же не атомарно (см. 7.2).

**Что сделать:** один `StreamWriter` (или бинарный формат) на всю модель; запись во временный файл с последующей заменой.

### 6.8. Прочие микрооптимизации

**Важность: низкая.**

- Лишние копии уже готовых массивов: `InputDatasets.ToArray()` и `.ToList()` ([SingleNetworkTeacher.cs:217-218](../NN.Eva/Core/SingleNetworkTeacher.cs#L217-L218), [SingleNetworkTeacher.cs:250-251](../NN.Eva/Core/SingleNetworkTeacher.cs#L250-L251)).
- Разбор `userId`: `memoryFolder.Split('/')` повторяется внутри цикла, `Guid.Parse` в `try/catch` служит управляющей конструкцией ([NetworkTeacher.cs:515-526](../NN.Eva/Core/NetworkTeacher.cs#L515-L526)). Нужен `Guid.TryParse`.
- `MemoryChecker.IsValid` генерирует список нулей размером со всю сеть только ради `Count` ([MemoryChecker.cs:120-126](../NN.Eva/Services/MemoryChecker.cs#L120-L126)), хотя число весов считается арифметически.
- `double` в роли счётчиков цикла ([SingleNetworkTeacher.cs:198](../NN.Eva/Core/SingleNetworkTeacher.cs#L198), [SingleNetworkTeacher.cs:220-221](../NN.Eva/Core/SingleNetworkTeacher.cs#L220-L221)).
- Коммиты «Changed for operators to foreach to more optimize» не дают выигрыша: для массивов JIT генерирует одинаковый код. `foreach` по одному массиву с ручным индексом в другой хуже читается, а в `Neuron.ChangeWeightsBProp` массив изменяется прямо во время его перечисления ([Neuron.cs:128-132](../NN.Eva/Core/Neuron.cs#L128-L132)).
- Отчёт о похожести работает за O(n²·d): нормы векторов пересчитываются для каждой пары, симметрия не используется ([DatasetChecker.cs:106-142](../NN.Eva/Services/DatasetChecker.cs#L106-L142)). Картинка рисуется попиксельно через `Bitmap.SetPixel`, PNG копируется через лишний `MemoryStream`, `Bitmap` не освобождается ([DatasetChecker.cs:164-196](../NN.Eva/Services/DatasetChecker.cs#L164-L196)).
- `MultiThreadNeuralNetworkRProp.ResetGradient` распараллеливает обнуление трёх-четырёх слоёв — накладные расходы `Parallel.For` больше выигрыша ([MultiThreadNeuralNetworkRProp.cs:99-107](../NN.Eva/Core/ResilientPropagation/MultiThreadNeuralNetworkRProp.cs#L99-L107)).

---

## 7. Файлы памяти и датасеты

### 7.1. Числа в формате культуры `ru-RU`

**Важность: высокая.** [FileManager.cs:116-117](../NN.Eva/Services/FileManager.cs#L116-L117), [FileManager.cs:172](../NN.Eva/Services/FileManager.cs#L172), [FileManager.cs:222-227](../NN.Eva/Services/FileManager.cs#L222-L227), [FileManager.cs:323](../NN.Eva/Services/FileManager.cs#L323), [FileManager.cs:363](../NN.Eva/Services/FileManager.cs#L363), [FileManager.cs:403](../NN.Eva/Services/FileManager.cs#L403), [Generator.cs:94-95](../NN.Eva/Services/WeightsGenerator/Generator.cs#L94-L95), [Generator.cs:128](../NN.Eva/Services/WeightsGenerator/Generator.cs#L128), [MemoryChecker.cs:156](../NN.Eva/Services/MemoryChecker.cs#L156)

Числа записываются через `double.ToString()` в *текущей* культуре с заменой `Replace('.', ',')`, а читаются с культурой `ru-RU`. Проблемы:

- В режиме invariant globalization (типично для контейнеров, `DOTNET_SYSTEM_GLOBALIZATION_INVARIANT=1`) создание `ru-RU` в .NET 6+ бросает `CultureNotFoundException`. В более старых рантаймах культура получает инвариантные разделители, и `"0,5"` молча разбирается как `5`.
- На .NET Framework (потребитель `netstandard2.0`) `double.ToString()` выдаёт 15 значащих цифр, поэтому при сохранении и загрузке теряется точность.
- Пользователи обычно готовят датасеты с десятичной точкой, а не с запятой.
- `NaN` и `∞` в `ru-RU` записываются как `не число` и `∞`; такой формат не переносим.
- `LoadTestDataset` читает файл в `Encoding.Default` — ANSI на .NET Framework, UTF-8 на .NET Core ([FileManager.cs:350](../NN.Eva/Services/FileManager.cs#L350)).

**Что сделать:**

```csharp
private static readonly CultureInfo Inv = CultureInfo.InvariantCulture;

writer.Write(weight.ToString("R", Inv));                 // точный round-trip
double value = double.Parse(token, NumberStyles.Float, Inv);
```

Для датасетов — настраиваемый разделитель с `InvariantCulture` по умолчанию, для старых файлов памяти — режим совместимости при чтении.

### 7.2. Сохранение памяти не атомарно

**Важность: средняя.** [FileManager.cs:183-232](../NN.Eva/Services/FileManager.cs#L183-L232)

Файл удаляется, записывается заголовок, затем нейроны дописываются по одному. Исключение или остановка процесса посередине оставляют обрезанный `memory.txt`, и результат долгого обучения теряется. `try { File.Delete(path); } catch { }` не нужен: `new StreamWriter(path)` и так перезапишет файл.

**Что сделать:** писать во временный файл рядом и атомарно заменять (`File.Replace`/`File.Move`), предыдущую версию сохранять как резервную.

### 7.3. Слабая проверка целостности памяти

**Важность: средняя.** [FileManager.cs:87-94](../NN.Eva/Services/FileManager.cs#L87-L94), [MemoryChecker.cs:29-50](../NN.Eva/Services/MemoryChecker.cs#L29-L50), [MemoryChecker.cs:115-137](../NN.Eva/Services/MemoryChecker.cs#L115-L137), [FileManager.cs:104-125](../NN.Eva/Services/FileManager.cs#L104-L125)

- `IsMemoryEqualsDefault` сравнивает *размеры файлов* с допуском ±50% — эвристика, не связанная со структурой. Кроме того, она использует глобальный `MemoryFolderPath`, а соседняя проверка — переданный параметр.
- `IsFileNotCorrupted` проверяет лишь, что в каждой строке не меньше двух токенов. Пустой файл считается неповреждённым, после чего `ReadNetworkMetadata` падает с `NullReferenceException` ([MemoryChecker.cs:68](../NN.Eva/Services/MemoryChecker.cs#L68)).
- `IsValid` сравнивает только *общее* число весов, но не их распределение по нейронам.
- Если строки нейрона в файле нет, `LoadMemory` молча возвращает пустой массив весов.
- `NetworkStructureModelsEquals` не проверяет аргументы на `null`.

**Что сделать:** версионированный формат с явным заголовком (версия формата, структура, функции активации, контрольная сумма) и строгий парсер с понятными исключениями.

### 7.4. Побочные эффекты в методах «проверки» и «загрузки»

**Важность: средняя.** [FileManager.cs:30-80](../NN.Eva/Services/FileManager.cs#L30-L80), [FileManager.cs:141-144](../NN.Eva/Services/FileManager.cs#L141-L144), [ServiceWeightsGenerator.cs:9-57](../NN.Eva/Services/WeightsGenerator/ServiceWeightsGenerator.cs#L9-L57)

- `CheckMemoryIntegrity` выставляет глобальные пути, создаёт каталоги и генерирует память. Первая генерация логируется как **ошибка** `Memory is missing!` с созданием файла лога.
- `LoadMemory` копирует файл чистой памяти, если `memory.txt` отсутствует.
- При `netStructure == null` генератор **читает параметры сети из консоли** (`Console.ReadLine`). В сервисе это зависание или `NullReferenceException` при закрытом stdin. `GenerateDefaultMemory` печатает приглашение ко вводу, но ничего не читает.

### 7.5. Хрупкий разбор датасетов

**Важность: низкая.** [FileManager.cs:390-411](../NN.Eva/Services/FileManager.cs#L390-L411)

`Trim().Split(' ')`: два пробела подряд, табуляция или пустая строка посреди файла дают `FormatException` без номера строки. Нет поддержки CSV, заголовков, комментариев и пропусков.

---

## 8. Работа с базой данных

### 8.1. Загрузка памяти из БД не работает

**Важность: критично.** [DBSelector.cs:53-111](../NN.Eva/Core/Database/DBSelector.cs#L53-L111), [NetworkTeacher.cs:583-636](../NN.Eva/Core/NetworkTeacher.cs#L583-L636), копия в [RLManager.cs:514-567](../NN.Eva.RL/Services/RLManager.cs#L514-L567)

- `GetWeightsList` читает таблицу **`neurons`** вместо `weights`, фильтрует по `networkId` и разбирает `reader[0]` (первый столбец — GUID) как `double` → `FormatException`.
- `GetNeuronsIDList` фильтрует нейроны по `networkId`, хотя внешний ключ на слой в остальном коде называется `layerId` ([DBDeleter.cs:34](../NN.Eva/Core/Database/DBDeleter.cs#L34)).
- Даже при верных запросах файл получится нечитаемым. Веса склеиваются **без разделителей** (`neuronDataText += weightList[j]`) и без полей `offsetValue`/`offsetWeight`, которые `FileManager.LoadMemory` ожидает в первых четырёх токенах строки ([NetworkTeacher.cs:611-616](../NN.Eva/Core/NetworkTeacher.cs#L611-L616)). Числа форматируются в текущей культуре, а конкатенация в цикле работает за O(n²).
- Смещения сохраняются в БД (`InsertNeuron`), но не считываются.
- Исключение перехватывается внутри, поэтому `ServiceEvaNN.DBMemoryLoad` всегда возвращает `true`.
- Запросы выполняются по схеме N+1: отдельный запрос на каждый слой и каждый нейрон, каждый — с новым соединением.

### 8.2. Удаление из БД не работает

**Важность: критично.** [DBDeleter.cs:42-57](../NN.Eva/Core/Database/DBDeleter.cs#L42-L57), [Neuron.cs:163-173](../NN.Eva/Core/Neuron.cs#L163-L173), [Layer.cs:189-199](../NN.Eva/Core/Layer.cs#L189-L199), [NeuralNetwork.cs:163-173](../NN.Eva/Core/NeuralNetwork.cs#L163-L173)

- `DeleteFromTable` не вызывает `connection.Open()`, поэтому `ExecuteNonQuery` бросает `InvalidOperationException`. Ошибка логируется, ничего не удаляется, а `ServiceEvaNN.DBMemoryAbort` возвращает `true`. Соединения и команды не освобождаются.
- Лишние запросы: `Neuron.DBMemoryAbort` удаляет веса нейрона `_weights.Length` раз с одним и тем же условием и для каждого нейрона удаляет *все нейроны слоя*; `Layer.DBMemoryAbort` для каждого слоя удаляет *все слои сети*. Пока удаление не работает, каждый такой вызов создаёт отдельный файл в `.logs/errorLogs` (см. 12.2) — на сети с 10 тыс. весов это тысячи файлов.
- `NeuralNetwork.Id` — новый `Guid` при каждом создании объекта, а сеть пересоздаётся после каждого обучения и подсчёта статистики ([NeuralNetwork.cs:11](../NN.Eva/Core/NeuralNetwork.cs#L11), [NetworkTeacher.cs:116](../NN.Eva/Core/NetworkTeacher.cs#L116), [NetworkTeacher.cs:395](../NN.Eva/Core/NetworkTeacher.cs#L395)). «Отменить сохранение» можно только до первого переобучения или перезагрузки сети, и связь с конкретной записью в БД неочевидна.

### 8.3. Сохранение в БД: запрос и соединение на каждый вес, без транзакции

**Важность: средняя.** [Neuron.cs:151-161](../NN.Eva/Core/Neuron.cs#L151-L161), [DBInserter.cs:95-127](../NN.Eva/Core/Database/DBInserter.cs#L95-L127)

Каждая строка — отдельный `INSERT` с открытием и закрытием соединения: для сети на 100 тыс. весов это 100 тыс. обращений к серверу. Транзакции нет, поэтому сбой посередине оставляет частично сохранённую сеть. При недоступной БД каждая строка пишет ошибку в отдельный файл.

Схема «строка на вес» хранит в каждой строке три GUID — больше 100 байт служебных данных на 8-байтовый `double`.

**Что сделать:** хранить сериализованную модель как BLOB с метаданными в отдельных столбцах. Если построчная схема нужна — одна транзакция, многострочные `INSERT` пакетами или `MySqlBulkLoader`.

### 8.4. Прочее

**Важность: средняя.**

- Схема БД (DDL) не хранится в репозитории, а `INSERT ... VALUES(...)` без списка столбцов ломается при любом изменении схемы.
- `SELECT *` с позиционным доступом `reader[0]`.
- Дата собирается строкой без ведущих нулей и в локальном времени ([DBInserter.cs:31-32](../NN.Eva/Core/Database/DBInserter.cs#L31-L32)). Нужно передавать `DateTime` в UTC параметром.
- `userId` извлекается из пути к папке памяти ([NetworkTeacher.cs:514-526](../NN.Eva/Core/NetworkTeacher.cs#L514-L526)) — скрытое соглашение. Передавать явно.
- Три копии `GetNewDBConnection`. При ошибке создания соединения возвращается `null`, и дальше возникает `NullReferenceException`.

---

## 9. Безопасность и зависимости

### 9.1. SQL-инъекция и строка подключения

**Важность: критично.** [DBInserter.cs:34-35](../NN.Eva/Core/Database/DBInserter.cs#L34-L35), [DBInserter.cs:50-51](../NN.Eva/Core/Database/DBInserter.cs#L50-L51), [DBInserter.cs:67-69](../NN.Eva/Core/Database/DBInserter.cs#L67-L69), [DBInserter.cs:83-85](../NN.Eva/Core/Database/DBInserter.cs#L83-L85), [DBSelector.cs:25](../NN.Eva/Core/Database/DBSelector.cs#L25), [DBSelector.cs:55](../NN.Eva/Core/Database/DBSelector.cs#L55), [DBSelector.cs:85](../NN.Eva/Core/Database/DBSelector.cs#L85), [DBDeleter.cs:46](../NN.Eva/Core/Database/DBDeleter.cs#L46), [DatabaseConfigurator.cs:9](../NN.Eva/Services/Database/DatabaseConfigurator.cs#L9)

Все запросы собираются конкатенацией строк. Параметр `networkStructureInfo` публичного метода `ServiceEvaNN.BackupMemory` попадает в SQL как есть: значение вида `x'); DROP TABLE networks; -- ` выполнит произвольный SQL (Connector/NET по умолчанию разрешает несколько операторов в одной команде). Имя БД из `DatabaseConfig.Database` тоже подставляется в текст запроса. Строка подключения собирается конкатенацией: пароль, содержащий `;`, ломает её или подменяет параметры подключения.

**Что сделать** (имена столбцов условные — схемы в репозитории нет):

```csharp
var csb = new MySqlConnectionStringBuilder
{
    Server = config.Server, Database = config.Database,
    UserID = config.UID, Password = config.Password
};

using var connection = new MySqlConnection(csb.ConnectionString);
connection.Open();
using var transaction = connection.BeginTransaction();
using var command = new MySqlCommand(
    "INSERT INTO networks (id, user_id, saved_at, structure, iterations) " +
    "VALUES (@id, @userId, @savedAt, @structure, @iterations)",
    connection, transaction);
command.Parameters.AddWithValue("@id", id);
command.Parameters.AddWithValue("@structure", networkStructureInfo);
// ...
command.ExecuteNonQuery();
transaction.Commit();
```

Имя БД задаётся в строке подключения, а не в тексте запроса.

### 9.2. Уязвимые зависимости

**Важность: критично.** Результат `dotnet list package --vulnerable --include-transitive`:

| TFM | Пакет | Версия | Откуда | Уровень | Бюллетени |
|---|---|---|---|---|---|
| netstandard2.0 | System.Drawing.Common | 5.0.2 | прямая зависимость | Critical | GHSA-rxg9-xrhp-64gj |
| netstandard2.0 | SSH.NET | 2016.1.0 | через MySql.Data 8.0.21 | Moderate, High ×2 | GHSA-72p8-v4hg-v45p, GHSA-q939-rpr3-3284, GHSA-mggc-4xg6-vcxf |
| net6.0 | System.Text.Json | 7.0.1 | через MySql.Data 8.0.33 | High | GHSA-hh2w-p6rv-4g7w |

Эти версии получают все потребители пакета NN.Eva, даже не пользующиеся БД и отчётами.

### 9.3. Точные версии зависимостей в библиотеке

**Важность: высокая.** [NN.Eva.csproj:16-29](../NN.Eva/NN.Eva.csproj#L16-L29)

`[8.0.21]`, `[5.0.2]` и т. п. попадают в nuspec пакета как ограничение «ровно эта версия». Потребитель не может подтянуть исправленную версию без конфликта и предупреждений NU1608, т. е. не может сам закрыть уязвимости из 9.2. В библиотеке принято указывать минимальную версию (`8.0.33` без скобок).

### 9.4. Тяжёлые и платформенные зависимости в ядре

**Важность: средняя.**

Для `netstandard2.0` граф зависимостей — 73 пакета (BouncyCastle, Google.Protobuf, SSH.NET, K4os.* и др.). Почти всё это нужно ради необязательных функций: MySQL (бэкап), System.Drawing (картинка отчёта), System.Management (имя процессора в логе).

**Что сделать:** вынести в отдельные пакеты (`NN.Eva.Storage.MySql`, `NN.Eva.Reports`) или заменить: отчёт — CSV/SVG/HTML, сведения о системе — `RuntimeInformation`.

### 9.5. Устаревшие целевые платформы

**Важность: средняя.**

`net6.0` вне поддержки с ноября 2024 года (NETSDK1138 при сборке), тестовый проект нацелен на `netcoreapp3.1` (вне поддержки с декабря 2022 года). Поддержка .NET 8 закончилась в ноябре 2026 года; актуальная LTS-версия — .NET 10.

**Что сделать:** `netstandard2.0` (если нужна совместимость с .NET Framework и Unity) + `net10.0`; тесты и примеры — `net10.0`.

---

## 10. Кроссплатформенность

### 10.1. Разделитель путей `\`

**Важность: высокая.** [SingleNetworkTeacher.cs:206](../NN.Eva/Core/SingleNetworkTeacher.cs#L206), [SingleNetworkTeacher.cs:235](../NN.Eva/Core/SingleNetworkTeacher.cs#L235), [Logger.cs:10](../NN.Eva/Services/Logger.cs#L10), [Logger.cs:12](../NN.Eva/Services/Logger.cs#L12)

На Linux и macOS `\` — обычный символ имени файла. RProp и ParallelRProp сохраняют результат в файл с именем `Memory\memory.txt` в текущем каталоге, а загружают сеть из `Memory/memory.txt` — обученная сеть «пропадает», и следующая порция обучения начинается с исходных весов. Логи пишутся в каталог с именем `.logs\trainingLogs`. В остальных местах пути склеиваются через `"//"` — это работает, но хрупко.

**Что сделать:** везде `Path.Combine`.

### 10.2. API только для Windows

**Важность: высокая.** [Logger.cs:46-58](../NN.Eva/Services/Logger.cs#L46-L58), [DatasetChecker.cs:161-199](../NN.Eva/Services/DatasetChecker.cs#L161-L199)

Компилятор выдаёт 11 предупреждений CA1416: `System.Management` (WMI) и `System.Drawing` в .NET 6+ работают только на Windows. `Logger.LogTrainingResults` вызывается внутри `try` метода `TrainNet` при `printLearnStatistic = true`. На Linux и macOS `PlatformNotSupportedException` перехватывается, и успешное обучение завершается сообщением `Network training error!`.

На Windows эта часть лога тоже не работает: `new ManagementClass("Win32_Processor").Properties` описывает *класс* WMI, значения свойств там `null`. Поэтому в лог всегда пишется `Name: -` и `CurrentClockSpeed: -` (проверено; реальные значения возвращает `GetInstances()`). Объект `ManagementClass` не освобождается.

**Что сделать:** `RuntimeInformation.OSDescription`, `RuntimeInformation.ProcessArchitecture`, `Environment.ProcessorCount` — кроссплатформенно и без зависимостей.

### 10.3. Изменение приоритета процесса

**Важность: средняя.** [ServiceEvaNN.cs:89-90](../NN.Eva/ServiceEvaNN.cs#L89-L90), [ServiceEvaRL.cs:123-124](../NN.Eva.RL/ServiceEvaRL.cs#L123-L124)

Библиотека меняет приоритет *всего* процесса-хоста и не восстанавливает его, а в RL делает это на каждом тике. На Linux повышение приоритета без прав бросает `Win32Exception`. Объект `Process` не освобождается. Приоритет — ответственность приложения; параметр лучше удалить.

---

## 11. Архитектура и дизайн API

### 11.1. Три независимые реализации одной сети

**Важность: высокая.**

`Neuron/Layer/NeuralNetwork` (BProp), `NeuronRProp/LayerRProp/NeuralNetworkRProp` (RProp) и `NeuronGeneticAlg/LayerGeneticAlg/NeuralNetworkGeneticAlg` (ГА) по-своему считают прямой проход, смещение (см. 4.4) и функции активации. Каждое исправление приходится делать трижды, а обмен между алгоритмами идёт через текстовый файл.

**Что сделать:** одна модель (слои с матрицей весов и вектором смещений, функция активации на слой) и подключаемые алгоритмы обучения: `IOptimizer` для SGD, RProp и др.; ГА — отдельный тренер, работающий с плоским вектором параметров модели. Подробнее — в [IMPROVEMENTS.md](IMPROVEMENTS.md).

### 11.2. Глобальное статическое состояние и файловая архитектура

**Важность: высокая.** [FileManager.cs:11-38](../NN.Eva/Services/FileManager.cs#L11-L38), [Logger.cs:8-12](../NN.Eva/Services/Logger.cs#L8-L12)

- `FileManager.MemoryFolderPath` и `DefaultMemoryFilePath` — публичные статические поля, которые перезаписывает каждый `CreateNetwork` и `CreateAgent`. Два экземпляра `ServiceEvaNN` (или `ServiceEvaNN` + `ServiceEvaRL`) в одном процессе мешают друг другу: проверки, сохранение RProp и ГА, перезагрузка после обучения идут в папку последнего созданного экземпляра.
- Источников истины для папки памяти два: `memoryFolderName` в `CreateNetwork` (глобальный путь) и `TrainingConfiguration.MemoryFolder` (туда сохраняет BProp, [SingleNetworkTeacher.cs:66](../NN.Eva/Core/SingleNetworkTeacher.cs#L66)). Если они различаются, BProp сохраняет в одну папку, а сеть перечитывается из другой ([NetworkTeacher.cs:395](../NN.Eva/Core/NetworkTeacher.cs#L395), [FileManager.cs:141-147](../NN.Eva/Services/FileManager.cs#L141-L147)). ГА при сохранении игнорирует переданный `memoryPath` ([GeneticAlgorithmTeacher.cs:353-356](../NN.Eva/Core/GeneticAlgorithm/GeneticAlgorithmTeacher.cs#L353-L356), [FileManager.cs:256-264](../NN.Eva/Services/FileManager.cs#L256-L264)).
- Без файловой системы сеть нельзя ни создать, ни обучить, ни использовать. Имена `memoryClear.txt` и `memory.txt` зашиты в код — в том числе в конструкторах `NetworksTeacher` и `RLManager`, в обход параметра `defaultMemoryFilePath`.

**Что сделать:** модель живёт в памяти; явные `Save`/`Load` в `Stream` или файл; никаких изменяемых статических полей; пути — параметры экземпляра.

### 11.3. Дублирование кода

**Важность: средняя.**

- `RLManager` повторяет большую часть `NetworksTeacher`: конструкторы, разбиение на порции, `Wait`, `CheckMemory`, `BackupMemory`, все методы БД вместе с их ошибками. `ServiceEvaRL` повторяет `ServiceEvaNN`.
- Продублированы: `FileManager.LoadMemory` (×2), `LoadWholeMemoryFile` (в `FileManager` и `MemoryChecker`), `GetNewDBConnection` (×3), пары `Handle`/`HandleUnsafe` (×2), `StartSavedTraining`/`StartUnsafeTraining`, `SavedTrainingBProp`/`UnsafeTrainingBProp`, `GenerateWeightsVector`/`GenerateEmptyWeightsVector`, пары конструкторов в `NeuralNetwork` и `Layer`.

### 11.4. Слои и зависимости

**Важность: средняя.**

- В `Models` есть логика, зависящая от `Core` и `Services`: `FitnessFunction` прогоняет сеть и пишет в `Logger`.
- Базовая модель `NetworkStructure` зависит от RL-моделей. Её «RL-конструкторы» оставляют `NeuronsByLayers = null`, а второй из них избыточен: тип-наследник подходит и к первому ([NetworkStructure.cs:15-23](../NN.Eva/Models/NetworkStructure.cs#L15-L23)).
- RL-модели лежат в основном пакете, хотя RL — отдельный проект; работа с БД находится в `Core`.

### 11.5. Публичная поверхность API

**Важность: средняя.**

- Все 52 типа в `NN.Eva` и `NN.Eva.RL` публичные: внутренние тренеры, сервисы, методы расширения (`CloneGeneration`, `SwapItems`, `ConcatArray` попадают в IntelliSense потребителя). Всё, что не предназначено пользователю, должно быть `internal`.
- `TrainObject` — изменяемая структура с публичными полями `_content` и `_vectorValues`.
- `NetworkStructure` не валидируется: пустые и отрицательные размеры слоёв, `null`.
- `CloneGeneration` делает поверхностную копию, хотя называется «Clone».
- «Безопасный» и «небезопасный» режимы обучения усложняют API без выгоды. Датасеты и так проверяются перед обучением, проверка длины на каждом примере ничтожна по стоимости, а предупреждение о «небезопасном режиме» пишется в лог ошибок.
- Нет `CancellationToken`, сообщений о прогрессе и асинхронности: `Train` блокирует поток до конца обучения.

### 11.6. Мёртвый код

**Важность: низкая.**

`ActivationTangent`; `ActivationLayerRProp.SetActivationFunction`; `MultiThreadNeuralNetworkRProp.Reset`; `Generator.CalcTotalIterations` и счётчик `iteration`; `ServiceWeightsGenerator.GenerateDefaultMemory`; `ErrorType.HandleError` и `ErrorType.MemoryGenerateError`; приватные конструкторы `Layer()` и `Neuron()`; закомментированный код ([GeneticAlgorithmTeacher.cs:104](../NN.Eva/Core/GeneticAlgorithm/GeneticAlgorithmTeacher.cs#L104)); перечисление `ActivationFunction` (см. 4.3); неиспользуемый результат `Neuron.CalcErrorForHiddenNeuron`.

---

## 12. Обработка ошибок и логирование

### 12.1. Ошибки проглатываются

**Важность: высокая.** Например: [ServiceEvaNN.cs:35-38](../NN.Eva/ServiceEvaNN.cs#L35-L38), [ServiceEvaNN.cs:119-122](../NN.Eva/ServiceEvaNN.cs#L119-L122), [ServiceEvaNN.cs:168-171](../NN.Eva/ServiceEvaNN.cs#L168-L171), [ServiceEvaNN.cs:193-196](../NN.Eva/ServiceEvaNN.cs#L193-L196), [ServiceEvaNN.cs:220-223](../NN.Eva/ServiceEvaNN.cs#L220-L223), [FileManager.cs:185-189](../NN.Eva/Services/FileManager.cs#L185-L189), [FileManager.cs:327-330](../NN.Eva/Services/FileManager.cs#L327-L330), [MemoryChecker.cs:44-47](../NN.Eva/Services/MemoryChecker.cs#L44-L47), [Logger.cs:187](../NN.Eva/Services/Logger.cs#L187)

`catch { return false; }` и `catch { return null; }` скрывают причину сбоя от вызывающего кода. Внутренние методы сами перехватывают и логируют исключения, поэтому внешние `bool` в ряде случаев всегда `true` (8.1, 8.2). Конструкторы `NetworksTeacher` и `RLManager` при ошибке пишут в лог и выходят, оставляя `_net == null`: `CreateNetwork` возвращает `true`, а следующий `Handle` вернёт `null` ([NetworkTeacher.cs:40-54](../NN.Eva/Core/NetworkTeacher.cs#L40-L54)).

**Что сделать:** исключения конкретных типов (`InvalidDataException`, `ArgumentException`, собственный базовый тип библиотеки) или явный результат с причиной (`TrainingResult`); методы `TryXxx` там, где сбой — ожидаемая ситуация.

### 12.2. Логгер

**Важность: средняя.** [Logger.cs](../NN.Eva/Services/Logger.cs)

- Каждое сообщение пишется в отдельный файл ([Logger.cs:169-174](../NN.Eva/Services/Logger.cs#L169-L174)): при недоступной БД или ошибке в цикле создаются тысячи файлов.
- Пишется только `ex.Message`, без стека и внутренних исключений ([Logger.cs:71](../NN.Eva/Services/Logger.cs#L71)).
- `GetErrorTextByType` и `GetWarningTextByType` печатают в консоль и меняют её цвет — побочный эффект в методе-«получателе».
- Предупреждения пишутся в каталог ошибок, первая генерация памяти помечается как `[ERROR]`.
- Каталоги логов задаются относительно текущего каталога процесса и с `\` (см. 10.1).
- Логирование нельзя отключить, перенаправить или ограничить уровнем.

**Что сделать:** зависеть только от `Microsoft.Extensions.Logging.Abstractions` (`ILogger`, по умолчанию `NullLogger`); файлы пусть пишет приложение.

### 12.3. Библиотека пишет в консоль и в файлы

**Важность: средняя.**

`Console.WriteLine` и смена `Console.ForegroundColor` встречаются повсюду. Отчёты и логи создаются в текущем каталоге ([NetworkTeacher.cs:291](../NN.Eva/Core/NetworkTeacher.cs#L291), [DatasetChecker.cs:146-158](../NN.Eva/Services/DatasetChecker.cs#L146-L158)). Для GUI, сервисов и тестов это шум и неожиданные файлы. Консольный вывод должен быть опциональным — через логгер или колбэк.

### 12.4. Прочее

**Важность: низкая.**

- `throw ex;` теряет стек вызовов ([ServiceEvaRL.cs:136](../NN.Eva.RL/ServiceEvaRL.cs#L136), [RLManager.cs:103](../NN.Eva.RL/Services/RLManager.cs#L103)); сами блоки `catch (Exception ex) { throw ex; }` не нужны.
- `throw new Exception(...)` с общим типом ([ServiceEvaRL.cs:115](../NN.Eva.RL/ServiceEvaRL.cs#L115), [ServiceEvaRL.cs:152](../NN.Eva.RL/ServiceEvaRL.cs#L152), [RLManager.cs:217](../NN.Eva.RL/Services/RLManager.cs#L217)).
- `ref string errorText` и `ref string errorMessage` с маркером `"no_errors"` вместо исключений или результата через `out` ([NeuralNetwork.cs:57](../NN.Eva/Core/NeuralNetwork.cs#L57), [DatasetChecker.cs:70](../NN.Eva/Services/DatasetChecker.cs#L70), [DatasetChecker.cs:92](../NN.Eva/Services/DatasetChecker.cs#L92)).

---

## 13. Модуль RL

### 13.1. Ошибки

**Важность: средняя.**

- **Инференс требует `FailureEnvironment`.** В `UseAgent` сначала вычисляется `SequenceEqual(CurrentEnvironment, FailureEnvironment)`, а уже потом проверяется `withTraining`. Если `FailureEnvironment == null`, бросается `ArgumentNullException`, исключение перехватывается, и агент молча возвращает нулевые Q-значения ([RLManager.cs:94-95](../NN.Eva.RL/Services/RLManager.cs#L94-L95), [RLManager.cs:111-115](../NN.Eva.RL/Services/RLManager.cs#L111-L115)). Нужно проверять `withTraining &&` первым.
- **Исследование портит обучающие цели.** `GreedyChance` по смыслу — ε, вероятность *случайного* действия. Метод меняет Q-значения местами, чтобы случайное действие выглядело лучшим, и сохраняет подменённый вектор в «хвост» как цель обучения ([RLManager.cs:143-152](../NN.Eva.RL/Services/RLManager.cs#L143-L152), [RLManager.cs:191-208](../NN.Eva.RL/Services/RLManager.cs#L191-L208)). Вызывающий код тоже получает фальшивые Q-значения.
- `CheckMemory` у агента, созданного без `TrainingConfigurationLite`, падает с `NullReferenceException`, поэтому `BackupMemory` у такого агента всегда возвращает `false` ([RLManager.cs:392-394](../NN.Eva.RL/Services/RLManager.cs#L392-L394)).
- Если `Handle` вернул `null` (длина входа не совпала), обращение `[0]` бросает `NullReferenceException`; `UseAgent` перехватывает его и возвращает нулевые Q-значения. Проверка `handlingErrorText` после цикла в этом случае недостижима ([RLManager.cs:128-134](../NN.Eva.RL/Services/RLManager.cs#L128-L134)).
- `new Random()` создаётся на каждый вызов ([RLManager.cs:193](../NN.Eva.RL/Services/RLManager.cs#L193)).

### 13.2. Алгоритм

**Важность: средняя.**

Реализован не Q-learning в стандартном смысле: нет коэффициента дисконтирования γ, нет TD-цели `r + γ·max Q(s′, a′)`, нет целевой сети и буфера воспроизведения со случайной выборкой. Подкрепление эвристическое: при «провале» к Q-значению выбранного действия на последних шагах (`MainTail`) прибавляется `NegativePrice`, на более ранних (`FantomTail`) — `PositivePrice`, с обрезкой в [0, 1]. Успех обучение не запускает. Это стоит явно описать в документации; направления развития — в [IMPROVEMENTS.md](IMPROVEMENTS.md).

### 13.3. Производительность тика

**Важность: средняя.**

- `TrainingTick` на каждом шаге полностью разбирает и проверяет файл памяти (`CheckMemory`) ([ServiceEvaRL.cs:126](../NN.Eva.RL/ServiceEvaRL.cs#L126)) и печатает время в консоль.
- Для выбора действия выполняется N прямых проходов — по одному на действие, с его one-hot-кодом во входе, — и N аллокаций `ConcatArray` ([RLManager.cs:123-129](../NN.Eva.RL/Services/RLManager.cs#L123-L129)). Стандартная архитектура — один проход с N выходами.
- «Хвосты» хранятся в `List` с `RemoveAt(0)` за O(n) ([RLManager.cs:164](../NN.Eva.RL/Services/RLManager.cs#L164), [RLManager.cs:168](../NN.Eva.RL/Services/RLManager.cs#L168)); подойдут `Queue<T>` или кольцевой буфер.
- После переобучения память сохраняется дважды: в `SingleNetworkTeacher` и в `HandleAgentFailure` ([RLManager.cs:232](../NN.Eva.RL/Services/RLManager.cs#L232)).
- `FantomTail.Concat(MainTail).ToList()` вычисляется дважды ([RLManager.cs:262-263](../NN.Eva.RL/Services/RLManager.cs#L262-L263)).

### 13.4. Пример BlackJack учит не тому

**Важность: низкая.** [SimulationBlackJack.cs:215-262](../NN.Eva.Test/SimulationExamples/SimulationBlackJack.cs#L215-L262)

- После «выигрыша» (сумма 21) игра не сбрасывается: следующий ход почти наверняка даёт перебор, и агент получает отрицательное подкрепление.
- После «Stop» окружение приравнивается к `FailureEnvironment`, т. е. любое завершение игры, включая выигрыш (сумма больше 15), обрабатывается как провал.
- Сравнение `(int)(x * 100) == (int)(0.21 * 100)` на `double` неустойчиво к погрешности округления.
- Пример не вызывается из `Main`, а цикл обучения не имеет условия выхода.

Это единственный пример RL-API, поэтому его логика должна быть образцовой.

---

## 14. Тесты, сборка, публикация

### 14.1. Тесты

**Важность: высокая.** [UnitTestCore.cs](../NN.Eva.NUnitTest/UnitTestCore.cs), [UnitTestModels.cs](../NN.Eva.NUnitTest/UnitTestModels.cs)

- Из 7 тестов 4 — интеграционные: через файлы, консоль и глобальное состояние. Три «модельных» теста проверяют `Assert.IsNotNull` у только что созданного объекта (для `struct` — всегда истина) и ничего не проверяют.
- `TestGeneticAlg` **падает** (см. 4.5).
- `TestRProp` и `TestParallelRProp` используют одну папку `MemoryRProp`, а все тесты разделяют статическое состояние `FileManager`: результат зависит от порядка, параллельный запуск невозможен.
- Тесты недетерминированы: случайная инициализация без seed, допуски 0,15–0,3.
- Тесты маскируют ошибки: 3.1 не видна из-за `printLearnStatistic: true`.
- Нет тестов на: численную проверку градиента, производные функций активации, формат памяти (запись → чтение), разбор датасетов, разбиение выборки, RL, генерацию SQL, статистику обучения.

### 14.2. Устаревшая инфраструктура тестов

**Важность: средняя.** [NN.Eva.NUnitTest.csproj](../NN.Eva.NUnitTest/NN.Eva.NUnitTest.csproj)

`netcoreapp3.1`, NUnit 3.12.0, NUnit3TestAdapter 3.15.1, Microsoft.NET.Test.Sdk 16.4.0. В проекте остался мусор: `<None Remove="UnitTestCore.cs~RF72c29a9b.TMP" />` ([NN.Eva.NUnitTest.csproj:9-11](../NN.Eva.NUnitTest/NN.Eva.NUnitTest.csproj#L9-L11)).

### 14.3. Нет CI, README и документации

**Важность: средняя.**

В репозитории нет `README.md`, CHANGELOG, CI (`.github/workflows`) и `.editorconfig`. Консольный пример [Program.cs](../NN.Eva.Test/Program.cs) ссылается на файлы `TrainingSets/inputSets.txt` и `outputSets.txt`, которых в репозитории нет, поэтому пример не запускается «из коробки»; `Console.ReadKey()` вызывается дважды.

### 14.4. Пакет NuGet

**Важность: средняя.** [NN.Eva.csproj](../NN.Eva/NN.Eva.csproj); проверено содержимое собранного `NN.Eva.1.0.3.5.nupkg`.

- Ломающие изменения публичного API выпущены в «ревизионной» версии 1.0.3.4 → 1.0.3.5 (см. 3.2). Четырёхкомпонентная версия не соответствует SemVer.
- В nuspec нет лицензии (в репозитории MIT, но `PackageLicenseExpression` не задан), README, иконки, XML-документации (`GenerateDocumentationFile`), символов и SourceLink.
- Теги перечислены через запятую и с опечаткой `FeedForwad`.
- `GeneratePackageOnBuild` упаковывает пакет при каждой сборке, включая Debug. `Version`, `AssemblyVersion` и `FileVersion` дублируются вручную.
- RL-проект в NuGet не публикуется (метаданных пакета нет) — RL-API доступен только из исходников.

### 14.5. Качество сборки

**Важность: низкая.**

18 предупреждений при сборке. Не включены `Nullable`, анализаторы, `TreatWarningsAsErrors`; нет общего `Directory.Build.props`.

---

## 15. Стиль кода и мелкие замечания

**Важность: низкая.**

- Имя класса не совпадает с именем файла: `NetworksTeacher` в `NetworkTeacher.cs`.
- **Кириллическая «с» в английском слове `cheсking`** в четырёх местах ([NetworkTeacher.cs:196](../NN.Eva/Core/NetworkTeacher.cs#L196), [NetworkTeacher.cs:226](../NN.Eva/Core/NetworkTeacher.cs#L226), [NetworkTeacher.cs:257](../NN.Eva/Core/NetworkTeacher.cs#L257), [RLManager.cs:389](../NN.Eva.RL/Services/RLManager.cs#L389)): поиск по `checking` эти строки не находит.
- Опечатки: «Ицициализация» ([NetworkTeacher.cs:48](../NN.Eva/Core/NetworkTeacher.cs#L48), [RLManager.cs:56](../NN.Eva.RL/Services/RLManager.cs#L56), [RLManager.cs:81](../NN.Eva.RL/Services/RLManager.cs#L81)), `Fantom` (Phantom), `Backuping`, `Concatinate`, `mutlithreaded`, `corrent`, `Chack`, `intialize`, `inputed`, `readedLine`. Слово «Abort» используется в значении «удалить».
- Нарушения соглашений об именовании: приватное поле `Iteration` ([SingleNetworkTeacher.cs:30](../NN.Eva/Core/SingleNetworkTeacher.cs#L30)), `_RLManager`, публичные поля с `_` в `TrainObject`, параметр `RLConfigModel` с именем типа.
- Комментарии написаны вперемешку на русском и английском — стоит выбрать один язык.
- Магические числа: смещения 0,5 и −1, допуск 0,02, затухание 150 000, период вывода 500, параметры ГА, высота картинки 75 px, начальное значение 5,0. Их стоит вынести в именованные константы или конфигурацию.
- `GetMaxIndex` можно записать одним проходом ([RLManager.cs:176-189](../NN.Eva.RL/Services/RLManager.cs#L176-L189)).
- `ArgumentOutOfRangeException(nameof(value), ...)` → `nameof(ValidationSetSize)` ([TrainingConfiguration.cs:36](../NN.Eva/Models/TrainingConfiguration.cs#L36)).

---

## 16. Порядок исправлений

| Этап | Что сделать | Пункты |
|---|---|---|
| 1. Безопасность — сразу | Параметризованные запросы и `MySqlConnectionStringBuilder`; обновить зависимости и убрать точные версии; починить загрузку и удаление в БД или пометить эти методы `[Obsolete]` до переработки | 9.1–9.3, 8.1, 8.2 |
| 2. Корректность обучения | Убрать поток и активное ожидание; исправить гонку ParallelRProp, пороги RProp, перезагрузку сети после ParallelRProp, статистику и метрику, `LastTrainingSuccess`, `MemoryFolder = null`; валидировать параметры | 5.1, 5.2, 6.1, 4.1, 3.1–3.5 |
| 3. Переносимость | `Path.Combine`, `InvariantCulture`, атомарное сохранение; убрать WMI и System.Drawing из ядра, убрать смену приоритета | 7.1, 7.2, 10.1–10.3 |
| 4. Производительность ввода-вывода | Однократная загрузка памяти и датасетов, разбиение через перемешанные индексы, сохранение одним потоком записи | 6.2, 6.3, 6.7 |
| 5. Тесты и CI | Юнит-тесты математики и форматов, детерминированные тесты с seed, CI на Windows и Linux, README | 14.1–14.3 |
| 6. Архитектура (2.0) | Единая модель, `ILogger`, исключения вместо `bool`, отказ от глобального состояния, разделение пакетов | 11.x, 12.x, 9.4 |

Этапы 1–5 можно выпустить в рамках 1.x без изменения API. Этап 6 — основа версии 2.0, см. [IMPROVEMENTS.md](IMPROVEMENTS.md).

---

## Приложение А. Замеры и эксперименты

Среда: Windows 10, 6 ядер / 12 потоков, .NET SDK 10.0.403. Проверочная программа собрана в Release под `net8.0` и использует `net6.0`-сборку библиотеки. Программа обращалась к публичным и защищённым членам классов библиотеки; код библиотеки не менялся.

| Эксперимент | Параметры | Результат |
|---|---|---|
| Гонка ParallelRProp: ошибка эпохи | 20-32-16-1, 4000 примеров, 5 прогонов, сравнение с удвоенной ошибкой RProp | в 1 прогоне из 5 значения разошлись (0,271274 против 0,271256) |
| Гонка ParallelRProp: градиенты | 20-64-32-16-1, 4000 примеров, 5 прогонов | ‖Δg‖/‖g‖: слой 0 — 2,8–3,2%, слой 1 — 4,2–5,0%, слой 2 — ≤ 0,05%, выход — ≤ 0,015%; смен знака — 0 |
| Скорость эпохи | 20-32-16-1, 4000 примеров, среднее по 20 эпохам | RProp — 49,9 мс, ParallelRProp — 8,0 мс |
| Пороги RProp | 20-32-16-1, 2000 примеров | эпохи 30–200: в обе стороны двигались 0 из 49 порогов и 1168 из 1168 весов; к 300-й эпохе шаг всех порогов ≤ 1e-5 |
| Загрузка памяти | 784-256-128-10, 394 нейрона, 4,6 МБ | `new NeuralNetwork` — 2575 мс; однократный разбор — 70 мс; `IsValid` — 308 мс |
| Датасеты | 100 000 строк × 10 признаков | загрузка — 265 мс (0%) и 751 мс (20%); три проверки `DatasetChecker` — 2068 мс |
| Аллокации BProp | 20-32-16-1, 100 000 примеров | 1576 байт на пример, 556 мс |
| WMI | `ManagementClass("Win32_Processor").Properties` | `Name` и `CurrentClockSpeed` равны `null`; `GetInstances()` возвращает реальные значения |
| Тесты | `dotnet test` | 6 из 7; `TestGeneticAlg`: ожидалось 1,0 ± 0,15, получено 0,185; вывод `Percent learned: не число` |
