# Переход с NN.Eva 1.x на 2.0

Руководство для тех, кто использует пакет NN.Eva в своём коде. Версия 2.0 ещё в разработке (план — в [IMPROVEMENTS.md](IMPROVEMENTS.md)). Здесь описано то, что известно уже сейчас: что уйдёт из публичного API, чем это заменить и что можно сделать заранее, оставаясь на 1.x. Документ будет пополняться по мере работы над 2.0.

Всё, что исчезнет в 2.0 и имеет замену, в текущей версии 1.x помечено атрибутом `[Obsolete]`. Компилятор выдаёт предупреждение CS0618 со ссылкой на этот документ. Если в вашей сборке нет таких предупреждений, разделы 2 и 3 и подразделы «Устаревшие методы» разделов 6, 11, 12, 13, 14, 15, 17, 19 и 21 вас не касаются. Классы механики, которые станут `internal` без замены, скрыты из IntelliSense (раздел 2, «Механика библиотеки»).

В 2.0 пакет NN.Eva содержит только новое ядро, а API 1.x переезжает в пакет **NN.Eva.Legacy** с теми же пространствами имён. В 3.0 API 1.x удаляется. Подробнее — в [IMPROVEMENTS.md, 5.5](IMPROVEMENTS.md#55-совместимость-с-1x). Чтобы код на API 1.x работал с 2.0:

- замените ссылку на пакет NN.Eva ссылкой на NN.Eva.Legacy. NN.Eva.Legacy сам ставит NN.Eva той же версии, а NN.Eva.RL — NN.Eva.Legacy, так что ссылку на NN.Eva.RL менять не нужно;
- уберите то, о чём сейчас предупреждает CS0618: устаревшие члены к выпуску 2.0.0 удаляются;
- пересоберите проект. Код 1.x лежит в сборке `NN.Eva.Legacy.dll`, а не `NN.Eva.dll`, поэтому сборки, скомпилированные под 1.x, с 2.0 не работают. Если вы находите типы библиотеки по имени сборки (например, в `Type.GetType` с полным именем или в конфигурации сериализации), замените `NN.Eva` на `NN.Eva.Legacy`.

API 1.x лежит в NN.Eva.Legacy начиная с первой предварительной версии 2.0 (`2.0.0-preview.1`). Устаревшие члены в предварительных версиях пока остаются.

## 1. Методы, изменённые в 1.0.3.5, и `NetworksTeacher.TrainNet`

Последняя версия на nuget.org — 1.0.3.4. В 1.0.3.5 (она есть только в репозитории) часть методов `NetworksTeacher` и `DatasetChecker` удалили или изменили, а у `TrainNet` сменился смысл третьего параметра. С 1.1.0 сигнатуры 1.0.3.4 восстановлены с пометкой `[Obsolete]`, поэтому код, собранный под 1.0.3.4, работает без пересборки (раньше он падал с `MissingMethodException`):

- `NetworksTeacher.TrainNet(config, n, unsafeTrainingMode)`, `PrintLearningStatistic(config, withLogging, elapsedTime)`, `CheckDatasets(inputPath, outputPath, structure)`, `CheckSingleDataset(path, checker, structure, isInput)`;
- `DatasetChecker.CheckInputDataset`, `CheckOutputDataset` и `CheckTrainingSetsCounts` с путями к файлам.

Вызовы `TrainNet` означают то же, что в 1.0.3.4:

```csharp
// 1.0.3.4 и 1.1.0
public void TrainNet(TrainingConfiguration trainingConfig, int iterationsToPause, bool unsafeTrainingMode)

// 1.0.3.5 и 1.1.0 (в 1.0.3.5 printLearnStatistic по умолчанию был true)
public void TrainNet(TrainingConfiguration trainingConfig, int iterationsToPause, bool printLearnStatistic = false, bool unsafeTrainingMode = false)
```

| Вызов | 1.0.3.4 | 1.0.3.5 | 1.1.0 |
|---|---|---|---|
| `TrainNet(config, n)` | без статистики | со статистикой | без статистики |
| `TrainNet(config, n, true)` | небезопасный режим | **со статистикой** | без статистики, параметр игнорируется |
| `TrainNet(config, n, printLearnStatistic: true)` | — | со статистикой | со статистикой |

Небезопасного режима больше нет: длины входов проверяются всегда (раздел 19).

Что сделать: перейдите на `ServiceEvaNN.Train` (раздел 2). Если вы обновлялись с 1.0.3.5 и включали статистику позиционным аргументом `TrainNet(config, n, true)`, передайте его по имени:

```csharp
teacher.TrainNet(config, iterationsToPause: n, printLearnStatistic: true);
```

Порядок параметров у `ServiceEvaNN.Train` другой, поэтому и там лучше передавать их по имени:

```csharp
service.Train(config, printLearnStatistic: false, iterationsToPause: n);
```

## 2. Классы, которые станут внутренними

В 2.0 классы `NetworksTeacher` и `DatasetChecker` станут `internal`. Это внутренняя механика фасада `ServiceEvaNN`, и в 1.0.3.5 их сигнатуры уже менялись без смены основной версии. Работайте через `ServiceEvaNN`.

### `NetworksTeacher`

| Было | Замена |
|---|---|
| `new NetworksTeacher(structure)` после `FileManager.CheckMemoryIntegrity(...)` | `service.CreateNetwork(memoryFolder, structure)` |
| `teacher.TestVectors = FileManager.LoadTestDataset(path)` | `service.CreateNetwork(memoryFolder, structure, testDatasetPath: path)` |
| `teacher.TrainNet(config, n, ...)` | `service.Train(config, iterationsToPause: n, ...)` — перед обучением сам проверяет память и датасеты |
| `teacher.CheckMemory(...)`, `teacher.CheckDatasets(...)`, `teacher.CheckSingleDataset(...)` | Отдельной замены нет: эти проверки выполняет `service.Train` |
| `teacher.CommonTest(...)` | Выполняется в `service.Train` после каждой порции итераций, если задан тестовый датасет |
| `teacher.CalculateStatistic(config)` | `service.CalculateStatistic(config)` |
| `teacher.CheckDatasetsVectorsSimilarity(...)` | `service.CheckDatasetsVectorsSimilarity(...)` (обе перегрузки) |
| `teacher.Handle(data)` | `service.Handle(data)` |
| `teacher.BackupMemory(folder, ...)` | `service.BackupMemory(folder, dbConfig, info)` — каталог бэкапов всегда `.memory_backups` |
| `teacher.DBMemoryAbort(...)`, `teacher.DBMemoryLoad(...)` | `service.DBMemoryAbort(...)`, `service.DBMemoryLoad(...)` |
| `teacher.Iteration` | Замены нет |

### `DatasetChecker`

| Было | Замена |
|---|---|
| `CheckInputDataset`, `CheckOutputDataset`, `CheckTrainingSetsCounts` | Отдельной замены нет: проверки выполняет `service.Train` и печатает их результат |
| `DoSimilarityGraphicReport(...)` | `service.CheckDatasetsVectorsSimilarity(...)`. Имя отчёта выбирается автоматически: `report_dataset_<ticks>` |

В 1.0.3.5 методы `DatasetChecker` стали принимать `TrainingConfiguration` вместо путей к файлам; в 1.1.0 перегрузки с путями вернулись (раздел 1). Если вы перешли на перегрузки с `TrainingConfiguration`, переходите сразу на `ServiceEvaNN`.

### Тренеры, агент и вспомогательные классы

Эти классы тоже помечены `[Obsolete]`: у каждого есть замена в фасадах или в стандартной библиотеке.

| Класс | Замена |
|---|---|
| `SingleNetworkTeacher` | `service.Train(config, ...)`: алгоритм задаёт `TrainingConfiguration.TrainingAlgorithmType` |
| `GeneticAlgorithmTeacher` | `service.Train(config, ...)` с `TrainingAlgorithmType.GeneticAlg` и `TrainingConfiguration.GeneticAlgorithmSettings` |
| `FitnessFunction` | Замены нет: ошибку особи считает генетический алгоритм. Класс больше не пишет в лог: ошибка длины входа даёт `Value = +∞` |
| `RLManager` | `ServiceEvaRL`: `CreateAgent`, `UseAgent`, `TrainingTick`, `BackupMemory`, `DBMemoryAbort`, `DBMemoryLoad` |
| `DatasetGenerator` | Замены нет: `TrainingTick` сам переобучает агента на его истории |
| `CollectionExtension` (`CloneGeneration`, `CloneChromosome`, `SwapItems`) | `new List<T>(list)`, LINQ. `CloneGeneration` теперь копирует и хромосомы, раньше копия была поверхностной |
| `ArrayExtension.ConcatArray` | `first.Concat(second).ToArray()` |

Методы расширения попадали в подсказки IntelliSense для любого `List<double>` и `double[]` в проекте потребителя.

### Механика библиотеки

Классы ниже станут `internal` в 2.0, но в 1.x не помечены `[Obsolete]`. Они скрыты из IntelliSense атрибутом `[EditorBrowsable(EditorBrowsableState.Never)]`, код с ними компилируется без предупреждений. Замены через фасады у них нет: это слои, нейроны и функции активации, из которых собраны сети.

- BProp: `Neuron`, `Layer`.
- RProp: `NeuronRProp`, `LayerRProp`, `ActivationLayerRProp`, `NeuralNetworkRProp`, `MultiThreadNeuralNetworkRProp`.
- Генетический алгоритм: `NeuronGeneticAlg`, `LayerGeneticAlg`, `NeuralNetworkGeneticAlg`.
- Функции активации: `IActivationFunction`, `ActivationSigmoid`, `ActivationHyperbolicTangent`, `ActivationElliott`, `ActivationElliottSymmetric`, `ActivationLinear`, `ActivationSoftPlus`. Функцию выбирает `NetworkStructure.ActivationFunction`.
- База данных: `DBInserter`, `DBDeleter`, `DBSelector`. Сохраняйте и загружайте сеть через `BackupMemory`, `DBMemoryAbort` и `DBMemoryLoad` фасадов.
- Генератор весов: `Generator`. Чистую память создаёт `CreateNetwork` или `ServiceWeightsGenerator.GenerateMemory(dataPath, inputVectorLength, netScheme)`.

`NeuralNetwork`, `MemoryChecker`, `FileManager`, `Logger` и `ServiceWeightsGenerator` пока остаются видимыми: другие разделы этого документа предлагают их методы как замену устаревшим. В 2.0 они остаются публичными в пакете NN.Eva.Legacy, но без устаревших членов ([IMPROVEMENTS.md, 5.5](IMPROVEMENTS.md#55-совместимость-с-1x)).

`ServiceEvaNN` и `ServiceEvaRL` останутся в 2.0 в пакете NN.Eva.Legacy и работают как в 1.x. Они будут помечены `[Obsolete]` и удалены в 3.0. Это даёт время перейти на новый API ядра (набросок — в [IMPROVEMENTS.md, 5.1](IMPROVEMENTS.md#51-целевой-api)).

## 3. Глобальная папка памяти

Раньше путь к папке памяти хранился в общих статических полях. Две сети в одном процессе мешали друг другу: каждая новая сеть перезаписывала путь для всех остальных. Теперь каждая сеть работает со своей папкой — той, что передана в `CreateNetwork` или `CreateAgent`.

| Было | Что изменилось | В 2.0 |
|---|---|---|
| `FileManager.MemoryFolderPath`, `FileManager.DefaultMemoryFilePath` | `[Obsolete]`. Поля заполняются, как раньше, но библиотека их не читает. Публичные методы без параметра папки (`FileManager.LoadMemory`, `new NeuralNetwork(layers, "memory.txt", alpha)` и т. п.) по-прежнему работают с папкой последней созданной сети | Удаляются; модель хранится в памяти, сохранение и загрузка — явные |
| `TrainingConfiguration.MemoryFolder` в `ServiceEvaNN.Train` | Не используется: память загружается из папки, переданной в `CreateNetwork`, и сохраняется туда же. Если в конфигурации явно указана другая папка, пишется предупреждение. Объект конфигурации больше не изменяется | Свойство не нужно для обучения |
| `TrainingConfigurationLite.MemoryFolder` по умолчанию | Было `null`, и обучение не работало. Теперь `"Memory"`; `null`, пустая строка и пробелы тоже дают `"Memory"` | — |
| `TrainingConfiguration.MemoryFolder` в `ServiceEvaRL.CreateAgent` | Это по-прежнему папка памяти агента; если её не задать, используется `"Memory"` | Будет пересмотрено вместе с RL 2.0 |

Что сделать: передавайте в `CreateNetwork` ту папку, в которой хотите хранить память, и не рассчитывайте на `FileManager.MemoryFolderPath`.

## 4. Форматы файлов

### Память (`memory.txt`)

- Числа теперь записываются с десятичной точкой независимо от культуры системы и восстанавливаются без потери точности.
- Файлы прежних версий (с десятичной запятой, формат `ru-RU`) читаются без изменений.
- **Обратной совместимости нет:** версии 1.0.3.5 и раньше не прочитают память, сохранённую новой версией. Если может понадобиться откат, сохраните копию папки памяти до обновления.
- В 2.0 будет новый формат модели. Файлы `memory.txt` будет читать импортёр `LegacyMemoryImporter`, веса при импорте переводятся в `float`.

### Датасеты

По умолчанию формат прежний: столбцы разделены пробелами, первой строки-заголовка нет. Изменения:

- столбцы можно разделять любым числом пробелов и табуляций;
- пустые строки и строки, начинающиеся с `#`, пропускаются;
- сообщение об ошибке содержит номер строки и столбца;
- числа можно писать и с точкой, и с запятой.

Для CSV появились две настройки `TrainingConfiguration`:

```csharp
var config = new TrainingConfiguration
{
    // ...
    DatasetColumnSeparator = ';',   // ',' — числа только с точкой; ';' — с точкой или запятой
    DatasetHasHeader = true         // первая строка с названиями столбцов пропускается
};
```

Ограничения: значения в кавычках и пропуски (пустые значения) не поддерживаются. Пропуск даёт ошибку с номером строки и столбца. Входной и выходной датасеты по-прежнему лежат в двух отдельных файлах. Загрузка CSV с выбором целевых столбцов появится в 2.0.

## 5. Обучение по порциям и проверка параметров

### Неверные параметры — исключение

`ServiceEvaNN.Train`, `NetworksTeacher.TrainNet` и `ServiceEvaRL.CreateAgent` с конфигурацией обучения проверяют параметры до начала работы:

| Параметр | Раньше | Теперь |
|---|---|---|
| `iterationsToPause` равен `0` или меньше `-1` | Обучение зависало, пока не кончалась память | `ArgumentOutOfRangeException` |
| `EndIteration == StartIteration` | Обучение зависало (`iterationsToPause = -1` превращался в `0`) | `ArgumentOutOfRangeException` |
| `EndIteration < StartIteration`, `StartIteration < 0` | Обучение «не удавалось» без объяснения | `ArgumentOutOfRangeException` |
| Конфигурация `null` | `NullReferenceException` | `ArgumentNullException` |

Допустимые значения `iterationsToPause`: положительное число или `-1` (без пауз).

### Паузы не меняют результат

`iterationsToPause` задаёт только паузы для промежуточного теста и вывода прогресса. Раньше на каждой порции RProp и ParallelRProp начинали с начальных шагов, а генетический алгоритм — с новой популяции, поэтому результат зависел от `iterationsToPause`. Теперь они продолжают обучение, и итог совпадает с обучением без пауз. Если вы обучали с паузами, после обновления результат может отличаться от прежнего.

### Логи и отчёты

- Лог обучения теперь называется `.logs/trainingLogs/<EndIteration>_<гггг-ММ-дд>_<чч-мм-сс>.txt` и не перезаписывается при повторном запуске. Раньше он назывался `<EndIteration>.txt`.
- Время обучения выводится в часах без ограничения 24 часами: `25:30:07`.
- Текстовая часть отчёта о похожести векторов (`CheckDatasetsVectorsSimilarity`) описывает, что измерено. Строки нумеруются с 1, числа записываются с точкой. Для датасета из одной строки или со строками разной длины отчёт не создаётся, а причина пишется в лог как ошибка `ReportError` (раздел 22).
- `ServiceEvaNN.Handle` и `ServiceEvaRL.UseAgent` без созданной сети пишут в лог ошибку `OperationWithNonexistentNetwork`, а не `TrainError`.

## 6. Функции активации и смещение

### Выбор функции активации

Появилось свойство `NetworkStructure.ActivationFunction`: `Sigmoid` (по умолчанию, как раньше), `Th` или `SoftPlus`. Функция одна для всех нейронов и одинаково используется в BProp, RProp, ParallelRProp и генетическом алгоритме. Раньше значение выбрать было нельзя: всегда использовалась сигмоида. `Alpha` по-прежнему действует только на сигмоиду.

Файл памяти не хранит функцию активации, как и `Alpha`. Передавайте одну и ту же структуру при каждом создании сети. В 2.0 функция активации будет задаваться для каждого слоя (см. [IMPROVEMENTS.md](IMPROVEMENTS.md)).

### Производные

Исправлены производные `ActivationElliott`, `ActivationElliottSymmetric`, `ActivationHyperbolicTangent` и `ActivationSoftPlus`. Если вы обучали `NeuralNetworkRProp` напрямую с этими функциями, градиент раньше был неверным, и теперь результат обучения будет другим. `Tanh` и `SoftPlus` больше не дают `NaN` и бесконечность на больших входах.

### Смещение

Смещение нейрона теперь одно и то же во всех алгоритмах: `b = offsetValue · offsetWeight` из файла памяти.

| Алгоритм | Раньше | Теперь |
|---|---|---|
| BProp | `b = offsetValue · offsetWeight`, при обучении `offsetWeight` менялся без множителя `offsetValue` | `b` обучается как вес входа, равного 1 |
| RProp | Брал `offsetWeight` и не учитывал `offsetValue`: сеть после BProp (`offsetValue = 0,5`) получала вдвое большее смещение | Читает `b`, как BProp |
| Генетический алгоритм | Смещение — константа `0,5 · (−1)`, сигмоида без `Alpha`. При сохранении все смещения перезаписывались | Смещения входят в хромосому и обучаются; используются `Alpha` и функция активации структуры |

Все алгоритмы сохраняют смещение как `offsetValue = 1`, `offsetWeight = b`. Версии 1.x до этого изменения читают такую запись так же: формат файла не изменился.

Что изменится у вас:

- сеть, обученная BProp и загруженная в RProp, теперь вычисляет ту же функцию, что и в BProp;
- обучение BProp и генетическим алгоритмом с теми же настройками даст другой результат, чем раньше.

### Устаревшие методы

| Было | Почему | Замена |
|---|---|---|
| `FileManager.SaveMemoryFromWeightsAndStructure(...)` | Сохраняет только веса, все смещения записывает как `0,5 · (−1)` | Генетический алгоритм его больше не использует. Сохраняйте сеть методами `SaveMemory` |
| `FileManager.LoadWholeMemoryFile(...)` | Читает только веса, без смещений | Отдельной замены нет |
| `ActivationTangent` | Дублирует `ActivationHyperbolicTangent` и не реализует `IActivationFunction` | `ActivationHyperbolicTangent` |

Все три удаляются в 2.0. Конструкторы `NeuralNetworkGeneticAlg(weights, structure)` и `LayerGeneticAlg(...)` работают как раньше: со смещением `0,5 · (−1)` и сигмоидой без `Alpha`.

## 7. Настройки BProp и начальные веса

### Скорость обучения

Новые свойства `TrainingConfiguration`:

| Свойство | По умолчанию | Смысл |
|---|---|---|
| `LearningRate` | `0.01` | Скорость в начале обучения |
| `LearningRateDecayIterations` | `150000` | Через столько итераций скорость падает в 10 раз; `0` — скорость постоянна |

Формула прежняя — `LearningRate · 0,1^(k / LearningRateDecayIterations)`, но `k` теперь отсчитывается от `StartIteration` этого обучения, а не от нуля. Раньше обучение с `StartIteration = 400000` начиналось со скорости ≈ 2·10⁻⁵, теперь — с `0.01`. Если вы продолжаете обучение и хотите прежнюю малую скорость, задайте `LearningRate` явно.

### Порядок примеров

`ShuffleTrainingSets = true` включает перемешивание обучающих примеров перед каждой итерацией BProp; по умолчанию порядок датасета, как раньше. `ShuffleSeed` делает порядок воспроизводимым. Порядок итерации зависит только от зерна и номера итерации, поэтому паузы (`iterationsToPause`) на результат не влияют. RProp и генетический алгоритм обрабатывают все примеры разом, порядок на них не влияет.

### Начальные веса

Чистая память (`memoryClear.txt`) теперь создаётся по схеме Xavier/Glorot: веса слоя равномерно распределены в `±√(6 / (входы + нейроны))`, смещения равны 0. Раньше веса были в `[−0,5; 0,5)` при любом числе входов, а смещения — `0,5 · (−1)`. Существующие файлы памяти не меняются; новая схема действует для новых сетей и при пересоздании чистой памяти. Веса случайных особей генетического алгоритма тоже создаются по этой схеме.

## 8. Потокобезопасность

Гарантии описаны в XML-комментариях классов:

| Класс | Можно параллельно | Нельзя параллельно |
|---|---|---|
| `ServiceEvaNN` | `Handle` из нескольких потоков, в том числе во время `Train`. Он видит сеть после последней завершённой порции итераций, а не частично изменённые веса. Два вызова `Train` выполняются по очереди | `CreateNetwork` с другими вызовами; `BackupMemory` и `DB*` с `Train` и друг с другом |
| `ServiceEvaRL` | — | Любые вызовы одного экземпляра: `UseAgent` и `TrainingTick` меняют агента |
| `NeuralNetwork` | `Handle`, `HandleUnsafe` (устарел, раздел 19) | `TeachBProp`, `SaveMemory` с чем-либо |
| `NeuralNetworkRProp`, `MultiThreadNeuralNetworkRProp` | `Compute` | `Train`, `SaveMemory` с чем-либо |

Разные экземпляры с разными папками памяти независимы. Консоль и файлы логов общие для всех экземпляров.

Изменения поведения:

- `NeuralNetwork.Handle` и `NeuralNetworkRProp.Compute` больше не сохраняют ответы нейронов (`Neuron.LastAnswer`, `NeuronRProp.Output`). Эти свойства теперь хранят значения последнего прохода обучения.
- `NeuralNetwork.TeachBProp` сам выполняет прямой проход. Раньше он брал ответы предыдущего `Handle`, поэтому вызывать `Handle` перед ним больше не нужно. `NeuralNetwork.CalculateErrors` после `Handle` больше не работает: он использует ответы последнего прохода обучения. Вызывайте `TeachBProp` целиком.
- Сети, загруженные из одной памяти, больше не делят массивы весов. Раньше обучение одной из них меняло и другую.
- Во время `NeuralNetworkRProp.Train` свойство `LayerRProp.Output` возвращает буфер слоя, который перезаписывается каждым примером. Раньше на каждый пример создавался новый массив. Если вы сохраняете `Output`, копируйте его.

## 9. Генетический алгоритм

Алгоритм исправлен, и теперь он обучается: результаты отличаются от прежних (раньше ошибка популяции почти не падала). Каждое поколение каждая особь даёт потомка — кроссовер со случайным партнёром или копию — и потомок мутирует. Из родителей и потомков выживают лучшие и несколько случайных «счастливчиков». Лучшая особь всегда выживает, и в файл памяти сохраняется лучшая за всё обучение.

Параметры задаются новым классом `GeneticAlgorithmSettings` — через `TrainingConfiguration.GeneticAlgorithmSettings` или `GeneticAlgorithmTeacher.Settings`:

| Свойство | По умолчанию | Смысл |
|---|---|---|
| `PopulationSize` | `10` | Размер популяции |
| `RandomChromosomesCount` | `5` | Случайных особей в первой популяции; остальные — сеть из файла памяти |
| `LuckersCount` | `3` | Особей, которые выживают, не попав в число лучших; меньше `PopulationSize` |
| `CrossoverChance` | `0.64` | Вероятность, что потомок — кроссовер, а не копия |
| `GeneMutationChance` | `0.05` | Вероятность мутации гена. Раньше все гены 1% особей |
| `MutationStandardDeviation` | `1.0` | σ гауссова шума мутации. Раньше равномерный шум ±10 |
| `CataclysmPercent` | `0.6` | Доля популяции, которую заменяет «катаклизм»; лучшая особь не заменяется |
| `Seed` | `null` | Зерно случайных чисел; задайте, чтобы результат повторялся |

Другие изменения:

- `FitnessFunction.Value` — ошибка сети, меньше — лучше. Если сеть не обработала данные, значение равно `+∞`, а не `0`. До вызова `CalculateValue` значение тоже `+∞`.
- Длины входов проверяются один раз, до обучения, независимо от `unsafeMode` (раздел 19). При ошибке обучение не выполняется, `LastTrainingSuccess = false`, файл памяти не меняется.
- Вместо строки «Average generation N learning rate» на каждое поколение выводится прогресс с ошибкой лучшей особи (раздел 10).

## 10. Прогресс обучения и вывод в консоль

Новые свойства `TrainingConfiguration`:

| Свойство | По умолчанию | Смысл |
|---|---|---|
| `ProgressReportInterval` | `100` | Отчёт каждые N итераций и на последней итерации; `0` — без отчётов |
| `Progress` | `null` | Получатель отчётов `IProgress<TrainingProgress>`; `null` — печать в консоль |

`TrainingProgress` содержит алгоритм (`Algorithm`), номер завершённой итерации (`Iteration`, от `StartIteration` до `EndIteration − 1`) и ошибку (`Error`). Ошибка — среднее по примерам `½·Σ(ответ − выход)²`, как у `NeuralNetworkRProp.Train`; у ГА — ошибка лучшей особи поколения. В консоль отчёт печатается в прежнем формате `Iteration: N\t Error: E`.

`Progress` вызывается из потока обучения. `System.Progress<T>` передаёт отчёты в контекст синхронизации, где он создан; без контекста — в пул потоков, и тогда отчёты могут прийти не по порядку. Чтобы получать их сразу и по порядку, реализуйте `IProgress<TrainingProgress>` сами.

Что изменилось в выводе:

| Где | Раньше | Теперь |
|---|---|---|
| BProp | Ничего | Каждые `ProgressReportInterval` итераций |
| RProp | Каждая итерация | Каждые `ProgressReportInterval` итераций |
| ParallelRProp | Каждая 500-я итерация | Каждые `ProgressReportInterval` итераций |
| ГА | Каждое поколение | Каждые `ProgressReportInterval` поколений |
| `ServiceEvaRL.TrainingTick` | Проверка памяти и «Time spend» на каждом тике, «Used Greedy Strategy!» | Только сообщения о проблемах |

Если вы разбирали вывод консоли, переходите на `Progress`. Время тика RL измеряйте вокруг вызова `TrainingTick`.

## 11. Сохранение памяти

Все способы сохранения памяти — `NeuralNetwork.SaveMemory`, `NeuralNetworkRProp.SaveMemory`, генетический алгоритм, загрузка из БД, создание чистой памяти, `FileManager.SaveMemoryFromModel` — теперь пишут файл атомарно:

1. Весь файл записывается одним потоком во временный файл `{файл}.tmp` в той же папке и сбрасывается на диск.
2. Временный файл заменяет прежний (`File.Replace`), а прежняя версия остаётся как `{файл}.bak`.

Если запись прервётся исключением или остановкой процесса, прежний файл памяти останется целым. Раньше файл сначала удалялся, а затем дописывался по нейрону, и каждый нейрон открывал файл заново. Формат файла не изменился: содержимое совпадает побайтно.

В папке памяти рядом с `memory.txt` появляется `memory.txt.bak`. Если сохранение прервалось, может остаться и `memory.txt.tmp`; при следующем сохранении он перезаписывается. Чтобы откатить последнее сохранение, переименуйте `.bak` в `memory.txt`.

### Устаревшие методы

| Было | Почему | Замена |
|---|---|---|
| `FileManager.PrepareToSaveMemory(...)`, `FileManager.SaveMemory(...)` | Пишут файл по нейрону, не атомарно | `NeuralNetwork.SaveMemory`, `NeuralNetworkRProp.SaveMemory` |
| `Layer.SaveMemory(...)`, `Neuron.SaveMemory(...)` | Дописывают слой или нейрон в файл, открывая его для каждого нейрона | `NeuralNetwork.SaveMemory` |
| `LayerRProp.SaveMemory(...)`, `NeuronRProp.SaveMemory(...)` | То же | `NeuralNetworkRProp.SaveMemory` |

Они работают как раньше и удаляются в 2.0.

## 12. Проверка памяти

Файл памяти проверяется строго: первая строка (длина входного вектора и число нейронов каждого слоя), строка каждого нейрона, число весов каждого нейрона и отсутствие лишних строк. Сообщение об ошибке называет слой и нейрон.

Что изменилось:

- **Размер файла больше не проверяется.** Раньше память, размер которой отличался от размера чистой памяти больше чем на 50%, считалась неверной: обучение, резервное копирование в БД и шаг RL-агента отказывались работать с ней. Так случалось и с правильной памятью, например с нулевыми весами. Теперь такая память проходит проверку.
- **Неверная память — `InvalidDataException`.** Раньше `MemoryChecker.ReadNetworkMetadata` бросал `NullReferenceException` для пустого файла и `FormatException` для неверного числа, а слой из 0 нейронов принимал. `FileManager.LoadMemory` для отсутствующего нейрона возвращал пустой массив весов, и сеть падала только при вычислении.
- **`MemoryChecker.IsFileNotCorrupted` проверяет весь файл.** Раньше хватало двух значений в каждой строке, и пустой или обрезанный файл считался целым.
- **`MemoryChecker.IsValidQuickCheck` и `IsValid` не бросают исключений** для структуры `null` или структуры без слоёв (`NeuronsByLayers == null`). Структура `null` означает «проверить по первой строке файла». Структура без слоёв не совпадает ни с какой памятью.
- **Сеть проверяет память при создании.** Если память из файла или из БД не совпадает со структурой сети, создание сети бросает `InvalidDataException`.

Если вы ловите `NullReferenceException` или `FormatException` при чтении памяти, ловите `InvalidDataException`. Если вы проверяете результат `LoadMemory` на пустой массив, ловите исключение.

Формат файла не изменился. Версия формата и контрольная сумма появятся в 2.0 (формат v2 в [IMPROVEMENTS.md](IMPROVEMENTS.md#10-хранение-и-обмен-моделями)). От файлов, обрезанных при сохранении, защищает атомарная запись (раздел 11).

### Устаревшие методы

| Было | Почему | Замена |
|---|---|---|
| `FileManager.IsMemoryEqualsDefault(...)` | Сравнивает только размеры файлов (±50%), а не структуру | `MemoryChecker.IsValid` |

Метод работает как раньше и удаляется в 2.0.

## 13. Подготовка папки памяти

Файлы памяти создаются в одном месте — при создании сети или агента (`ServiceEvaNN.CreateNetwork`, `ServiceEvaRL.CreateAgent`). Создаётся папка памяти, генерируется чистая память `.clear/memoryClear.txt`, если её нет, и из неё копируется `memory.txt`, если его нет. Чтение и проверка памяти файлов не создают.

Что изменилось:

- **Первый запуск — не ошибка.** Раньше отсутствие чистой памяти записывалось как ошибка `Memory is missing!`: в консоль выводилось `[ERROR]`, а в `.logs/errorLogs` появлялся файл лога. Теперь память генерируется без сообщений.
- **Структура не читается из консоли.** Раньше, если структура сети не передана (`null`) и чистой памяти нет, генератор спрашивал длину входного вектора и слои в консоли. В сервисе без консоли он зависал или падал с исключением. Теперь создание сети возвращает `false` и пишет ошибку `Memory generate error!` с причиной. Структура, из которой сеть не построить (длина входного вектора не больше 0, нет слоёв, слой из 0 нейронов), теперь отклоняется с ошибкой `MemoryInitializeError` и тогда, когда чистая память уже есть (раздел 21). Раньше это давало исключение или память, которую потом не принимала проверка.
- **`memory.txt` создаётся при создании сети, а не при чтении.** Раньше файл копировался из чистой памяти при первой загрузке сети. Для `ServiceEvaNN` и `ServiceEvaRL` разницы нет: сеть загружается сразу после подготовки папки.
- **`FileManager.LoadMemory(layer, neuron, memoryPath, ...)` и конструкторы с именем файла памяти** (`new NeuralNetwork(layers, "memory.txt", alpha)` и т. п.) не создают файл. Если файла нет, они читают чистую память. Раньше они копировали в него чистую память. Файл появится при первом сохранении.
- **`ServiceWeightsGenerator.GenerateDefaultMemory`** больше не печатает приглашение `Input input-vector length:`: оно ничего не читало.

Если ваш код ждал, что после `LoadMemory` или конструктора с именем файла появится файл памяти, сохраните сеть (`SaveMemory`) или скопируйте `memoryClear.txt` сами. Если вы разбирали логи ошибок на `Memory is missing!`, такого сообщения больше нет.

### Устаревшие методы

| Было | Почему | Замена |
|---|---|---|
| `FileManager.CheckMemoryIntegrity(...)` | Не только проверяет: создаёт папку, генерирует чистую память и `memory.txt`, записывает глобальную папку памяти (раздел 3) | `ServiceEvaNN.CreateNetwork` или `ServiceEvaRL.CreateAgent`; проверка файла без изменений — `MemoryChecker.IsValid` |
| `ServiceWeightsGenerator.GenerateMemory()`, `ServiceWeightsGenerator.GenerateMemory(dataPath)` | Читают структуру сети из консоли | `ServiceWeightsGenerator.GenerateMemory(dataPath, inputVectorLength, netScheme)` |

Методы удаляются в 2.0. `GenerateMemory()` и `GenerateMemory(dataPath)` работают как раньше, но если консольный ввод закрыт (служба, перенаправленный ввод), схема сети не читается и бросается `InvalidOperationException`, а не `NullReferenceException`. `CheckMemoryIntegrity` работает, как описано выше: не читает структуру из консоли, не пишет ошибку при первом запуске и создаёт `memory.txt`.

## 14. Сохранение в базу данных

`ServiceEvaNN.BackupMemory` и `ServiceEvaRL.BackupMemory` с `DatabaseConfig` (и `NeuralNetwork.SaveMemoryToDB`) сохраняют сеть через одно соединение в одной транзакции. Строки вставляются многострочными `INSERT` по 1000 строк. Раньше каждая строка — сеть, слой, нейрон, каждый вес — была отдельным запросом со своим соединением: сеть на 100 тыс. весов — 100 тыс. обращений к серверу.

Что изменилось:

- **Сохраняется вся сеть или ничего.** Раньше сбой посередине оставлял в БД часть сети, а `DBMemoryAbort` удалял эту часть. Теперь транзакция откатывается, и в БД не остаётся ничего.
- **Ошибка сохранения в БД — `false`.** Раньше ошибки только записывались в лог, и `BackupMemory` возвращал `true`. Теперь он возвращает `false`. Локальная копия в `.memory_backups` при этом остаётся. `NeuralNetwork.SaveMemoryToDB` бросает `MySqlException`.
- **Одна ошибка вместо ошибки на каждую строку.** При недоступной БД раньше каждая строка писала отдельный файл в `.logs/errorLogs`.
- **`DBMemoryAbort` удаляет последнюю успешно сохранённую копию.** Если сохранение не удалось, удалять нечего, и отменяется предыдущая копия, как будто неудачной попытки не было.

Схема таблиц и формат строк не изменились: сохранённое раньше загружается как прежде, а новое читают прежние версии. Хранение модели одним BLOB с метаданными — в 2.0 (формат v2 в [IMPROVEMENTS.md](IMPROVEMENTS.md#10-хранение-и-обмен-моделями)).

Настраивать сервер не нужно: один запрос занимает около 150 КБ, это меньше `max_allowed_packet` по умолчанию (4 МБ в MySQL 5.7, 64 МБ в 8.0). Таблицы должны поддерживать транзакции (InnoDB, по умолчанию). В таблицах MyISAM вставленные строки при ошибке не откатываются.

### Устаревшие методы

| Было | Почему | Замена |
|---|---|---|
| `DBInserter.InsertNetwork(...)`, `InsertLayer(...)`, `InsertNeuron(...)`, `InsertWeight(...)` | Соединение на каждую строку, без транзакции, ошибки только в лог | `NeuralNetwork.SaveMemoryToDB` или `BackupMemory` фасада |
| `Layer.SaveMemoryToDB(...)`, `Neuron.SaveMemoryToDB(...)` | Сохраняют слой или нейрон по строке, без транзакции | `NeuralNetwork.SaveMemoryToDB` |

Они работают как раньше и удаляются в 2.0.

## 15. Схема БД, дата и пользователь

Схема таблиц теперь лежит в репозитории: [database/schema.sql](database/schema.sql). Каждый запрос называет свои столбцы: ``INSERT INTO `networks` (`id`, `userId`, ...) VALUES ...``, ``SELECT `id`, `offsetValue`, `offsetWeight` FROM `neurons` ...``. Раньше `INSERT` шёл без списка столбцов, а `SELECT *` читался по номерам столбцов.

Что изменилось:

- **Столбцы ищутся по именам из `schema.sql`.** Раньше база могла называть столбцы как угодно, важны были только их число и порядок. Исключение — столбцы `id`, `networkId`, `layerId` и `neuronId`, которые запросы называли и раньше. Теперь столбцы должны называться так, как в `schema.sql`. Зато можно добавлять в таблицы свои столбцы и менять их порядок. Если в вашей базе столбцы названы иначе, переименуйте их (`ALTER TABLE ... RENAME COLUMN`, в MySQL 5.7 — `CHANGE COLUMN`). Если таблиц ещё нет, выполните `schema.sql`.
- **Дата сохранения (`savingDate`) — в UTC.** Раньше записывалось местное время машины, которая сохраняла сеть. В уже сохранённых строках осталось местное время. Если вы сравниваете даты старых и новых строк, учтите сдвиг часового пояса.
- **Пользователь (`userId`) передаётся явно.** Раньше он извлекался из пути к папке памяти: первая папка с именем-GUID (`Users/{userId}/Memory`), а для других путей записывался `Guid.Empty`.

| Было | Стало |
|---|---|
| `service.BackupMemory(memoryFolder)` | Без изменений, теперь это отдельная перегрузка для локальной копии |
| `service.BackupMemory(memoryFolder, dbConfig)` или `(memoryFolder, dbConfig, info)` | `service.BackupMemory(memoryFolder, dbConfig, userId, info)` |

Новая перегрузка требует `dbConfig`: при `null` она бросает `ArgumentNullException`.

### Устаревшие методы

| Было | Почему | Замена |
|---|---|---|
| `ServiceEvaNN.BackupMemory(memoryFolder, dbConfig, networkStructureInfo)`, то же у `ServiceEvaRL` | `userId` извлекается из пути к папке памяти — скрытое соглашение | `BackupMemory(memoryFolder)` для локальной копии, `BackupMemory(memoryFolder, dbConfig, userId, networkStructureInfo)` для копии в БД |

Перегрузка работает как раньше и удаляется в 2.0. Вызов `BackupMemory(memoryFolder)` с одним аргументом теперь попадает в новую перегрузку и не даёт предупреждения.

## 16. Платформы и зависимости

Пакет собирается для `netstandard2.0` и `net10.0`. Раньше вместо `net10.0` был `net6.0`, поддержка которого закончилась в ноябре 2024 года. Пакет NN.Eva.RL теперь тоже собирается для `netstandard2.0` и `net10.0`; раньше он требовал `netstandard2.1`, поэтому не подключался к проектам на .NET Framework.

| Ваш проект | Какую сборку получает |
|---|---|
| .NET Framework 4.6.1+, Unity, .NET Core 2.x–3.x, .NET 5–9 | `netstandard2.0` |
| .NET 10 и новее | `net10.0` |

Зависимостей у пакета две — MySql.Data и Microsoft.Extensions.Logging.Abstractions (логгер приложения, раздел 22). Пакеты System.Drawing.Common и System.Management удалены. В .NET 6+ они работают только на Windows, а на Linux и macOS отчёт о похожести векторов и лог обучения падали с `PlatformNotSupportedException`. Число пакетов в графе зависимостей уменьшилось с 36 до 26 для `netstandard2.0` и с 34 (`net6.0`) до 12 (`net10.0`); Microsoft.Extensions.Logging.Abstractions добавляет к ним один пакет без своих зависимостей. В 2.0 MySql.Data уходит из NN.Eva вместе с API 1.x в пакет NN.Eva.Legacy, а модели нового ядра хранятся в БД через отдельный пакет ([IMPROVEMENTS.md, раздел 10](IMPROVEMENTS.md#10-хранение-и-обмен-моделями)).

Что изменилось:

- **System.Drawing.Common и System.Management больше не приходят транзитивно.** Если ваш код пользуется ими, а в проект их добавил только NN.Eva, добавьте `PackageReference` сами.
- **Отчёт о похожести векторов работает на любой ОС.** Картинку `.png` пишет сама библиотека: та же картинка, тот же размер и те же цвета, но формат пикселей — RGB без альфа-канала, а не ARGB. Сжатие и размер файла могут немного отличаться от прежних.
- **Сведения о системе в логе обучения.** Вместо строк `OS Version`, `Name: -` и `CurrentClockSpeed: -` пишутся строки `OS: <описание ОС> (<архитектура>)`, `Runtime: <среда выполнения> (<архитектура процесса>)` и, как раньше, `Processors count`. Название и частоту процессора на Windows и раньше не записывали: в лог всегда попадал `-`. Раньше на Linux и macOS запись лога (`printLearnStatistic = true`) бросала исключение, и успешное обучение заканчивалось ошибкой `Network training error!`.

### Пакеты и версии

- **Версии по SemVer.** После 1.0.3.4 выходит 1.1.0: новое API и пометки `[Obsolete]` повышают второе число, исправления — третье, удаление API — первое (2.0). Четырёхкомпонентных версий больше нет.
- **NN.Eva.RL — отдельный пакет NuGet.** Раньше агент был доступен только из исходников. Пакет зависит ровно от той же версии NN.Eva (`[1.1.0]`), потому что пользуется её внутренним API: обновляйте оба пакета вместе.
- **В пакетах есть XML-документация** (подсказки IntelliSense), символы (`.snupkg`) и SourceLink: в отладчике можно зайти в код библиотеки.
- **Совместимость с 1.0.3.4 проверяется при каждой сборке пакета.** Методы, которые 1.0.3.5 удалила, восстановлены (раздел 1).

## 17. Приоритет процесса

Библиотека больше не меняет приоритет процесса. Раньше `ServiceEvaNN.Train` выставлял его при каждом вызове и не восстанавливал, а `ServiceEvaRL.TrainingTick` — на каждом тике. По умолчанию выставлялся `Normal`, поэтому приоритет, заданный приложением, сбрасывался. На Linux повышение приоритета без прав бросало `Win32Exception`.

Если приоритет нужен, задайте его в приложении: `Process.GetCurrentProcess().PriorityClass = ...`.

| Было | Стало |
|---|---|
| `Train(config)`, `Train(config, true)`, `Train(config, iterationsToPause: 10)` | Без изменений, приоритет не меняется |
| `Train(config, print, ProcessPriorityClass.X, ...)` | `Train(config, print, iterationsToPause)` |
| `Train(config, processPriorityClass: ProcessPriorityClass.X)` | Не компилируется: передайте `printLearnStatistic` или уберите аргумент |
| `TrainingTick(model)` | Без изменений, приоритет не меняется |
| `TrainingTick(model, ProcessPriorityClass.X)` | `TrainingTick(model)` |

### Устаревшие методы

| Было | Почему | Замена |
|---|---|---|
| `ServiceEvaNN.Train(trainingConfiguration, printLearnStatistic, processPriorityClass, unsafeTrainingMode, iterationsToPause)` | Приоритет процесса — забота приложения | `Train(trainingConfiguration, printLearnStatistic, iterationsToPause)` |
| `ServiceEvaRL.TrainingTick(workingModel, processPriorityClass)` | То же | `TrainingTick(workingModel)` |

Устаревшие перегрузки удаляются в 2.0. До этого они меняют приоритет только на время вызова, а затем восстанавливают прежний. Если приоритет уже такой, они его не трогают. Если сменить приоритет не удалось, пишется предупреждение `ProcessPriorityNotChanged`, а обучение продолжается.

## 18. Обмен сетью между алгоритмами

BProp, RProp, ParallelRProp и генетический алгоритм теперь передают сеть друг другу в памяти: каждый стартует с текущей сети и возвращает обученную. Раньше RProp и генетический алгоритм читали сеть из `memory.txt`, а обученную сеть BProp и `Handle` получали, перечитав этот файл. `memory.txt` по-прежнему сохраняется после каждого обучения. Числа в файле записываются без потерь, поэтому, если `memory.txt` не меняли после создания сети, результаты обучения не изменились.

Что изменилось:

- **Изменения `memory.txt` после создания сети не подхватываются** — ни ручная правка, ни запись методами `FileManager`. Раньше обучение RProp или генетическим алгоритмом начиналось с содержимого файла, а BProp — с сети в памяти. Теперь все алгоритмы начинают с сети в памяти. Чтобы загрузить изменённый файл, создайте сеть заново (`CreateNetwork`).
- **`DBMemoryLoad` в собственный `memory.txt` сети загружает её сразу.** `Handle` и следующее обучение работают с загруженной памятью. Раньше её подхватывали только RProp и генетический алгоритм, а BProp обучал прежнюю сеть и перезаписывал файл. Если память из БД не подходит к структуре сети, `DBMemoryLoad` возвращает `false`, а сеть остаётся прежней. Файл при этом уже перезаписан, поэтому следующая проверка памяти перед обучением не пройдёт. Загрузка в любой другой файл работает как раньше. `ServiceEvaRL.DBMemoryLoad` теперь делает то же: раньше агент сохранял прежнюю сеть и после следующего переобучения перезаписывал загруженный файл.
- **`SingleNetworkTeacher.Network` после обучения — обученная сеть.** Раньше RProp и генетический алгоритм оставляли `Network` прежним.
- **`NeuralNetwork.SaveMemory` и `NeuralNetworkRProp.SaveMemory` проверяют структуру.** Если переданная структура не совпадает с сетью, они бросают `ArgumentException` и не трогают файл. Раньше они записывали первую строку файла по структуре, а нейроны — по сети, и такой файл не проходил проверку. Со структурой `null` метод сохраняет сеть, раньше он бросал `NullReferenceException`.

## 19. Небезопасный режим обучения

«Небезопасного режима» больше нет. Длины входных векторов проверяются всегда, один раз перед обучением, для всех алгоритмов. Если длина не совпадает со структурой сети, обучение не выполняется: в лог пишется `NonEqualsInputLengths`, `memory.txt` не меняется. Проверка — одно сравнение на пример, она дешевле одной итерации обучения.

Раньше BProp и генетический алгоритм в небезопасном режиме, а RProp и ParallelRProp в любом режиме длины не проверяли. Слишком длинный пример молча обрезался до входа сети, слишком короткий прерывал обучение с ошибкой `TrainError`. Кроме того, при каждом обучении в небезопасном режиме в лог ошибок писалось предупреждение `UsingUnsafeTrainingMode`.

| Было | Стало |
|---|---|
| `Train(config)`, `Train(config, true)`, `Train(config, iterationsToPause: 10)` | Без изменений |
| `Train(config, print, unsafe)`, `Train(config, print, unsafe, n)` | Работают, но устарели: `unsafe` игнорируется. Замена — `Train(config, print, n)` |
| `Train(config, unsafeTrainingMode: true)` — только именованный аргумент без `printLearnStatistic` | **Не компилируется:** уберите аргумент или передайте `printLearnStatistic` |
| `SingleNetworkTeacher.SafeTrainingMode = false` | Игнорируется |
| Предупреждение `UsingUnsafeTrainingMode` в логе | Больше не пишется |

Последняя строка таблицы «Было» — единственный случай, когда код 1.x перестаёт компилироваться. Без этого у `Train` были бы две перегрузки, подходящие к вызову `Train(config)`.

### Устаревшие методы

| Было | Почему | Замена |
|---|---|---|
| `ServiceEvaNN.Train(trainingConfiguration, printLearnStatistic, unsafeTrainingMode, iterationsToPause)` | `unsafeTrainingMode` игнорируется | `Train(trainingConfiguration, printLearnStatistic, iterationsToPause)` |
| `SingleNetworkTeacher.SafeTrainingMode` | Игнорируется | Уберите |
| `GeneticAlgorithmTeacher.StartTraining(iterationCount, unsafeMode, memoryPath)` | `unsafeMode` игнорируется | `StartTraining(iterationCount, memoryPath)` |
| `NeuralNetwork.HandleUnsafe`, `NeuralNetworkGeneticAlg.HandleUnsafe` | Проверка длины ничего не стоит | `Handle(data, ref errorText)` |
| `WarningType.UsingUnsafeTrainingMode` | Больше не пишется | Уберите из обработки логов |

У `NetworksTeacher.TrainNet` и `FitnessFunction.CalculateValue` параметр небезопасного режима тоже игнорируется. Оба класса устарели целиком (раздел 2).

## 20. Отмена обучения

У `TrainingConfiguration` появилось свойство `CancellationToken`. Обучение проверяет его перед каждой итерацией или поколением любого алгоритма и при отмене бросает `OperationCanceledException` из `ServiceEvaNN.Train`. Порция итераций, которая обучалась в момент отмены, не сохраняется: `memory.txt` и сеть, с которой работает `Handle`, остаются такими, какими были после последней завершённой порции (`iterationsToPause`). Без `CancellationToken` обучение идёт как раньше.

```csharp
var cancellation = new CancellationTokenSource();
config.CancellationToken = cancellation.Token;
config.Progress = new Progress<TrainingProgress>(p => label.Text = p.ToString());

// Train блокирует поток: запустите его в фоне, чтобы не блокировать интерфейс
Task training = Task.Run(() => service.Train(config, iterationsToPause: 1000));

// По кнопке «Стоп»:
cancellation.Cancel();
```

Асинхронного метода `TrainAsync` в 1.x нет: обучение — вычисления на процессоре, `Task.Run` даёт то же самое. Асинхронный API появится в ядре 2.0 ([IMPROVEMENTS.md, 5.1](IMPROVEMENTS.md#51-целевой-api)). Сообщения о прогрессе — `TrainingConfiguration.Progress` (раздел 10).

## 21. Модели и проверка структуры сети

**Структура сети проверяется всегда.** `CreateNetwork` и `CreateAgent` возвращают `false` и пишут в лог `MemoryInitializeError` с причиной, если:

- `InputVectorLength` не положительный;
- `NeuronsByLayers` равен `null`, пуст или содержит неположительный размер слоя;
- `Alpha` равен `NaN` или бесконечности;
- `ActivationFunction` не входит в перечисление.

Раньше структура проверялась, только когда чистой памяти ещё не было. Если чистая память уже лежала в папке, сравнивались только размеры, а `Alpha` и `ActivationFunction` не проверялись совсем. Структура `null` по-прежнему допустима, если чистая память есть: размеры берутся из её метаданных.

**`TrainObject`** получил свойства `Content` и `VectorValues`. Публичные поля `_content` и `_vectorValues` изменяемой структуры устарели.

**«RL-конструкторы» `NetworkStructure`** устарели. Они делали базовую модель зависимой от RL-моделей и оставляли `NeuronsByLayers = null`:

```csharp
// Было
var structure = new NetworkStructure(rlConfigModel, inputDataVectorLength) { NeuronsByLayers = new[] { 8, 1 } };

// Стало
var structure = new NetworkStructure
{
    InputVectorLength = rlConfigModel.ActionsCount + inputDataVectorLength,
    NeuronsByLayers = new[] { 8, 1 }
};
```

RL-модели (`RLConfigModel` и другие) останутся в основном пакете до 2.0. Переносить их в `NN.Eva.RL` в 1.x нельзя: тип, перенесённый в другую сборку, ломает уже скомпилированный код потребителя. По той же причине классы работы с БД остаются в `NN.Eva.Core.Database`. В 2.0 и те и другие уходят вместе со всем API 1.x в пакет NN.Eva.Legacy, с теми же пространствами имён ([IMPROVEMENTS.md, 5.5](IMPROVEMENTS.md#55-совместимость-с-1x)).

### Устаревшие методы

| Было | Почему | Замена |
|---|---|---|
| `TrainObject._content`, `TrainObject._vectorValues` | Публичные поля изменяемой структуры | `Content`, `VectorValues` |
| `new NetworkStructure(rlConfigModel, inputDataVectorLength)` (обе перегрузки) | Базовая модель зависит от RL, слои не заданы | Инициализатор объекта, см. выше |
| `ServiceWeightsGenerator.GenerateDefaultMemory(dataPath)` | Структура 3–2–2 не подходит ни к какой конкретной сети, библиотека его не вызывает | `GenerateMemory(dataPath, inputVectorLength, netScheme)` |
| `ActivationLayerRProp.SetActivationFunction` | Библиотека не вызывает | `NetworkStructure.ActivationFunction` при создании сети |
| `MultiThreadNeuralNetworkRProp.Reset(rate)` | Библиотека не вызывает: шаги RProp задаёт конструктор, и они сохраняются между порциями | Уберите |
| `ErrorType.HandleError`, `ErrorType.MemoryMissing` | Библиотека их не пишет | Уберите из обработки логов |

## 22. Логирование и вывод в консоль

Все сообщения библиотеки теперь проходят через класс `Logger`: ошибки, предупреждения, начало и конец обучения, проверки памяти и датасетов, статистика, результаты обучения и прогресс (если не задан `TrainingConfiguration.Progress`). Новое свойство `Logger.Target` типа `Microsoft.Extensions.Logging.ILogger` направляет их в логгер приложения:

```csharp
using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Logging.Abstractions;

// Сообщения NN.Eva идут в логгер приложения:
Logger.Target = loggerFactory.CreateLogger("NN.Eva");

// Библиотека молчит:
Logger.Target = NullLogger.Instance;
```

| Сообщение | Уровень | `EventId` |
|---|---|---|
| Ошибка `ErrorType` | `Error`, исключение передаётся в аргумент `exception` | 1000 + номер `ErrorType`, имя — имя значения |
| Предупреждение `WarningType` | `Warning` | 2000 + номер `WarningType` |
| Проблема, найденная проверкой памяти или датасета; «Training failed!» | `Warning` | 0 |
| Остальное, в том числе результаты обучения одним сообщением `Training results: ...` | `Information` | 0 |

С заданным `Target` библиотека ничего не печатает в консоль и не создаёт файлов в `.logs`, в том числе лог обучения. Текст сообщения — не шаблон: фигурные скобки в путях и датасетах не считаются плейсхолдерами. `Target` — одна настройка на процесс; задайте его при старте приложения. В новом ядре 2.0 логгер — параметр модели ([IMPROVEMENTS.md, раздел 5](IMPROVEMENTS.md#5-этап-1-новое-ядро-20)).

По умолчанию (`Target = null`) сообщения, как раньше, печатаются в консоль, а ошибки, предупреждения и результаты обучения пишутся в `.logs` текущего каталога. Что изменилось:

- **Один файл в день.** Ошибки дня дописываются в `.logs/errorLogs/<гггг-ММ-дд>.txt`. Раньше каждое сообщение создавало новый файл, и при недоступной БД или ошибке в цикле появлялись тысячи файлов. Строка «Error log saved in ...» в консоль больше не выводится.
- **Предупреждения — в `.logs/warningLogs`.** Раньше они писались в каталог ошибок.
- **Исключение записывается целиком**, со стеком и внутренними исключениями. Раньше — только `ex.Message`. Ошибки БД раньше ещё и печатались в консоль второй раз.
- **Сбой записи лога не прерывает операцию.** Если файл нельзя записать (`IOException`, нет прав), сообщение теряется, а обучение или сохранение продолжается.

**Отчёт о похожести векторов.** Новые перегрузки `ServiceEvaNN.CheckDatasetsVectorsSimilarity(inputDatasetFilename, reportFolder)` и `CheckDatasetsVectorsSimilarity(trainConfig, reportFolder)` создают `report_dataset_<ticks>.zip` в указанной папке; прежние перегрузки, как раньше, — в текущем каталоге. Ошибка отчёта пишется в лог как `ReportError` с исключением; раньше в консоль выводилось только `ex.Message`. `DatasetChecker.DoSimilarityGraphicReport` с путём в `reportFilename` раньше клал картинку и текст рядом с папкой отчёта, и они не попадали в архив; теперь они внутри архива.

**Новые значения `ErrorType`:** `MemoryBackupError` (не удалось записать локальную копию памяти) и `ReportError` (не удалось создать отчёт о похожести). Если вы разбираете логи по типу ошибки, добавьте их.

**Новая зависимость** — `Microsoft.Extensions.Logging.Abstractions` 2.1.1 или новее (раздел 16). У пакета нет своих зависимостей, он есть для `netstandard2.0`. Если приложение использует более новую версию, NuGet выберет её.

## 23. Обработка ошибок

Методы фасадов по-прежнему сообщают результат через `bool` и `null`, но причина сбоя теперь всегда попадает в лог, и ровно один раз. Исключения и явный результат с причиной вместо `bool` — в новом ядре 2.0; фасады в NN.Eva.Legacy работают по-прежнему ([IMPROVEMENTS.md, раздел 5](IMPROVEMENTS.md#5-этап-1-новое-ядро-20)).

| Метод | Раньше | Теперь |
|---|---|---|
| `CreateNetwork`, `CreateAgent`: `memory.txt` повреждён или не загрузился | `true`, а затем `Handle` возвращал `null`, `UseAgent` — нули | `false`, причина в логе (`MemoryInitializeError` с исключением). Прежняя сеть экземпляра остаётся |
| `CreateNetwork`, `CreateAgent`: чистая память не совпадает со структурой | `false`, в логе только «Memory initialize error!» | `false`, в логе файл и что именно не совпало |
| `CreateNetwork`, `CreateAgent`: исключение при создании | `false` без лога | `false`, исключение в логе |
| `ServiceEvaNN.Handle`: вход `null` или исключение | `null` без лога | `null`, в логе `NonEqualsInputLengths` или `UnknownError` с исключением |
| `BackupMemory`: не удалось записать локальную копию | `false` без лога | `false`, в логе `MemoryBackupError` с исключением |
| `BackupMemory`, `DBMemoryAbort`, `DBMemoryLoad`: ошибка БД | `false`, текст ошибки в логе и ещё раз в консоли | `false`, исключение в логе один раз (`DBInsertError`, `DBDeleteError`, `DBMemoryLoadError`) |

Если вы проверяли только `CreateNetwork`, ничего менять не нужно: `false` теперь честно означает, что сетью пользоваться нельзя.

Прочее:

- **`ServiceEvaRL.TrainingTick` бросает `InvalidOperationException`** вместо `Exception`, если агент не создан или у него нет конфигурации обучения. Раньше тик бросал исключение и при повреждённом файле памяти; теперь файл на тике не читается (раздел 24). Это наследник `Exception`, поэтому `catch (Exception)` работает как раньше.
- **Стек исключений сохраняется.** Раньше `TrainingTick` и `RLManager.UseAgent` перебрасывали исключение через `throw ex;`, и стек терялся.
- **`ref string errorText` в `NeuralNetwork.Handle` и маркер `"no_errors"` в `DatasetChecker` остаются в 1.x.** Это классы механики: `DatasetChecker` станет внутренним в 2.0 (раздел 2), `NeuralNetwork` скрыт из IntelliSense. Пользуйтесь `ServiceEvaNN.Handle`: при неверной длине входа он возвращает `null` и пишет причину в лог.

## 24. Агент RL

- **Без обучения `FailureEnvironment` не нужен.** `UseAgent` и `TrainingTick` с `FailureEnvironment = null` работают; совпадение с ним проверяется только при обучении. Раньше сравнение с `null` бросало `ArgumentNullException`, исключение перехватывалось, и агент молча возвращал нулевые Q-значения.
- **Исследование не портит цели обучения.** `GreedyChance` — вероятность случайного действия (ε). История агента хранит настоящие Q-значения сети и номер выбранного действия, а дообучение меняет только Q-значение этого действия (`PositivePrice`, `NegativePrice`). Раньше Q-значения менялись местами, чтобы случайное действие выглядело лучшим, и этот подменённый вектор становился целью обучения: сеть учила ложные значения двух действий. Результаты обучения агента будут отличаться от прежних.
- **Что получает вызывающий код при обучении — как раньше.** У выбранного действия наибольшее значение: в возвращаемой копии значения выбранного и лучшего действий поменяны местами. Код, который выбирает действие по максимуму, менять не нужно. Возвращается копия: изменение массива не меняет историю агента.
- **Ошибки не прячутся за нулями.** Если длина `CurrentEnvironment` плюс `ActionsCount` не совпадает со входом сети, `ServiceEvaRL.UseAgent` возвращает `null`, а `TrainingTick` бросает `ArgumentException`; в лог пишется `NonEqualsInputLengths`. Другие ошибки: `UseAgent` возвращает `null`, `TrainingTick` бросает исключение, причина в логе. Раньше в обоих случаях возвращались нулевые Q-значения, неотличимые от ответа агента. Устаревший `RLManager.UseAgent` теперь бросает исключение вместо нулей.
- **`BackupMemory` работает у агента без `TrainingConfigurationLite`.** Раньше проверка памяти падала с `NullReferenceException`, и `BackupMemory` всегда возвращал `false`.
- **Один генератор случайных чисел на агента.** Раньше `new Random()` создавался на каждый вызов, и на .NET Framework вызовы в пределах одного тика системных часов получали одну и ту же последовательность.

Как устроен агент, чему он может научиться и чему нет, описано в [RL.md](RL.md). Это не Q-learning: нет дисконтирования, TD-цели, буфера воспроизведения и сигнала успеха.

Тик обучения:

- **Файл памяти на тике не читается.** Раньше `TrainingTick` на каждом шаге полностью разбирал и проверял `memory.txt`. Агент работает с сетью в памяти, а файл проверяется при загрузке (`CreateAgent`, `DBMemoryLoad`). Если вы меняете `memory.txt` агента во время обучения, агент этого не увидит и перезапишет файл при следующем дообучении. Чтобы загрузить другую память, создайте агента заново.
- **Хвосты обрезаются пачками.** Между провалами `MainTail` может быть длиннее `MainTailMaxLength`, до `MainTailMaxLength + max(64, MainTailMaxLength)` шагов. Перед дообучением хвосты получают те же длины, что и раньше. Если вы читаете `MainTail` между тиками, учтите это.
- **Дообучается копия сети.** Агент берёт её и сохраняет память, только если дообучение удалось. Раньше дообучалась сама сеть агента, и неудачное дообучение оставляло её частично обученной. Память сохранялась ещё раз после дообучения, в том числе неудачного. Неудачное дообучение пишется в лог, тик возвращает `null`, как при удачном.
- **Провал без истории ничего не обучает.** Раньше сеть «обучалась» на пустом наборе и сохранялась. `IterationsDone` теперь растёт только при удачном дообучении.
- **Один входной буфер на решение** вместо двух массивов и `Concat` на каждое действие. Один проход вместо `ActionsCount` — в новом агенте RL на ядре 2.0 ([IMPROVEMENTS.md, раздел 8](IMPROVEMENTS.md#8-этап-4-rl-20)): он меняет структуру сети агента, поэтому агент 1.x остаётся прежним.

**Пример BlackJack** (`NN.Eva.Test`, аргумент `rl`) переписан:

- выигрыш начинает новую игру;
- провал — только проигрыш: перебор или остановка ниже 16;
- суммы считаются в целых очках;
- обучение идёт заданное число игр, затем обученный агент играет без исследования и сравнивается с правилом «брать до 16».

## 25. Что сделать сейчас

1. Соберите проект и просмотрите предупреждения CS0618 о NN.Eva.
2. Если ваш код собирался под 1.0.3.5 из репозитория, проверьте вызовы `TrainNet` с позиционными аргументами (раздел 1).
3. Замените `NetworksTeacher` и `DatasetChecker` на `ServiceEvaNN` (раздел 2).
4. Уберите обращения к `FileManager.MemoryFolderPath` и `DefaultMemoryFilePath` (раздел 3).
5. Сохраните копию папок памяти, если может понадобиться откат на 1.0.3.5 и раньше (раздел 4).
6. Проверьте `iterationsToPause`, `StartIteration` и `EndIteration`, которые передаёте в обучение. Если вы читаете логи обучения по имени, обновите шаблон имени (раздел 5).
7. Если вы сравниваете результаты обучения с прежними версиями, учтите новую трактовку смещения и исправленные производные (раздел 6).
8. Если вы продолжаете обучение BProp с большого `StartIteration`, проверьте скорость обучения (раздел 7).
9. Если вы читаете `Neuron.LastAnswer` или `NeuronRProp.Output` после `Handle`/`Compute`, перейдите на возвращаемое значение (раздел 8).
10. Если вы обучаете генетическим алгоритмом, проверьте результаты заново и при необходимости задайте `GeneticAlgorithmSettings`, в том числе `Seed` для воспроизводимости (раздел 9).
11. Если вы разбираете вывод обучения в консоли, подключите `TrainingConfiguration.Progress` (раздел 10).
12. Если вы сохраняете память по слоям или нейронам, перейдите на `SaveMemory` сети. Если вы обходите файлы папки памяти, учтите файлы `.bak` и `.tmp` (раздел 11).
13. Если вы ловите исключения при чтении памяти или проверяете результат `LoadMemory` на пустой массив, перейдите на `InvalidDataException` (раздел 12).
14. Если вы готовите папку памяти через `FileManager.CheckMemoryIntegrity` или создаёте сеть без структуры, перейдите на `CreateNetwork` или `CreateAgent` и передавайте структуру. Если вы ждёте файл памяти после загрузки сети, сохраните сеть сами (раздел 13).
15. Если вы сохраняете сеть в БД, проверяйте результат `BackupMemory`: теперь он `false`, если сохранить в БД не удалось. Если вы сохраняете слои и нейроны по отдельности, перейдите на `NeuralNetwork.SaveMemoryToDB` (раздел 14).
16. Если вы сохраняете сеть в БД, сверьте имена столбцов с `docs/database/schema.sql`, передавайте `userId` в `BackupMemory` явно и учтите, что `savingDate` теперь в UTC (раздел 15).
17. Если ваш код пользуется System.Drawing.Common или System.Management, а в проект их добавил только NN.Eva, добавьте их сами. Если вы разбираете лог обучения, учтите новые строки о системе (раздел 16).
18. Если вы передаёте `ProcessPriorityClass` в `Train` или `TrainingTick`, задайте приоритет в приложении и уберите этот аргумент (раздел 17).
19. Если вы меняете `memory.txt` после создания сети или загружаете память из БД в файл сети, проверьте, какую сеть вы ожидаете после этого (раздел 18).
20. Уберите `unsafeTrainingMode`, `SafeTrainingMode` и `HandleUnsafe`. Проверьте, что длины входов датасетов совпадают со структурой сети: такой датасет больше не обучается молча (раздел 19).
21. Если обучение нужно останавливать, передайте `TrainingConfiguration.CancellationToken` и запускайте `Train` в `Task.Run` (раздел 20).
22. Проверьте `Alpha` и `ActivationFunction` в структуре сети, замените «RL-конструкторы» `NetworkStructure` инициализатором и поля `TrainObject` — свойствами. Если вы пользуетесь `SingleNetworkTeacher`, `GeneticAlgorithmTeacher`, `RLManager` или методами расширения NN.Eva, перейдите на фасады и LINQ (разделы 2 и 21).
23. Если вы разбираете вывод консоли или файлы `.logs`, подключите логгер приложения через `Logger.Target`. Учтите, что ошибки дня теперь в одном файле, а предупреждения — в `.logs/warningLogs`. Если вы обрабатываете логи по `ErrorType`, добавьте `MemoryBackupError` и `ReportError` (раздел 22).
24. Проверяйте результат `CreateNetwork` и `CreateAgent`: при повреждённой памяти он теперь `false` (раздел 23).
25. Если вы обучаете агента RL, проверьте результаты заново: исследование больше не подменяет цели обучения. Прочитайте [RL.md](RL.md), чтобы понять, подходит ли агент вашей задаче. Не меняйте `memory.txt` агента во время обучения. Проверяйте `null` от `ServiceEvaRL.UseAgent` и ловите исключения `TrainingTick`: вместо нулевых Q-значений теперь сообщается ошибка (раздел 24).
