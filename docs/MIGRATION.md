# Переход с NN.Eva 1.x на 2.0

Руководство для тех, кто использует пакет NN.Eva в своём коде. Версия 2.0 ещё в разработке (план — в [IMPROVEMENTS.md](IMPROVEMENTS.md)). Здесь описано то, что известно уже сейчас: что уйдёт из публичного API, чем это заменить и что можно сделать заранее, оставаясь на 1.x. Документ будет пополняться по мере работы над 2.0.

Всё, что исчезнет в 2.0, в текущей версии 1.x помечено атрибутом `[Obsolete]`. Компилятор выдаёт предупреждение CS0618 со ссылкой на этот документ. Если в вашей сборке нет таких предупреждений, разделы 2 и 3 и подраздел «Устаревшие методы» раздела 6 вас не касаются.

## 1. Ловушка `NetworksTeacher.TrainNet` (с версии 1.0.3.5)

В 1.0.3.5 у метода `TrainNet` изменился смысл третьего параметра:

```csharp
// 1.0.3.4 и раньше
public void TrainNet(TrainingConfiguration trainingConfig, int iterationsToPause, bool unsafeTrainingMode = false)

// 1.0.3.5 и позже
public void TrainNet(TrainingConfiguration trainingConfig, int iterationsToPause, bool printLearnStatistic = true, bool unsafeTrainingMode = false)
```

Старый вызов `TrainNet(config, n, true)` компилируется без ошибок, но теперь он **включает вывод статистики, а не небезопасный режим**. Небезопасный режим при этом выключен.

Что сделать: найдите все вызовы `TrainNet` с тремя и более позиционными аргументами и перейдите на `ServiceEvaNN.Train` (раздел 2). Если пока нужен именно `TrainNet`, укажите аргументы по имени:

```csharp
teacher.TrainNet(config, iterationsToPause: n, printLearnStatistic: false, unsafeTrainingMode: true);
```

Порядок параметров у `ServiceEvaNN.Train` другой, поэтому и там лучше передавать их по имени:

```csharp
service.Train(config, printLearnStatistic: false, unsafeTrainingMode: true, iterationsToPause: n);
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

В 1.0.3.5 методы `DatasetChecker` стали принимать `TrainingConfiguration` вместо путей к файлам. Если вы перешли на эти перегрузки, переходите сразу на `ServiceEvaNN`.

`ServiceEvaNN` и `ServiceEvaRL` останутся в 2.0 как тонкие адаптеры над новым ядром. Они будут помечены `[Obsolete]` и удалены в 3.0. Это даёт время перейти на новый API ядра (набросок — в [IMPROVEMENTS.md, 5.1](IMPROVEMENTS.md#51-целевой-api)).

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
- Текстовая часть отчёта о похожести векторов (`CheckDatasetsVectorsSimilarity`) описывает, что измерено. Строки нумеруются с 1, числа записываются с точкой. Для датасета из одной строки или со строками разной длины отчёт не создаётся, а причина выводится в консоль.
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

## 7. Что сделать сейчас

1. Соберите проект и просмотрите предупреждения CS0618 о NN.Eva.
2. Найдите вызовы `TrainNet` с позиционными аргументами (раздел 1).
3. Замените `NetworksTeacher` и `DatasetChecker` на `ServiceEvaNN` (раздел 2).
4. Уберите обращения к `FileManager.MemoryFolderPath` и `DefaultMemoryFilePath` (раздел 3).
5. Сохраните копию папок памяти, если может понадобиться откат на 1.0.3.5 и раньше (раздел 4).
6. Проверьте `iterationsToPause`, `StartIteration` и `EndIteration`, которые передаёте в обучение. Если вы читаете логи обучения по имени, обновите шаблон имени (раздел 5).
7. Если вы сравниваете результаты обучения с прежними версиями, учтите новую трактовку смещения и исправленные производные (раздел 6).
