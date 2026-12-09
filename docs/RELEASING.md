# Выпуск версии

Инструкция для того, кто выпускает пакеты NN.Eva, NN.Eva.Legacy (с 2.0) и NN.Eva.RL. CI собирает пакеты по тегу, а на nuget.org их загружают вручную: ключ API хранится не в репозитории, а у выпускающего.

## Ветки и версии

| Ветка | Назначение | Версия в [Directory.Build.props](../Directory.Build.props) | Проверка API при упаковке |
|---|---|---|---|
| `master` | Последний выпуск | Как у последнего выпуска | Как у ветки, из которой пришёл выпуск |
| `dev` | Разработка 2.0 | `VersionPrefix` 2.0.0, `VersionSuffix` `preview.N` | Без базовой версии до выхода 2.0.0, потом — с 2.0.0 |
| `release/1.x` | Исправления 1.x | Следующая версия 1.1.x | Базовая версия 1.1.0 |

- Версии — по [SemVer](https://semver.org/lang/ru/): исправление повышает третье число, новое API — второе, удаление API — первое.
- Тег выпуска — `version-X.Y.Z`, например `version-1.1.1` или `version-2.0.0-preview.1`. Тег должен совпадать с версией в Directory.Build.props: иначе CI завершится ошибкой.
- Проверка API (`EnablePackageValidation`) при каждой упаковке сравнивает API для `netstandard2.0` и `net10.0` между собой, а если задана базовая версия (`PackageValidationBaselineVersion` в csproj пакета), — и с ней. Удалённый или изменённый член ломает `dotnet pack`.
- Пакеты зависят друг от друга ровно с той же версией. На `dev` NN.Eva.Legacy зависит от NN.Eva, а NN.Eva.RL — от NN.Eva.Legacy; на `release/1.x` пакета NN.Eva.Legacy нет, и NN.Eva.RL зависит от NN.Eva. Поэтому все пакеты ветки выпускаются вместе и с одной версией.

## Порядок выпуска

### 1. Подготовка

1. В CHANGELOG.md заголовок невыпущенной версии получает дату: `## [1.1.1] — 2027-01-15`.
2. Версия в Directory.Build.props совпадает с выпускаемой. Для предварительной версии на `dev` — `VersionSuffix` `preview.N` с новым N.
3. Изменения слиты через pull request, CI на Windows и Linux зелёный:
   - исправление 1.x — в `release/1.x`;
   - предварительная версия 2.0 — в `dev`;
   - выпуск 2.0.0 — `dev` в `master`.

### 2. Тег

Тег ставится на коммит, который выпускается:

```
git tag version-1.1.1
git push origin version-1.1.1
```

На тег CI собирает и тестирует решение, проверяет, что тег совпадает с версией, и упаковывает пакеты.

### 3. Пакеты из CI

GitHub → Actions → запуск CI для тега → раздел Artifacts → `packages`. В архиве:

- `NN.Eva.X.Y.Z.nupkg` и `NN.Eva.X.Y.Z.snupkg`;
- `NN.Eva.Legacy.X.Y.Z.nupkg` и `NN.Eva.Legacy.X.Y.Z.snupkg` — с 2.0;
- `NN.Eva.RL.X.Y.Z.nupkg` и `NN.Eva.RL.X.Y.Z.snupkg`.

Публикуйте пакеты из артефакта, а не из локальной сборки: он собран на чистой машине из коммита с тегом, без незакоммиченных правок, а SourceLink и пути в символах воспроизводимы. GitHub хранит артефакты 90 дней.

### 4. Проверка перед загрузкой

Опубликованную версию нельзя удалить или заменить — только скрыть. Поэтому пакет проверяется до загрузки: распакуйте архив в папку, например `C:\nneva-packages`, и подключите её к пустому проекту как источник.

```
dotnet new console -o NNEvaCheck
cd NNEvaCheck
dotnet add package NN.Eva.RL --version X.Y.Z --source C:\nneva-packages
dotnet build
```

NN.Eva.RL подтянет остальные пакеты той же версии из той же папки. Удалите папку пакетов из кэша NuGet после проверки (`%USERPROFILE%\.nuget\packages\nn.eva`, `nn.eva.legacy` и `nn.eva.rl`, папки с этой версией), чтобы позже проект не взял локальную копию вместо опубликованной.

### 5. Загрузка на nuget.org

Сначала NN.Eva, затем NN.Eva.Legacy (с 2.0), затем NN.Eva.RL: каждому нужна ровно та же версия предыдущего.

**Через сайт:** nuget.org → Upload → `.nupkg`, затем на той же странице соответствующий `.snupkg`.

**Командой** (из папки с пакетами; `.snupkg` из той же папки отправляется вместе с пакетом):

```
dotnet nuget push NN.Eva.X.Y.Z.nupkg --api-key КЛЮЧ --source https://api.nuget.org/v3/index.json
dotnet nuget push NN.Eva.Legacy.X.Y.Z.nupkg --api-key КЛЮЧ --source https://api.nuget.org/v3/index.json
dotnet nuget push NN.Eva.RL.X.Y.Z.nupkg --api-key КЛЮЧ --source https://api.nuget.org/v3/index.json
```

После загрузки nuget.org проверяет пакет; в поиске он появляется через несколько минут, иногда позже.

### 6. После выпуска

1. Релиз на GitHub для тега: заголовок — версия, текст — раздел CHANGELOG.md.
2. Выпуск 1.x: `release/1.x` сливается в `master`, а в `release/1.x` версия поднимается до следующей (1.1.1 → 1.1.2). Раздел этой версии «не выпущена» появляется в CHANGELOG.md с первым исправлением.
3. Предварительная версия 2.0: на `dev` N в `VersionSuffix` увеличивается.
4. Выпуск 2.0.0: `VersionSuffix` удаляется, `dev` сливается в `master`, а на `dev` задаётся базовая версия проверки API 2.0.0 (`PackageValidationBaselineVersion` в NN.Eva.csproj и NN.Eva.Legacy.csproj; для NN.Eva.RL — когда у него будет опубликованная версия, с которой сравнивать).

## Ключ API

- Создаётся на nuget.org в меню учётной записи → API Keys.
- Только право **Push** (новые версии и новые пакеты), шаблон пакетов `NN.Eva*`, срок действия — не больше года.
- Не хранится в файлах репозитория. Его можно передавать в команде `--api-key` или сохранить на своей машине: `dotnet nuget setapikey КЛЮЧ --source https://api.nuget.org/v3/index.json`.
- При утечке ключ отзывается на той же странице.

## Если что-то пошло не так

- **CI на теге упал на проверке версии.** Удалите тег (`git tag -d version-X.Y.Z`, `git push origin :refs/tags/version-X.Y.Z`), исправьте версию в Directory.Build.props и поставьте тег заново.
- **Опубликована версия с ошибкой.** Скройте её на nuget.org (Manage package → Listing) и выпустите исправление со следующей версией. Повторно загрузить ту же версию нельзя.
