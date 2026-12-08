using System;
using System.IO;
using System.Linq;
using NN.Eva.Core;
using NN.Eva.Models;
using NN.Eva.Services;
using NUnit.Framework;
using NUnit.Framework.Legacy;

namespace NN.Eva.NUnitTest
{
    /// <summary>
    /// The public API of the published 1.0.3.4, removed in 1.0.3.5 and restored as [Obsolete] (review 14.4).
    /// dotnet pack compares the whole API with 1.0.3.4; these tests check that the restored members work
    /// </summary>
    [NonParallelizable]
    public class UnitTestPackageCompatibility
    {
        private static readonly NetworkStructure Structure = new NetworkStructure { InputVectorLength = 2, NeuronsByLayers = new[] { 3, 1 } };

        private string _folder;
        private string _inputPath;
        private string _outputPath;
        private MemoryLocation _memoryLocation;

        [SetUp]
        public void Setup()
        {
            _folder = Path.Combine(TestContext.CurrentContext.WorkDirectory, "PackageCompatibilityTest");

            if (Directory.Exists(_folder))
            {
                Directory.Delete(_folder, true);
            }

            Directory.CreateDirectory(_folder);

            _inputPath = Path.Combine(_folder, "input.txt");
            _outputPath = Path.Combine(_folder, "output.txt");
            File.WriteAllLines(_inputPath, new[] { "0 0", "0 1", "1 0", "1 1" });
            File.WriteAllLines(_outputPath, new[] { "0", "0", "0", "1" });

            _memoryLocation = new MemoryLocation(Path.Combine(_folder, "Memory"));
            ClassicAssert.IsTrue(FileManager.PrepareMemory(_memoryLocation, Structure));
        }

        private string WriteDataset(string name, params string[] lines)
        {
            string path = Path.Combine(_folder, name);
            File.WriteAllLines(path, lines);
            return path;
        }

        private TrainingConfiguration Config()
        {
            return new TrainingConfiguration
            {
                InputDatasetFilename = _inputPath,
                OutputDatasetFilename = _outputPath,
                EndIteration = 5
            };
        }

        private static bool HasStatistic(CapturingLogger log)
        {
            return log.Entries.Any(e => e.Message.Contains("Start calculating statistic"));
        }

        [TestCase(typeof(DatasetChecker), "CheckInputDataset", new[] { typeof(string), typeof(string), typeof(NetworkStructure) }, true)]
        [TestCase(typeof(DatasetChecker), "CheckOutputDataset", new[] { typeof(string), typeof(string), typeof(NetworkStructure) }, true)]
        [TestCase(typeof(DatasetChecker), "CheckTrainingSetsCounts", new[] { typeof(string), typeof(string), typeof(string) }, true)]
        [TestCase(typeof(NetworksTeacher), "CheckDatasets", new[] { typeof(string), typeof(string), typeof(NetworkStructure) }, false)]
        [TestCase(typeof(NetworksTeacher), "CheckSingleDataset", new[] { typeof(string), typeof(DatasetChecker), typeof(NetworkStructure), typeof(bool) }, false)]
        [TestCase(typeof(NetworksTeacher), "PrintLearningStatistic", new[] { typeof(TrainingConfiguration), typeof(bool), typeof(string) }, false)]
        [TestCase(typeof(NetworksTeacher), "TrainNet", new[] { typeof(TrainingConfiguration), typeof(int), typeof(bool) }, false)]
        public void MemberOf_1_0_3_4_IsPublic(Type type, string name, Type[] parameters, bool firstIsRef)
        {
            if (firstIsRef)
            {
                parameters = new[] { parameters[0].MakeByRefType() }.Concat(parameters.Skip(1)).ToArray();
            }

            // Before, the code compiled against 1.0.3.4 failed with MissingMethodException:
            var method = type.GetMethod(name, parameters);

            ClassicAssert.IsNotNull(method, $"{type.Name}.{name}");
            ClassicAssert.IsTrue(method.IsPublic);
            ClassicAssert.IsNotNull(method.GetCustomAttributes(typeof(ObsoleteAttribute), false).SingleOrDefault(), "Obsolete until 2.0");
        }

        [Test]
        public void TrainNet_ThreePositionalArguments_AsIn_1_0_3_4()
        {
            var teacher = new NetworksTeacher(Structure, _memoryLocation);

            // In 1.0.3.4 the third parameter was unsafeTrainingMode; in 1.0.3.5 the same call turned on the statistic:
            using (var log = CapturingLogger.Capture())
            {
                teacher.TrainNet(Config(), 5, true);

                CollectionAssert.IsEmpty(log.Errors);
                ClassicAssert.IsFalse(HasStatistic(log));
            }

            // Two arguments - without the statistic, as in 1.0.3.4 (in 1.0.3.5 printLearnStatistic was true by default):
            using (var log = CapturingLogger.Capture())
            {
                teacher.TrainNet(Config(), 5);

                CollectionAssert.IsEmpty(log.Errors);
                ClassicAssert.IsFalse(HasStatistic(log));
            }

            // The statistic - by name:
            using (var log = CapturingLogger.Capture())
            {
                teacher.TrainNet(Config(), 5, printLearnStatistic: true);

                CollectionAssert.IsEmpty(log.Errors);
                ClassicAssert.IsTrue(HasStatistic(log));
            }
        }

        [Test]
        public void PrintLearningStatistic_Public()
        {
            var teacher = new NetworksTeacher(Structure, _memoryLocation);

            using (var log = CapturingLogger.Capture())
            {
                teacher.PrintLearningStatistic(Config());

                CollectionAssert.IsEmpty(log.Errors);
                ClassicAssert.IsTrue(HasStatistic(log));
            }
        }

        [Test]
        public void DatasetChecker_FilePaths()
        {
            var checker = new DatasetChecker();
            string errorMessage = "";

            ClassicAssert.IsTrue(checker.CheckInputDataset(ref errorMessage, _inputPath, Structure));
            ClassicAssert.IsTrue(checker.CheckOutputDataset(ref errorMessage, _outputPath, Structure));
            ClassicAssert.IsTrue(checker.CheckTrainingSetsCounts(ref errorMessage, _inputPath, _outputPath));

            errorMessage = "";
            ClassicAssert.IsFalse(checker.CheckInputDataset(ref errorMessage, WriteDataset("wide.txt", "0 0 0"), Structure));
            StringAssert.Contains("does not match", errorMessage);

            errorMessage = "";
            ClassicAssert.IsFalse(checker.CheckOutputDataset(ref errorMessage, WriteDataset("wideOutput.txt", "0 0"), Structure));
            StringAssert.Contains("does not match", errorMessage);

            errorMessage = "";
            ClassicAssert.IsFalse(checker.CheckTrainingSetsCounts(ref errorMessage, _inputPath, WriteDataset("short.txt", "0")));
            StringAssert.Contains("different numbers of data rows", errorMessage);
        }

        [Test]
        public void NetworksTeacher_CheckDatasets_FilePaths()
        {
            var teacher = new NetworksTeacher(Structure, _memoryLocation);

            using (var log = CapturingLogger.Capture())
            {
                ClassicAssert.IsTrue(teacher.CheckDatasets(_inputPath, _outputPath, Structure));
                ClassicAssert.IsTrue(teacher.CheckSingleDataset(_inputPath, new DatasetChecker(), Structure, true));
                ClassicAssert.IsFalse(teacher.CheckDatasets(_inputPath, WriteDataset("short.txt", "0"), Structure));
                CollectionAssert.IsEmpty(log.Errors);

                // A missing file is logged, not thrown:
                ClassicAssert.IsFalse(teacher.CheckSingleDataset(Path.Combine(_folder, "missing.txt"), new DatasetChecker(), Structure, false));
                ClassicAssert.AreEqual(1, log.ErrorsOfType(ErrorType.SetMissing).Count);
            }
        }
    }
}
