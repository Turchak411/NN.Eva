using System;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Threading;
using NN.Eva.Core;
using NN.Eva.Models;
using NN.Eva.Services;
using NN.Eva.Services.WeightsGenerator;
using NUnit.Framework;

namespace NN.Eva.NUnitTest
{
    /// <summary>
    /// Memory folder of every network instead of the global one, path separators, culture-independent number format
    /// </summary>
    public class UnitTestPortability
    {
        private static readonly string[] Cultures = { "ru-RU", "de-DE", "en-US", "" };

        private string _testFolder;

        [SetUp]
        public void Setup()
        {
            _testFolder = Path.Combine(TestContext.CurrentContext.WorkDirectory, "PortabilityTest");

            if (Directory.Exists(_testFolder))
            {
                Directory.Delete(_testFolder, true);
            }

            Directory.CreateDirectory(_testFolder);
        }

        private static void RunInCulture(string cultureName, Action action)
        {
            CultureInfo previousCulture = Thread.CurrentThread.CurrentCulture;

            try
            {
                Thread.CurrentThread.CurrentCulture = CultureInfo.GetCultureInfo(cultureName);
                action();
            }
            finally
            {
                Thread.CurrentThread.CurrentCulture = previousCulture;
            }
        }

        #region Number format

        [Test]
        public void SaveMemory_AnyCulture_DecimalPointAndExactRoundTrip()
        {
            double[] weights =
            {
                0.1, 1.0 / 3, -2.0 / 3, 1e-7, -1.5e-300, 123456.789, 0.30000000000000004,
                double.Epsilon, double.MaxValue, double.MinValue, Math.PI
            };
            var structure = new NetworkStructure { InputVectorLength = weights.Length, NeuronsByLayers = new[] { 1 } };

            foreach (string cultureName in Cultures)
            {
                RunInCulture(cultureName, () =>
                {
                    string path = Path.Combine(_testFolder, "memory_" + cultureName + ".txt");

                    // The writer the library saves memory with (the public neuron-by-neuron methods are obsolete):
                    FileManager.WriteMemoryFile(path, fileWriter =>
                    {
                        FileManager.WriteNetworkMetadata(fileWriter, structure.InputVectorLength, structure.NeuronsByLayers);
                        FileManager.WriteNeuron(fileWriter, 0, 0, weights, 0.5, -0.25);
                    });

                    StringAssert.DoesNotContain(",", File.ReadAllText(path), $"Culture \"{cultureName}\"");

                    NeuronMemory neuron = FileManager.ReadMemoryFile(path).GetNeuron(0, 0);

                    Assert.AreEqual(0.5, neuron.OffsetValue);
                    Assert.AreEqual(-0.25, neuron.OffsetWeight);
                    CollectionAssert.AreEqual(weights, neuron.Weights, $"Culture \"{cultureName}\"");
                });
            }
        }

        [Test]
        public void SavedInOneCulture_LoadedInAnother()
        {
            var structure = new NetworkStructure { InputVectorLength = 3, NeuronsByLayers = new[] { 2, 1 } };
            string path = Path.Combine(_testFolder, "memory.txt");

            RunInCulture("ru-RU", () => new ServiceWeightsGenerator().GenerateMemory(path, structure.InputVectorLength, structure.NeuronsByLayers));

            NetworkMemory memoryRu = FileManager.ReadMemoryFile(path);

            RunInCulture("en-US", () =>
            {
                NetworkMemory memoryEn = FileManager.ReadMemoryFile(path);

                Assert.IsTrue(new MemoryChecker().IsValid(memoryEn, structure));
                CollectionAssert.AreEqual(memoryRu.GetNeuron(1, 0).Weights, memoryEn.GetNeuron(1, 0).Weights);
            });

            StringAssert.DoesNotContain(",", File.ReadAllText(path));
        }

        [Test]
        public void ReadMemoryFile_OldFormatWithDecimalComma_Loaded()
        {
            // Memory written by previous versions (ru-RU format):
            string path = Path.Combine(_testFolder, "memory.txt");
            File.WriteAllLines(path, new[]
            {
                "2 1",
                "layer_0 neuron_0 0,5 -1 0,25 -1,5E-07"
            });

            foreach (string cultureName in Cultures)
            {
                RunInCulture(cultureName, () =>
                {
                    NeuronMemory neuron = FileManager.ReadMemoryFile(path).GetNeuron(0, 0);

                    Assert.AreEqual(0.5, neuron.OffsetValue);
                    Assert.AreEqual(-1.0, neuron.OffsetWeight);
                    CollectionAssert.AreEqual(new[] { 0.25, -1.5e-7 }, neuron.Weights, $"Culture \"{cultureName}\"");
                });
            }
        }

        [Test]
        public void LoadTrainingDataset_DecimalPointAndDecimalComma_Loaded()
        {
            string path = Path.Combine(_testFolder, "dataset.txt");
            File.WriteAllLines(path, new[]
            {
                "0.5 -1.25 3",
                "0,5 -1,25 3"
            });

            foreach (string cultureName in Cultures)
            {
                RunInCulture(cultureName, () =>
                {
                    var dataset = FileManager.LoadTrainingDataset(path);

                    CollectionAssert.AreEqual(new[] { 0.5, -1.25, 3.0 }, dataset[0], $"Culture \"{cultureName}\"");
                    CollectionAssert.AreEqual(new[] { 0.5, -1.25, 3.0 }, dataset[1], $"Culture \"{cultureName}\"");
                });
            }
        }

        [Test]
        public void LoadTrainingDataset_NotANumber_Throws()
        {
            string path = Path.Combine(_testFolder, "dataset.txt");
            File.WriteAllLines(path, new[] { "0.5 1.2.3" });

            Assert.Throws<FormatException>(() => FileManager.LoadTrainingDataset(path));
        }

        #endregion

        #region Memory folder of every network

        private static readonly NetworkStructure StructureA = new NetworkStructure { InputVectorLength = 2, NeuronsByLayers = new[] { 3, 1 } };

        private static readonly NetworkStructure StructureB = new NetworkStructure { InputVectorLength = 3, NeuronsByLayers = new[] { 4, 2 } };

        private static readonly DateTime OldWriteTime = new DateTime(2000, 1, 1, 0, 0, 0, DateTimeKind.Utc);

        private TrainingConfiguration CreateTrainingConfigurationA(TrainingAlgorithmType algorithm, string memoryFolder)
        {
            string inputPath = Path.Combine(_testFolder, "inputSets.txt");
            string outputPath = Path.Combine(_testFolder, "outputSets.txt");

            File.WriteAllLines(inputPath, new[] { "0 0", "0 1", "1 0", "1 1" });
            File.WriteAllLines(outputPath, new[] { "0", "0", "0", "1" });

            return new TrainingConfiguration
            {
                TrainingAlgorithmType = algorithm,
                StartIteration = 0,
                EndIteration = 3,
                InputDatasetFilename = inputPath,
                OutputDatasetFilename = outputPath,
                MemoryFolder = memoryFolder
            };
        }

        [TestCase(TrainingAlgorithmType.BProp)]
        [TestCase(TrainingAlgorithmType.RProp)]
        [TestCase(TrainingAlgorithmType.ParallelRProp)]
        [TestCase(TrainingAlgorithmType.GeneticAlg)]
        public void TwoNetworks_TrainingTheFirstCreated_UsesOnlyItsMemoryFolder(TrainingAlgorithmType algorithm)
        {
            string folderA = Path.Combine(_testFolder, "MemoryA");
            string folderB = Path.Combine(_testFolder, "MemoryB");

            var networkA = new ServiceEvaNN();
            var networkB = new ServiceEvaNN();

            Assert.IsTrue(networkA.CreateNetwork(folderA, StructureA));
            // Before, the second network overwrote the global memory folder used by the first one:
            Assert.IsTrue(networkB.CreateNetwork(folderB, StructureB));

            string memoryA = Path.Combine(folderA, "memory.txt");
            string memoryB = Path.Combine(folderB, "memory.txt");
            File.SetLastWriteTimeUtc(memoryA, OldWriteTime);
            File.SetLastWriteTimeUtc(memoryB, OldWriteTime);
            string memoryBText = File.ReadAllText(memoryB);

            networkA.Train(CreateTrainingConfigurationA(algorithm, folderA), false, ProcessPriorityClass.Normal);

            Assert.Greater(File.GetLastWriteTimeUtc(memoryA), OldWriteTime, "The trained memory is saved to the first network's folder");
            Assert.AreEqual(OldWriteTime, File.GetLastWriteTimeUtc(memoryB), "The second network's memory is not touched");
            Assert.AreEqual(memoryBText, File.ReadAllText(memoryB));
            Assert.IsTrue(new MemoryChecker().IsValid(memoryA, StructureA));

            Assert.IsNotNull(networkA.Handle(new double[] { 1, 1 }));
            Assert.IsNotNull(networkB.Handle(new double[] { 1, 1, 1 }));
        }

        [Test]
        public void Train_OtherMemoryFolderInConfiguration_NetworksFolderIsUsed()
        {
            string folderA = Path.Combine(_testFolder, "MemoryA");
            string otherFolder = Path.Combine(_testFolder, "OtherMemory");

            var networkA = new ServiceEvaNN();
            Assert.IsTrue(networkA.CreateNetwork(folderA, StructureA));

            string memoryA = Path.Combine(folderA, "memory.txt");
            File.SetLastWriteTimeUtc(memoryA, OldWriteTime);

            TrainingConfiguration trainingConfig = CreateTrainingConfigurationA(TrainingAlgorithmType.BProp, otherFolder);
            int errorLogsCount = CountErrorLogs();

            networkA.Train(trainingConfig, false, ProcessPriorityClass.Normal);

            Assert.Greater(File.GetLastWriteTimeUtc(memoryA), OldWriteTime);
            Assert.IsFalse(Directory.Exists(otherFolder));
            Assert.AreEqual(otherFolder, trainingConfig.MemoryFolder, "The configuration of the user is not changed");
            Assert.AreEqual(errorLogsCount + 1, CountErrorLogs(), "The warning about the ignored folder is logged");
        }

        [TestCase(null)]
        [TestCase("")]
        [TestCase("  ")]
        public void Train_NoMemoryFolderInConfiguration_NetworksFolderIsUsedWithoutWarning(string memoryFolder)
        {
            // The network's folder is not the default "Memory":
            string folderA = Path.Combine(_testFolder, "MemoryA");

            var networkA = new ServiceEvaNN();
            Assert.IsTrue(networkA.CreateNetwork(folderA, StructureA));

            string memoryA = Path.Combine(folderA, "memory.txt");
            File.SetLastWriteTimeUtc(memoryA, OldWriteTime);

            TrainingConfiguration trainingConfig = CreateTrainingConfigurationA(TrainingAlgorithmType.RProp, memoryFolder);
            int errorLogsCount = CountErrorLogs();

            networkA.Train(trainingConfig, false, ProcessPriorityClass.Normal);

            Assert.Greater(File.GetLastWriteTimeUtc(memoryA), OldWriteTime);
            Assert.AreEqual("Memory", trainingConfig.MemoryFolder, "The default folder of the model, the configuration is not changed by Train");
            Assert.AreEqual(errorLogsCount, CountErrorLogs(), "The default folder is not reported as an ignored one");
        }

        /// <summary>
        /// Count of files in the error logs folder (warnings are written there too)
        /// </summary>
        private static int CountErrorLogs()
        {
            string errorLogsFolder = Path.Combine(".logs", "errorLogs");

            return Directory.Exists(errorLogsFolder) ? Directory.GetFiles(errorLogsFolder).Length : 0;
        }

        [Test]
        public void MemoryLocation_IsSameFolder()
        {
            var memoryLocation = new MemoryLocation("Memory");

            Assert.IsTrue(memoryLocation.IsSameFolder("Memory"));
            Assert.IsTrue(memoryLocation.IsSameFolder("Memory" + Path.DirectorySeparatorChar));
            Assert.IsTrue(memoryLocation.IsSameFolder(Path.Combine(".", "Memory")));
            Assert.IsTrue(memoryLocation.IsSameFolder(Path.GetFullPath("Memory")));
            Assert.IsFalse(memoryLocation.IsSameFolder("OtherMemory"));
            Assert.IsFalse(memoryLocation.IsSameFolder(null));
        }

        [Test]
        public void MemoryLocation_PathsUseSystemSeparator()
        {
            var memoryLocation = new MemoryLocation("Memory");

            Assert.AreEqual(Path.Combine("Memory", ".clear", "memoryClear.txt"), memoryLocation.ClearMemoryFilePath);
            Assert.AreEqual(Path.Combine("Memory", "memory.txt"), memoryLocation.NetworkMemoryFilePath);
            Assert.IsFalse(memoryLocation.NetworkMemoryFilePath.Contains("//"));
        }

        [Test]
        public void ParseUserId_BothSeparators()
        {
            Guid userId = Guid.NewGuid();

            Assert.AreEqual(userId, MemoryLocation.ParseUserId("Users/" + userId + "/Memory"));
            Assert.AreEqual(userId, MemoryLocation.ParseUserId("Users\\" + userId + "\\Memory"));
            Assert.AreEqual(Guid.Empty, MemoryLocation.ParseUserId("Memory"));
        }

        #endregion
    }
}
