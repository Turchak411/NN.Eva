using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using NN.Eva.Models;
using NN.Eva.Services;
using NUnit.Framework;
using NUnit.Framework.Legacy;

namespace NN.Eva.NUnitTest
{
    public class UnitTestFileManager
    {
        private static readonly NetworkStructure TestStructure = new NetworkStructure
        {
            InputVectorLength = 5,
            NeuronsByLayers = new[] { 7, 3, 2 }
        };

        private string _memoryFolder;

        private string ClearMemoryPath => Path.Combine(_memoryFolder, ".clear", "memoryClear.txt");

        [SetUp]
        public void Setup()
        {
            _memoryFolder = Path.Combine(TestContext.CurrentContext.WorkDirectory, "MemoryFileManagerTest");

            if (Directory.Exists(_memoryFolder))
            {
                Directory.Delete(_memoryFolder, true);
            }

            // Generates the clear memory and sets FileManager's memory folder:
            ClassicAssert.IsTrue(FileManager.PrepareMemory(_memoryFolder, TestStructure));

            // The tests of the memory checker write memory.txt themselves:
            File.Delete(NetworkMemoryPath);
        }

        #region Memory

        [Test]
        public void ReadMemoryFile_EqualsLoadMemoryOfEveryNeuron()
        {
            NetworkMemory memory = FileManager.ReadClearMemory();

            ClassicAssert.AreEqual(TestStructure.InputVectorLength, memory.Metadata.InputVectorLength);
            CollectionAssert.AreEqual(TestStructure.NeuronsByLayers, memory.Metadata.NeuronsByLayers);
            ClassicAssert.AreEqual(TestStructure.NeuronsByLayers.Sum(), memory.NeuronLinesCount);

            for (int layer = 0; layer < TestStructure.NeuronsByLayers.Length; layer++)
            {
                for (int neuron = 0; neuron < TestStructure.NeuronsByLayers[layer]; neuron++)
                {
                    double offsetValue = 0;
                    double offsetWeight = 0;
                    double[] weights = FileManager.LoadMemory(layer, neuron, ref offsetValue, ref offsetWeight);

                    NeuronMemory neuronMemory = memory.GetNeuron(layer, neuron);

                    ClassicAssert.AreEqual(offsetValue, neuronMemory.OffsetValue);
                    ClassicAssert.AreEqual(offsetWeight, neuronMemory.OffsetWeight);
                    CollectionAssert.AreEqual(weights, neuronMemory.Weights);
                }
            }
        }

        [Test]
        public void ReadNetworkMemory_SavedFromWeights_EqualsLoadMemoryOfEveryNeuron()
        {
            // Memory saved as GeneticAlg saves it:
            var rnd = new Random(7);
            int weightsCount = new Services.WeightsGenerator.ServiceWeightsGenerator().GenerateEmptyMemoryWeights(TestStructure).Count;
            List<double> weights = Enumerable.Range(0, weightsCount).Select(_ => rnd.NextDouble() * 20 - 10).ToList();
            weights[0] = 1e-7;
#pragma warning disable CS0618 // weights-only helpers, will be removed in 2.0
            FileManager.SaveMemoryFromWeightsAndStructure(weights, TestStructure);

            NetworkMemory memory = FileManager.ReadNetworkMemory("memory.txt");

            ClassicAssert.IsTrue(MemoryChecker.IsValid(memory, TestStructure));
            CollectionAssert.AreEqual(FileManager.LoadWholeMemoryFile(Path.Combine(_memoryFolder, "memory.txt")),
                                      Enumerable.Range(0, TestStructure.NeuronsByLayers.Length)
                                                .SelectMany(layer => Enumerable.Range(0, TestStructure.NeuronsByLayers[layer])
                                                                               .SelectMany(neuron => memory.GetNeuron(layer, neuron).Weights)));
#pragma warning restore CS0618

            for (int layer = 0; layer < TestStructure.NeuronsByLayers.Length; layer++)
            {
                for (int neuron = 0; neuron < TestStructure.NeuronsByLayers[layer]; neuron++)
                {
                    double offsetValue = 0;
                    double offsetWeight = 0;
                    double[] neuronWeights = FileManager.LoadMemory(layer, neuron, "memory.txt", ref offsetValue, ref offsetWeight);

                    NeuronMemory neuronMemory = memory.GetNeuron(layer, neuron);

                    ClassicAssert.AreEqual(offsetValue, neuronMemory.OffsetValue);
                    ClassicAssert.AreEqual(offsetWeight, neuronMemory.OffsetWeight);
                    CollectionAssert.AreEqual(neuronWeights, neuronMemory.Weights);
                }
            }
        }

        [Test]
        public void ReadMemoryFile_WrongNumber_Throws()
        {
            List<string> lines = File.ReadAllLines(ClearMemoryPath).ToList();
            lines[2] += " not_a_number";
            File.WriteAllLines(ClearMemoryPath, lines);

            Assert.Throws<InvalidDataException>(() => FileManager.ReadMemoryFile(ClearMemoryPath));
        }

        [Test]
        public void IsValid_GeneratedMemory_True()
        {
            var memoryChecker = new MemoryChecker();

            ClassicAssert.IsTrue(memoryChecker.IsValid(ClearMemoryPath, TestStructure));
            ClassicAssert.IsTrue(memoryChecker.IsValid(ClearMemoryPath, null), "Without a structure the memory is checked by its metadata");
        }

        [Test]
        public void IsValid_OtherStructure_False()
        {
            var otherStructure = new NetworkStructure
            {
                InputVectorLength = 5,
                NeuronsByLayers = new[] { 7, 4, 2 }
            };

            ClassicAssert.IsFalse(new MemoryChecker().IsValid(ClearMemoryPath, otherStructure));
        }

        [Test]
        public void IsValid_WeightMovedToOtherNeuron_False()
        {
            // The total count of weights is the same, but two neurons have wrong counts:
            List<string> lines = File.ReadAllLines(ClearMemoryPath).ToList();
            int lastSpace = lines[1].LastIndexOf(' ');
            string movedWeight = lines[1].Substring(lastSpace);
            lines[1] = lines[1].Substring(0, lastSpace);
            lines[2] += movedWeight;
            File.WriteAllLines(ClearMemoryPath, lines);

            ClassicAssert.IsFalse(new MemoryChecker().IsValid(ClearMemoryPath, TestStructure));
        }

        [Test]
        public void IsValid_DuplicatedNeuronLine_False()
        {
            List<string> lines = File.ReadAllLines(ClearMemoryPath).ToList();
            lines.Add(lines[1]);
            File.WriteAllLines(ClearMemoryPath, lines);

            ClassicAssert.IsFalse(new MemoryChecker().IsValid(ClearMemoryPath, TestStructure));
        }

        [Test]
        public void IsValid_DamagedFile_False()
        {
            List<string> lines = File.ReadAllLines(ClearMemoryPath).ToList();
            lines[3] = string.Concat(lines[3].AsSpan(0, lines[3].Length / 2), " ,,");
            File.WriteAllLines(ClearMemoryPath, lines);

            ClassicAssert.IsFalse(new MemoryChecker().IsValid(ClearMemoryPath, TestStructure));
        }

        private string NetworkMemoryPath => Path.Combine(_memoryFolder, "memory.txt");

        private string FindMemoryProblem(NetworkStructure? networkStructure)
        {
            return MemoryChecker.FindMemoryProblem(NetworkMemoryPath, networkStructure);
        }

        [Test]
        public void FindMemoryProblem_ValidMemory_Null()
        {
            File.Copy(ClearMemoryPath, NetworkMemoryPath);

            ClassicAssert.IsNull(FindMemoryProblem(TestStructure));
            ClassicAssert.IsNull(FindMemoryProblem(null));
        }

        [Test]
        public void FindMemoryProblem_MissingFile_Explained()
        {
            StringAssert.Contains("is not found", FindMemoryProblem(TestStructure));
        }

        [Test]
        public void FindMemoryProblem_OtherStructure_BothStructuresInMessage()
        {
            File.Copy(ClearMemoryPath, NetworkMemoryPath);
            var otherStructure = new NetworkStructure { InputVectorLength = 5, NeuronsByLayers = new[] { 7, 4, 2 } };

            string problem = FindMemoryProblem(otherStructure);

            StringAssert.Contains("another network structure", problem);
            StringAssert.Contains("5 7 3 2 instead of 5 7 4 2", problem);
        }

        [Test]
        public void FindMemoryProblem_DamagedFile_LineInMessage()
        {
            List<string> lines = File.ReadAllLines(ClearMemoryPath).ToList();
            lines[2] += " not_a_number";
            File.WriteAllLines(NetworkMemoryPath, lines);

            string problem = FindMemoryProblem(TestStructure);

            StringAssert.Contains("can't be read", problem);
            StringAssert.Contains("line 3", problem);
        }

        [Test]
        public void FindMemoryProblem_MuchSmallerThanClearMemory_Valid()
        {
            // Every weight is "0": the file is much smaller than the clear memory, but it is a valid memory.
            // Before, the size was compared with the clear memory (±50%), and such a file was rejected
            List<string> lines = File.ReadAllLines(ClearMemoryPath)
                                     .Select((line, index) => index == 0 ? line : ZeroWeights(line))
                                     .ToList();
            File.WriteAllLines(NetworkMemoryPath, lines);

            ClassicAssert.IsNull(FindMemoryProblem(TestStructure));
        }

        [Test]
        public void FindMemoryProblem_MissingNeuron_NeuronInMessage()
        {
            List<string> lines = File.ReadAllLines(ClearMemoryPath).ToList();
            lines.RemoveAt(9); // layer_1 neuron_1
            File.WriteAllLines(NetworkMemoryPath, lines);

            StringAssert.Contains("has no memory of layer_1 neuron_1", FindMemoryProblem(TestStructure));
            StringAssert.Contains("has no memory of layer_1 neuron_1", FindMemoryProblem(null), "Checked by the file's own metadata too");
        }

        [Test]
        public void FindMemoryProblem_WrongWeightsCount_NeuronInMessage()
        {
            List<string> lines = File.ReadAllLines(ClearMemoryPath).ToList();
            lines[2] += " 0.5"; // layer_0 neuron_1
            File.WriteAllLines(NetworkMemoryPath, lines);

            StringAssert.Contains("layer_0 neuron_1 has 6 weights", FindMemoryProblem(TestStructure));
        }

        [Test]
        public void FindMemoryProblem_DuplicatedLine_Explained()
        {
            List<string> lines = File.ReadAllLines(ClearMemoryPath).ToList();
            lines.Add(lines[1]);
            File.WriteAllLines(NetworkMemoryPath, lines);

            StringAssert.Contains("has 13 neuron lines", FindMemoryProblem(TestStructure));
        }

        [TestCase("")]
        [TestCase("5")]
        [TestCase("5 7 x 2")]
        [TestCase("5 0 3 2")]
        [TestCase("-5 7 3 2")]
        public void ReadNetworkMetadata_WrongFirstLine_InvalidData(string firstLine)
        {
            // Before: an empty file - NullReferenceException, a wrong number - FormatException, a layer of 0 neurons was accepted
            File.WriteAllText(NetworkMemoryPath, firstLine);

            Assert.Throws<InvalidDataException>(() => new MemoryChecker().ReadNetworkMetadata(NetworkMemoryPath));
            ClassicAssert.IsFalse(new MemoryChecker().IsFileNotCorrupted(NetworkMemoryPath));
        }

        [Test]
        public void IsFileNotCorrupted_StrictCheck()
        {
            var memoryChecker = new MemoryChecker();
            ClassicAssert.IsTrue(memoryChecker.IsFileNotCorrupted(ClearMemoryPath));

            // Before, every line with at least two values passed:
            List<string> lines = File.ReadAllLines(ClearMemoryPath).ToList();
            lines[3] = "layer_0 neuron_2";
            File.WriteAllLines(NetworkMemoryPath, lines);
            ClassicAssert.IsFalse(memoryChecker.IsFileNotCorrupted(NetworkMemoryPath), "A neuron line without its values");

            lines = File.ReadAllLines(ClearMemoryPath).Take(5).ToList();
            File.WriteAllLines(NetworkMemoryPath, lines);
            ClassicAssert.IsFalse(memoryChecker.IsFileNotCorrupted(NetworkMemoryPath), "A cut file");
        }

        [Test]
        public void IsValidQuickCheck_NullStructure_ByMetadata()
        {
            var memoryChecker = new MemoryChecker();

            // Before, a null structure gave NullReferenceException:
            ClassicAssert.IsTrue(memoryChecker.IsValidQuickCheck(ClearMemoryPath, null));
            ClassicAssert.IsFalse(memoryChecker.IsValidQuickCheck(ClearMemoryPath, new NetworkStructure { InputVectorLength = 5 }));
            ClassicAssert.IsFalse(memoryChecker.IsValidQuickCheck(ClearMemoryPath, new NetworkStructure { InputVectorLength = 5, NeuronsByLayers = new[] { 7, 3 } }));
        }

        [Test]
        public void LoadMemory_MissingNeuron_InvalidData()
        {
            double offsetValue = 0;
            double offsetWeight = 0;

            // Before, an empty array of weights was returned:
            var exception = Assert.Throws<InvalidDataException>(() => FileManager.LoadMemory(5, 0, ref offsetValue, ref offsetWeight));
            StringAssert.Contains("layer_5 neuron_0", exception.Message);
        }

        [Test]
        public void Network_MemoryOfOtherStructure_InvalidDataOnLoading()
        {
            List<string> lines = File.ReadAllLines(ClearMemoryPath).ToList();
            lines[8] += " 0.5"; // layer_1 neuron_0
            File.WriteAllLines(NetworkMemoryPath, lines);

            NetworkMemory memory = FileManager.ReadMemoryFile(NetworkMemoryPath);

            // Before, a wrong count of weights failed only when the network computed:
            var exception = Assert.Throws<InvalidDataException>(() => new Core.NeuralNetwork(memory, TestStructure));
            StringAssert.Contains("layer_1 neuron_0 has 8 weights", exception.Message);

            Assert.Throws<InvalidDataException>(() => new Core.ResilientPropagation.NeuralNetworkRProp(
                Core.ResilientPropagation.ActivationFunctions.ActivationFunctionFactory.Create(TestStructure), TestStructure, memory));

            Assert.Throws<InvalidDataException>(() => new Core.NeuralNetwork(FileManager.ReadMemoryFile(ClearMemoryPath), new[] { 7, 4, 2 }, 1),
                                                "The layers differ from the metadata of the memory");
        }

        private static string ZeroWeights(string neuronLine)
        {
            string[] values = neuronLine.Split(' ');

            return string.Join(" ", values.Select((value, index) => index < 4 ? value : "0"));
        }

        [TestCase(null)]
        [TestCase("")]
        [TestCase(" ")]
        public void CheckMemoryIntegrity_NoMemoryFolder_False(string? memoryFolder)
        {
#pragma warning disable CS0618 // CheckMemoryIntegrity will be removed in 2.0
            ClassicAssert.IsFalse(FileManager.CheckMemoryIntegrity(TestStructure, memoryFolder));
#pragma warning restore CS0618
            ClassicAssert.IsFalse(FileManager.PrepareMemory(memoryFolder, TestStructure));
        }

        private static string CreateEmptyFolder(string name)
        {
            string folder = Path.Combine(TestContext.CurrentContext.WorkDirectory, name);

            if (Directory.Exists(folder))
            {
                Directory.Delete(folder, true);
            }

            return folder;
        }

        [Test]
        public void PrepareMemory_FirstStart_GeneratesMemoryWithoutError()
        {
            string folder = CreateEmptyFolder("MemoryPrepareTest");
            var location = new MemoryLocation(folder);

            using (var log = CapturingLogger.Capture())
            {
                ClassicAssert.IsTrue(FileManager.PrepareMemory(location, TestStructure));

                // Before, the first start was logged as the error "Memory is missing!":
                CollectionAssert.IsEmpty(log.Errors, "A first start is not an error");
            }

            ClassicAssert.IsTrue(new MemoryChecker().IsValid(location.ClearMemoryFilePath, TestStructure));
            ClassicAssert.AreEqual(File.ReadAllText(location.ClearMemoryFilePath), File.ReadAllText(location.NetworkMemoryFilePath),
                            "memory.txt is created from the clear memory");

            // The second time the existing memory is kept:
            File.WriteAllLines(location.NetworkMemoryFilePath,
                               File.ReadAllLines(location.ClearMemoryFilePath).Select((line, index) => index == 0 ? line : ZeroWeights(line)));
            string networkMemory = File.ReadAllText(location.NetworkMemoryFilePath);

            ClassicAssert.IsTrue(FileManager.PrepareMemory(location, TestStructure));
            ClassicAssert.IsTrue(FileManager.PrepareMemory(location, null), "Without a structure the clear memory is checked by its metadata");
            ClassicAssert.AreEqual(networkMemory, File.ReadAllText(location.NetworkMemoryFilePath));
        }

        [Test]
        public void PrepareMemory_NoStructureAndNoMemory_FalseWithoutConsoleInput()
        {
            string folder = CreateEmptyFolder("MemoryPrepareTest");
            var location = new MemoryLocation(folder);
            TextReader consoleInput = Console.In;

            try
            {
                // Before, the structure was read from the console: an empty input failed with an exception, no input hung
                Console.SetIn(new StringReader("5\n7 3 2\n"));

                ClassicAssert.IsFalse(FileManager.PrepareMemory(location, null));
                ClassicAssert.AreEqual("5", Console.In.ReadLine(), "The console is not read");
            }
            finally
            {
                Console.SetIn(consoleInput);
            }

            ClassicAssert.IsFalse(File.Exists(location.ClearMemoryFilePath));
            ClassicAssert.IsFalse(File.Exists(location.NetworkMemoryFilePath));
        }

        [TestCase(0, new[] { 7, 2 })]
        [TestCase(5, new int[0])]
        [TestCase(5, null)]
        [TestCase(5, new[] { 7, 0, 2 })]
        public void PrepareMemory_WrongStructure_False(int inputVectorLength, int[]? neuronsByLayers)
        {
            string folder = CreateEmptyFolder("MemoryPrepareTest");
            var location = new MemoryLocation(folder);

            ClassicAssert.IsFalse(FileManager.PrepareMemory(location, new NetworkStructure { InputVectorLength = inputVectorLength, NeuronsByLayers = neuronsByLayers }));
            ClassicAssert.IsFalse(File.Exists(location.ClearMemoryFilePath));
        }

        [Test]
        public void ReadingMemory_NoNetworkMemory_ClearMemoryWithoutCreatingFiles()
        {
            var location = new MemoryLocation(_memoryFolder);
            string otherMemoryPath = location.GetFilePath("memoryOther.txt");

            NetworkMemory clearMemory = FileManager.ReadClearMemory(location);
            NetworkMemory memory = FileManager.ReadNetworkMemory(location, MemoryLocation.NetworkMemoryFileName);

            double offsetValue = 0;
            double offsetWeight = 0;
            double[] weights = FileManager.LoadMemory(1, 2, "memoryOther.txt", ref offsetValue, ref offsetWeight);

            // Before, reading copied the clear memory to the file:
            ClassicAssert.IsFalse(File.Exists(NetworkMemoryPath));
            ClassicAssert.IsFalse(File.Exists(otherMemoryPath));

            CollectionAssert.AreEqual(clearMemory.GetNeuron(2, 1).Weights, memory.GetNeuron(2, 1).Weights);
            CollectionAssert.AreEqual(clearMemory.GetNeuron(1, 2).Weights, weights);
            ClassicAssert.AreEqual(clearMemory.GetNeuron(1, 2).OffsetValue, offsetValue);
            ClassicAssert.AreEqual(clearMemory.GetNeuron(1, 2).OffsetWeight, offsetWeight);
        }

        [Test]
        public void TrainingConfiguration_MemoryFolder_DefaultInModel()
        {
            var trainingConfig = new TrainingConfiguration();
            ClassicAssert.AreEqual("Memory", trainingConfig.MemoryFolder);
            ClassicAssert.IsFalse(trainingConfig.IsMemoryFolderSet);

            trainingConfig.MemoryFolder = null;
            ClassicAssert.AreEqual("Memory", trainingConfig.MemoryFolder);

            trainingConfig.MemoryFolder = " ";
            ClassicAssert.AreEqual("Memory", trainingConfig.MemoryFolder);
            ClassicAssert.IsFalse(trainingConfig.IsMemoryFolderSet);

            trainingConfig.MemoryFolder = "MyMemory";
            ClassicAssert.AreEqual("MyMemory", trainingConfig.MemoryFolder);
            ClassicAssert.IsTrue(trainingConfig.IsMemoryFolderSet);
        }

        #endregion

        #region Datasets

        private static void CreateDataset(int rowsCount, out List<double[]> inputSets, out List<double[]> outputSets)
        {
            inputSets = new List<double[]>();
            outputSets = new List<double[]>();

            for (int i = 0; i < rowsCount; i++)
            {
                inputSets.Add(new double[] { i, -i });
                outputSets.Add(new double[] { i * 10 });
            }
        }

        [Test]
        public void SplitTrainingSets_ZeroPercent_AllRowsInFileOrder()
        {
            CreateDataset(50, out var inputSets, out var outputSets);

            var (inputTraining, inputValidation, outputTraining, outputValidation) = FileManager.SplitTrainingSets(inputSets, outputSets, 0, null);

            ClassicAssert.AreEqual(0, inputValidation.Count);
            ClassicAssert.AreEqual(0, outputValidation.Count);
            CollectionAssert.AreEqual(inputSets, inputTraining);
            CollectionAssert.AreEqual(outputSets, outputTraining);
        }

        [Test]
        public void SplitTrainingSets_TwentyPercent_DisjointPartsInFileOrder()
        {
            CreateDataset(1000, out var inputSets, out var outputSets);
            var inputSetsBefore = inputSets.ToList();

            var (inputTraining, inputValidation, outputTraining, outputValidation) = FileManager.SplitTrainingSets(inputSets, outputSets, 20, null);

            // The source lists are not changed:
            CollectionAssert.AreEqual(inputSetsBefore, inputSets);

            ClassicAssert.AreEqual(200, inputValidation.Count);
            ClassicAssert.AreEqual(200, outputValidation.Count);
            ClassicAssert.AreEqual(800, inputTraining.Count);
            ClassicAssert.AreEqual(800, outputTraining.Count);

            // Every row is in exactly one part:
            CollectionAssert.AreEquivalent(inputSets, inputTraining.Concat(inputValidation));

            // Input and output rows stay in pairs:
            for (int i = 0; i < inputTraining.Count; i++)
            {
                ClassicAssert.AreEqual(inputTraining[i][0] * 10, outputTraining[i][0]);
            }

            for (int i = 0; i < inputValidation.Count; i++)
            {
                ClassicAssert.AreEqual(inputValidation[i][0] * 10, outputValidation[i][0]);
            }

            // Training rows keep the files' order:
            for (int i = 1; i < inputTraining.Count; i++)
            {
                ClassicAssert.Less(inputTraining[i - 1][0], inputTraining[i][0]);
            }
        }

        [Test]
        public void SplitTrainingSets_SameSeed_SameSplit()
        {
            CreateDataset(1000, out var inputSets, out var outputSets);

            var split0 = FileManager.SplitTrainingSets(inputSets, outputSets, 30, 12345);
            var split1 = FileManager.SplitTrainingSets(inputSets, outputSets, 30, 12345);

            CollectionAssert.AreEqual(split0.Item2, split1.Item2);
            CollectionAssert.AreEqual(split0.Item1, split1.Item1);
        }

        [Test]
        public void SplitTrainingSets_DifferentRowsCounts_Throws()
        {
            CreateDataset(10, out var inputSets, out var outputSets);
            outputSets.RemoveAt(0);

            Assert.Throws<InvalidDataException>(() => FileManager.SplitTrainingSets(inputSets, outputSets, 20, null));
        }

        #endregion
    }
}
