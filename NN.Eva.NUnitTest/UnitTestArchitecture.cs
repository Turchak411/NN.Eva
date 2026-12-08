using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Threading;
using NN.Eva.Core;
using NN.Eva.Core.GeneticAlgorithm;
using NN.Eva.Extensions;
using NN.Eva.Models;
using NN.Eva.Models.GeneticAlgorithm;
using NN.Eva.Models.RL;
using NN.Eva.Services;
using NN.Eva.Services.WeightsGenerator;
using NUnit.Framework;

namespace NN.Eva.NUnitTest
{
    /// <summary>
    /// Duplicated code (11.3), layers and dependencies (11.4), public API surface (11.5), dead code (11.6)
    /// </summary>
    public class UnitTestArchitecture
    {
        private static readonly NetworkStructure Structure = new NetworkStructure { InputVectorLength = 2, NeuronsByLayers = new[] { 3, 1 } };

        private static readonly double[][] InputSets = { new double[] { 0, 0 }, new double[] { 0, 1 }, new double[] { 1, 0 }, new double[] { 1, 1 } };

        private static readonly double[][] OutputSets = { new double[] { 0 }, new double[] { 0 }, new double[] { 0 }, new double[] { 1 } };

        private MemoryLocation _memoryLocation;

        [SetUp]
        public void Setup()
        {
            string memoryFolder = Path.Combine(TestContext.CurrentContext.WorkDirectory, "ArchitectureTest");

            if (Directory.Exists(memoryFolder))
            {
                Directory.Delete(memoryFolder, true);
            }

            _memoryLocation = new MemoryLocation(memoryFolder);
            Assert.IsTrue(FileManager.PrepareMemory(_memoryLocation, Structure));
        }

        private SingleNetworkTeacher CreateTeacher(TrainingConfiguration configuration, double[][] inputSets = null)
        {
            return new SingleNetworkTeacher
            {
                Network = new NeuralNetwork(FileManager.ReadNetworkMemory(_memoryLocation, MemoryLocation.NetworkMemoryFileName), Structure),
                NetworkStructure = Structure,
                TrainingConfiguration = configuration,
                InputDatasets = inputSets ?? InputSets,
                OutputDatasets = OutputSets,
                MemoryLocation = _memoryLocation
            };
        }

        private static TrainingConfiguration CreateConfiguration(TrainingAlgorithmType algorithm, int startIteration, int endIteration)
        {
            return new TrainingConfiguration
            {
                TrainingAlgorithmType = algorithm,
                StartIteration = startIteration,
                EndIteration = endIteration,
                ProgressReportInterval = 0,
                GeneticAlgorithmSettings = new GeneticAlgorithmSettings { PopulationSize = 6, RandomChromosomesCount = 2, LuckersCount = 1, Seed = 3 }
            };
        }

        #region 11.3: duplicated code

        [Test]
        public void Generator_ClearMemory_SameFileAsBefore()
        {
            int inputVectorLength = 3;
            int[] netScheme = { 4, 2 };
            string path = _memoryLocation.GetFilePath("generated.txt");
            string previousWayPath = _memoryLocation.GetFilePath("generated_before.txt");

            new Generator().GenerateMemory(inputVectorLength, netScheme, path, new Random(5));

            // The writer of the previous versions: its own loops, the bias line "1 0"
            var rnd = new Random(5);

            FileManager.WriteMemoryFile(previousWayPath, fileWriter =>
            {
                FileManager.WriteNetworkMetadata(fileWriter, inputVectorLength, netScheme);

                for (int i = 0; i < netScheme.Length; i++)
                {
                    int inputsCount = i == 0 ? inputVectorLength : netScheme[i - 1];
                    double limit = Math.Sqrt(6.0 / (inputsCount + netScheme[i]));

                    for (int k = 0; k < netScheme[i]; k++)
                    {
                        FileManager.WriteNeuronMetadata(fileWriter, i, k, 1.0, 0.0);

                        for (int j = 0; j < inputsCount; j++)
                        {
                            FileManager.WriteMemoryValue(fileWriter, (rnd.NextDouble() * 2.0 - 1.0) * limit);
                        }

                        fileWriter.WriteLine();
                    }
                }
            });

            Assert.AreEqual(File.ReadAllText(previousWayPath), File.ReadAllText(path));
        }

        [Test]
        public void Generator_EmptyWeights_ZeroForEveryWeight()
        {
            var structure = new NetworkStructure { InputVectorLength = 3, NeuronsByLayers = new[] { 4, 2 } };
            var generator = new Generator();

            List<double> empty = generator.GenerateEmptyWeightsVector(structure);

            Assert.AreEqual(3 * 4 + 4 * 2, empty.Count);
            Assert.AreEqual(generator.GenerateWeightsVector(structure, new Random(1)).Count, empty.Count);
            Assert.IsTrue(empty.All(weight => weight == 0));
        }

        [Test]
        public void Layer_FromMemory_SameAsFromParameters()
        {
            NetworkMemory memory = FileManager.ReadClearMemory(_memoryLocation);
            NetworkParameters parameters = NetworkParameters.FromMemory(memory, Structure);

            for (int layer = 0; layer < Structure.NeuronsByLayers.Length; layer++)
            {
                var fromMemory = new Layer(memory, Structure.NeuronsByLayers[layer], layer, 1.0, ActivationFunction.Sigmoid);
                var fromParameters = new Layer(parameters.Weights[layer], parameters.Biases[layer], ActivationFunction.Sigmoid, 1.0);

                double[] input = Enumerable.Range(0, layer == 0 ? Structure.InputVectorLength : Structure.NeuronsByLayers[layer - 1])
                                           .Select(i => 0.3 * i - 0.2).ToArray();

                CollectionAssert.AreEqual(fromParameters.Handle(input), fromMemory.Handle(input));
            }
        }

        [Test]
        public void CreateParts_PartsOfWholeTrainingWithItsSettings()
        {
            var cancellation = new CancellationTokenSource();
            TrainingConfiguration whole = CreateConfiguration(TrainingAlgorithmType.BProp, 3, 10);
            whole.LearningRate = 0.3;
            whole.CancellationToken = cancellation.Token;

            List<TrainingConfiguration> parts = TrainingSchedule.CreateParts(whole, 5);

            CollectionAssert.AreEqual(new[] { "3-8", "8-10" }, parts.Select(part => part.StartIteration + "-" + part.EndIteration));

            foreach (TrainingConfiguration part in parts)
            {
                Assert.AreEqual(3, part.ScheduleStartIteration, "The learning rate decreases from the start of the whole training");
                Assert.AreEqual(0.3, part.LearningRate);
                Assert.AreEqual(cancellation.Token, part.CancellationToken);
            }

            Assert.AreEqual(3, whole.StartIteration, "The configuration of the user is not changed");
        }

        [Test]
        public void TrainParts_AfterEveryPart_SameAsWholeTraining()
        {
            SingleNetworkTeacher teacher = CreateTeacher(CreateConfiguration(TrainingAlgorithmType.RProp, 0, 20));
            var finishedParts = new List<int>();

            Assert.IsTrue(teacher.TrainParts(TrainingSchedule.CreateParts(teacher.TrainingConfiguration, 7), "Training",
                                             part => finishedParts.Add(part.EndIteration)));

            CollectionAssert.AreEqual(new[] { 7, 14, 20 }, finishedParts);
            string trainedByParts = File.ReadAllText(_memoryLocation.NetworkMemoryFilePath);

            File.Delete(_memoryLocation.NetworkMemoryFilePath);
            SingleNetworkTeacher wholeTeacher = CreateTeacher(CreateConfiguration(TrainingAlgorithmType.RProp, 0, 20));
            wholeTeacher.Train();

            Assert.AreEqual(File.ReadAllText(_memoryLocation.NetworkMemoryFilePath), trainedByParts);
        }

        [Test]
        public void TrainParts_FailedPart_NextPartsNotTrained()
        {
            double[][] wrongInputs = { new double[] { 0, 0, 0 }, new double[] { 0, 1 }, new double[] { 1, 0 }, new double[] { 1, 1 } };
            SingleNetworkTeacher teacher = CreateTeacher(CreateConfiguration(TrainingAlgorithmType.BProp, 0, 20), wrongInputs);
            var finishedParts = new List<int>();

            Assert.IsFalse(teacher.TrainParts(TrainingSchedule.CreateParts(teacher.TrainingConfiguration, 7), "Training",
                                              part => finishedParts.Add(part.EndIteration)));

            CollectionAssert.IsEmpty(finishedParts);
        }

        [Test]
        public void FacadeCall_NoNetworkOrException_False()
        {
            bool called = false;

            Assert.IsFalse(FacadeCall.TryRun(null, ErrorType.UnknownError, "No network!", () => called = true));
            Assert.IsFalse(called, "The operation is not called without a network");

            Assert.IsFalse(FacadeCall.TryRun(new object(), ErrorType.UnknownError, "No network!", () => throw new InvalidOperationException()));
            Assert.IsFalse(FacadeCall.TryRun(new object(), ErrorType.UnknownError, "No network!", () => false));
            Assert.IsTrue(FacadeCall.TryRun(new object(), ErrorType.UnknownError, "No network!", () => true));
        }

        [Test]
        public void NetworkMemoryKeeper_LoadsAndChecksMemory()
        {
            var keeper = new NetworkMemoryKeeper(Structure, _memoryLocation);
            keeper.LoadInitialNetwork();

            Assert.IsNotNull(keeper.Network);
            Assert.IsTrue(keeper.CheckMemory(null, false));

            File.WriteAllText(_memoryLocation.NetworkMemoryFilePath, "not a memory file");
            Assert.IsFalse(keeper.CheckMemory(null, false));
            Assert.IsFalse(keeper.CheckMemory(Path.Combine(_memoryLocation.FolderPath, "missing"), false), "memory.txt of another folder");
        }

        [Test]
        public void NetworkMemoryKeeper_WrongClearMemory_NoNetwork()
        {
            var otherStructure = new NetworkStructure { InputVectorLength = 2, NeuronsByLayers = new[] { 5, 1 } };
            var keeper = new NetworkMemoryKeeper(otherStructure, _memoryLocation);

            keeper.LoadInitialNetwork();

            Assert.IsNull(keeper.Network);
        }

        [Test]
        public void NetworkMemoryKeeper_LocalBackup_SavesCurrentNetwork()
        {
            var keeper = new NetworkMemoryKeeper(Structure, _memoryLocation);
            keeper.LoadInitialNetwork();

            keeper.BackupMemory(_memoryLocation.FolderPath, ".memory_backups", null, Guid.Empty, null, 7);

            string[] backups = Directory.GetDirectories(Path.Combine(_memoryLocation.FolderPath, ".memory_backups"));

            Assert.AreEqual(1, backups.Length);
            StringAssert.EndsWith("_7", backups[0], "The iterations of the training are in the name of the backup");
            Assert.AreEqual(File.ReadAllText(_memoryLocation.NetworkMemoryFilePath),
                            File.ReadAllText(Path.Combine(backups[0], MemoryLocation.NetworkMemoryFileName)));
        }

        #endregion

        #region 11.4: layers and dependencies

        [Test]
        public void FitnessFunction_SameErrorAsGeneticAlgorithm()
        {
            NetworkParameters parameters = NetworkParameters.FromMemory(FileManager.ReadClearMemory(_memoryLocation), Structure);
            NeuralNetworkGeneticAlg network = NeuralNetworkGeneticAlg.FromChromosome(parameters.ToVector(), Structure);
            double expected = FitnessEvaluator.CalculateError(network, InputSets, OutputSets);

            foreach (bool unsafeMode in new[] { false, true })
            {
                var fitness = new FitnessFunction();
                fitness.CalculateValue(network, InputSets.ToList(), OutputSets.ToList(), unsafeMode);

                Assert.AreEqual(expected, fitness.Value, $"unsafeMode = {unsafeMode}");
            }

            Assert.Less(expected, double.PositiveInfinity);
        }

        [Test]
        public void NetworkStructure_RLConstructors_InputOfEnvironmentAndActions()
        {
            Assert.AreEqual(5, new NetworkStructure(new RLConfigModel { ActionsCount = 2 }, 3).InputVectorLength);
            Assert.AreEqual(5, new NetworkStructure(new RLConfigModelTraining { ActionsCount = 2 }, 3).InputVectorLength);
        }

        #endregion

        #region 11.5: public API surface

        [TestCase(TrainingAlgorithmType.BProp)]
        [TestCase(TrainingAlgorithmType.RProp)]
        [TestCase(TrainingAlgorithmType.ParallelRProp)]
        [TestCase(TrainingAlgorithmType.GeneticAlg)]
        public void UnsafeMode_Ignored_WrongInputLengthFound(TrainingAlgorithmType algorithm)
        {
            double[][] wrongInputs = { new double[] { 0, 0 }, new double[] { 0, 1 }, new double[] { 1, 0, 1 }, new double[] { 1, 1 } };
            string memoryBefore = File.ReadAllText(_memoryLocation.NetworkMemoryFilePath);

            SingleNetworkTeacher teacher = CreateTeacher(CreateConfiguration(algorithm, 0, 5), wrongInputs);
            teacher.SafeTrainingMode = false;

            // Before, the "unsafe" BProp and genetic algorithm and RProp and ParallelRProp in any mode did not check the lengths:
            // the longer example was silently cut to the input of the network
            Assert.DoesNotThrow(() => teacher.Train());

            Assert.IsFalse(teacher.LastTrainingSuccess);
            Assert.AreEqual(memoryBefore, File.ReadAllText(_memoryLocation.NetworkMemoryFilePath));
        }

        [TestCase(TrainingAlgorithmType.BProp)]
        [TestCase(TrainingAlgorithmType.RProp)]
        [TestCase(TrainingAlgorithmType.ParallelRProp)]
        [TestCase(TrainingAlgorithmType.GeneticAlg)]
        public void Canceled_TrainingStopsWithoutSaving(TrainingAlgorithmType algorithm)
        {
            string memoryBefore = File.ReadAllText(_memoryLocation.NetworkMemoryFilePath);

            TrainingConfiguration configuration = CreateConfiguration(algorithm, 0, 5);
            configuration.CancellationToken = new CancellationToken(true);

            SingleNetworkTeacher teacher = CreateTeacher(configuration);

            Assert.Throws<OperationCanceledException>(() => teacher.Train());

            Assert.IsFalse(teacher.LastTrainingSuccess);
            Assert.AreEqual(memoryBefore, File.ReadAllText(_memoryLocation.NetworkMemoryFilePath));

            // The canceled part is not continued: the next training starts from Network with a new trainer
            teacher.TrainingConfiguration = CreateConfiguration(algorithm, 0, 5);
            teacher.Train();
            Assert.IsTrue(teacher.LastTrainingSuccess);
        }

        /// <summary>
        /// Cancels the training when the progress reaches the iteration (the reports come from the training thread)
        /// </summary>
        private sealed class CancelAtIteration : IProgress<TrainingProgress>
        {
            private readonly CancellationTokenSource _cancellation;

            private readonly int _iteration;

            public CancelAtIteration(CancellationTokenSource cancellation, int iteration)
            {
                _cancellation = cancellation;
                _iteration = iteration;
            }

            public void Report(TrainingProgress value)
            {
                if (value.Iteration >= _iteration)
                {
                    _cancellation.Cancel();
                }
            }
        }

        [Test]
        public void ServiceTrain_Canceled_NetworkOfLastFinishedPart()
        {
            string folder = _memoryLocation.FolderPath;
            string inputPath = Path.Combine(folder, "inputSets.txt");
            string outputPath = Path.Combine(folder, "outputSets.txt");

            File.WriteAllLines(inputPath, InputSets.Select(set => string.Join(" ", set)));
            File.WriteAllLines(outputPath, OutputSets.Select(set => string.Join(" ", set)));

            TrainingConfiguration CreateServiceConfiguration(int endIteration) => new TrainingConfiguration
            {
                TrainingAlgorithmType = TrainingAlgorithmType.BProp,
                StartIteration = 0,
                EndIteration = endIteration,
                InputDatasetFilename = inputPath,
                OutputDatasetFilename = outputPath,
                ValidationSetSize = 0,
                LearningRate = 0.5
            };

            string clearMemory = File.ReadAllText(_memoryLocation.ClearMemoryFilePath);

            // The training of the first part only:
            var service = new ServiceEvaNN();
            Assert.IsTrue(service.CreateNetwork(folder, Structure));
            service.Train(CreateServiceConfiguration(10));
            string afterFirstPart = File.ReadAllText(_memoryLocation.NetworkMemoryFilePath);
            double[] answerAfterFirstPart = service.Handle(new double[] { 1, 1 });

            // The same training, canceled in the second part:
            File.WriteAllText(_memoryLocation.NetworkMemoryFilePath, clearMemory);

            var cancellation = new CancellationTokenSource();
            TrainingConfiguration configuration = CreateServiceConfiguration(30);
            configuration.ProgressReportInterval = 1;
            configuration.Progress = new CancelAtIteration(cancellation, 15);
            configuration.CancellationToken = cancellation.Token;

            service = new ServiceEvaNN();
            Assert.IsTrue(service.CreateNetwork(folder, Structure));
            Assert.Throws<OperationCanceledException>(() => service.Train(configuration, iterationsToPause: 10));

            Assert.AreEqual(afterFirstPart, File.ReadAllText(_memoryLocation.NetworkMemoryFilePath), "The canceled part is not saved");
            CollectionAssert.AreEqual(answerAfterFirstPart, service.Handle(new double[] { 1, 1 }), "Handle uses the network of the last finished part");
        }

        [Test]
        public void ServiceTrain_ObsoleteUnsafeOverload_SameTraining()
        {
            string folder = _memoryLocation.FolderPath;
            string inputPath = Path.Combine(folder, "inputSets.txt");
            string outputPath = Path.Combine(folder, "outputSets.txt");

            File.WriteAllLines(inputPath, InputSets.Select(set => string.Join(" ", set)));
            File.WriteAllLines(outputPath, OutputSets.Select(set => string.Join(" ", set)));

            var configuration = new TrainingConfiguration
            {
                TrainingAlgorithmType = TrainingAlgorithmType.BProp,
                StartIteration = 0,
                EndIteration = 10,
                InputDatasetFilename = inputPath,
                OutputDatasetFilename = outputPath,
                ValidationSetSize = 0
            };

            string clearMemory = File.ReadAllText(_memoryLocation.ClearMemoryFilePath);

            var service = new ServiceEvaNN();
            Assert.IsTrue(service.CreateNetwork(folder, Structure));
            service.Train(configuration, false, unsafeTrainingMode: true, iterationsToPause: 5);
            string obsoleteWay = File.ReadAllText(_memoryLocation.NetworkMemoryFilePath);

            File.WriteAllText(_memoryLocation.NetworkMemoryFilePath, clearMemory);
            service = new ServiceEvaNN();
            Assert.IsTrue(service.CreateNetwork(folder, Structure));
            service.Train(configuration, false, 5);

            Assert.AreEqual(obsoleteWay, File.ReadAllText(_memoryLocation.NetworkMemoryFilePath));
        }

        [Test]
        public void TrainObject_PropertiesOfFields()
        {
            double[] vector = { 1, 2 };
            var trainObject = new TrainObject("name", vector);

            Assert.AreEqual("name", trainObject.Content);
            Assert.AreSame(vector, trainObject.VectorValues);
            Assert.AreEqual(trainObject._content, trainObject.Content);
            Assert.AreSame(trainObject._vectorValues, trainObject.VectorValues);
        }

        [Test]
        public void CloneGeneration_ChromosomesCopied()
        {
            var generation = new List<List<double>> { new List<double> { 1, 2 }, new List<double> { 3 } };

            List<List<double>> clone = generation.CloneGeneration();
            clone[0][0] = 10;

            // Before, the clone shared the chromosomes with the generation:
            Assert.AreEqual(1, generation[0][0]);
            CollectionAssert.AreEqual(new[] { 3.0 }, clone[1]);
            Assert.AreNotSame(generation[1], clone[1]);
        }

        private static IEnumerable<TestCaseData> WrongStructures()
        {
            yield return new TestCaseData(new NetworkStructure { InputVectorLength = 2, NeuronsByLayers = new[] { 3, 1 }, Alpha = double.NaN }).SetName("Alpha NaN");
            yield return new TestCaseData(new NetworkStructure { InputVectorLength = 2, NeuronsByLayers = new[] { 3, 1 }, Alpha = double.PositiveInfinity }).SetName("Alpha +Infinity");
            yield return new TestCaseData(new NetworkStructure { InputVectorLength = 2, NeuronsByLayers = new[] { 3, 1 }, ActivationFunction = (ActivationFunction)99 }).SetName("Undefined activation function");
            yield return new TestCaseData(new NetworkStructure { InputVectorLength = 2, NeuronsByLayers = new[] { 3, -1 } }).SetName("Negative layer");
            yield return new TestCaseData(new NetworkStructure { InputVectorLength = 2, NeuronsByLayers = null }).SetName("No layers");
        }

        [TestCaseSource(nameof(WrongStructures))]
        public void CreateNetwork_WrongStructure_FalseAlsoWithClearMemory(NetworkStructure structure)
        {
            // The clear memory of the folder exists (Setup): before, only its metadata was compared with the structure,
            // and Alpha and ActivationFunction were not checked at all
            Assert.IsTrue(File.Exists(_memoryLocation.ClearMemoryFilePath));

            Assert.IsFalse(FileManager.PrepareMemory(_memoryLocation, structure));
            Assert.IsFalse(new ServiceEvaNN().CreateNetwork(_memoryLocation.FolderPath, structure));
        }

        #endregion
    }
}
