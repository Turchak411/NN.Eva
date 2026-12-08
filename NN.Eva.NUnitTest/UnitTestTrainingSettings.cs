using System;
using System.IO;
using System.Linq;
using NN.Eva.Core;
using NN.Eva.Models;
using NN.Eva.Services;
using NN.Eva.Services.WeightsGenerator;
using NUnit.Framework;
using NUnit.Framework.Legacy;

namespace NN.Eva.NUnitTest
{
    /// <summary>
    /// BProp settings: learning rate, order of the examples, initial weights (4.6)
    /// </summary>
    public class UnitTestTrainingSettings
    {
        private static readonly NetworkStructure Structure = new NetworkStructure { InputVectorLength = 2, NeuronsByLayers = new[] { 3, 1 } };

        private MemoryLocation _memoryLocation;

        [SetUp]
        public void Setup()
        {
            string memoryFolder = Path.Combine(TestContext.CurrentContext.WorkDirectory, "TrainingSettingsTest");

            if (Directory.Exists(memoryFolder))
            {
                Directory.Delete(memoryFolder, true);
            }

            _memoryLocation = new MemoryLocation(memoryFolder);
            ClassicAssert.IsTrue(FileManager.PrepareMemory(_memoryLocation, Structure));
        }

        #region Learning rate

        [Test]
        public void LearningRate_CountedFromStartOfTraining()
        {
            var configuration = new TrainingConfiguration { StartIteration = 400000, EndIteration = 700000 };

            // Before: 0.01 · 0.1^(400000 / 150000) ≈ 2·10⁻⁵ at the first iteration
            ClassicAssert.AreEqual(0.01, SingleNetworkTeacher.GetLearningRate(configuration, 400000), 1e-15);
            ClassicAssert.AreEqual(0.001, SingleNetworkTeacher.GetLearningRate(configuration, 550000), 1e-15);

            // A part of the training continues the schedule of the whole training:
            TrainingConfiguration part = configuration.ForPart(550000, 600000);
            ClassicAssert.AreEqual(0.001, SingleNetworkTeacher.GetLearningRate(part, 550000), 1e-15);
        }

        [Test]
        public void LearningRate_Configurable()
        {
            var configuration = new TrainingConfiguration { StartIteration = 0, EndIteration = 100, LearningRate = 0.5, LearningRateDecayIterations = 10 };
            ClassicAssert.AreEqual(0.5, SingleNetworkTeacher.GetLearningRate(configuration, 0), 1e-15);
            ClassicAssert.AreEqual(0.05, SingleNetworkTeacher.GetLearningRate(configuration, 10), 1e-15);

            configuration.LearningRateDecayIterations = 0;
            ClassicAssert.AreEqual(0.5, SingleNetworkTeacher.GetLearningRate(configuration, 99), "0 - the rate does not decrease");
        }

        [TestCase(0.0)]
        [TestCase(-0.1)]
        [TestCase(double.NaN)]
        [TestCase(double.PositiveInfinity)]
        public void LearningRate_Wrong_Throws(double learningRate)
        {
            Assert.Throws<ArgumentOutOfRangeException>(() => new TrainingConfiguration { LearningRate = learningRate });
        }

        [Test]
        public void LearningRateDecayIterations_Negative_Throws()
        {
            Assert.Throws<ArgumentOutOfRangeException>(() => new TrainingConfiguration { LearningRateDecayIterations = -1 });
        }

        [Test]
        public void ForPart_CopiesAllSettings()
        {
            var configuration = new TrainingConfiguration
            {
                TrainingAlgorithmType = TrainingAlgorithmType.RProp,
                StartIteration = 10,
                EndIteration = 100,
                MemoryFolder = "Folder",
                DatasetColumnSeparator = ';',
                ValidationSetSize = 20,
                LearningRate = 0.3,
                LearningRateDecayIterations = 7,
                ShuffleTrainingSets = true,
                ShuffleSeed = 5,
                ProgressReportInterval = 3,
                Progress = new Progress<TrainingProgress>(),
                GeneticAlgorithmSettings = new GeneticAlgorithmSettings { PopulationSize = 4 }
            };

            TrainingConfiguration part = configuration.ForPart(40, 70);

            ClassicAssert.AreEqual(3, part.ProgressReportInterval);
            ClassicAssert.AreSame(configuration.Progress, part.Progress);
            ClassicAssert.AreSame(configuration.GeneticAlgorithmSettings, part.GeneticAlgorithmSettings);

            ClassicAssert.AreEqual(40, part.StartIteration);
            ClassicAssert.AreEqual(70, part.EndIteration);
            ClassicAssert.AreEqual(10, part.ScheduleStartIteration);
            ClassicAssert.AreEqual(TrainingAlgorithmType.RProp, part.TrainingAlgorithmType);
            ClassicAssert.AreEqual("Folder", part.MemoryFolder);
            ClassicAssert.AreEqual(';', part.DatasetColumnSeparator);
            ClassicAssert.AreEqual(20, part.ValidationSetSize);
            ClassicAssert.AreEqual(0.3, part.LearningRate);
            ClassicAssert.AreEqual(7, part.LearningRateDecayIterations);
            ClassicAssert.IsTrue(part.ShuffleTrainingSets);
            ClassicAssert.AreEqual(5, part.ShuffleSeed);

            ClassicAssert.AreEqual(10, configuration.StartIteration, "The configuration of the user is not changed");
            ClassicAssert.IsNull(configuration.ScheduleStartIteration);
        }

        #endregion

        #region Order of the examples

        /// <summary>
        /// BProp training from the clear memory by parts of one teacher; returns the trained memory file
        /// </summary>
        private string TrainBProp(bool shuffle, int? seed, int iterations, int iterationsToPause)
        {
            File.Delete(_memoryLocation.NetworkMemoryFilePath);

            var configuration = new TrainingConfiguration
            {
                TrainingAlgorithmType = TrainingAlgorithmType.BProp,
                StartIteration = 0,
                EndIteration = iterations,
                LearningRate = 0.5,
                ShuffleTrainingSets = shuffle,
                ShuffleSeed = seed
            };

            var teacher = new SingleNetworkTeacher
            {
                Network = new NeuralNetwork(FileManager.ReadClearMemory(_memoryLocation), Structure),
                NetworkStructure = Structure,
                InputDatasets = new[] { new double[] { 0, 0 }, new double[] { 0, 1 }, new double[] { 1, 0 }, new double[] { 1, 1 } },
                OutputDatasets = new[] { new double[] { 0 }, new double[] { 0 }, new double[] { 0 }, new double[] { 1 } },
                MemoryLocation = _memoryLocation
            };

            foreach (var part in TrainingSchedule.Split(0, iterations, iterationsToPause))
            {
                teacher.TrainingConfiguration = configuration.ForPart(part.Start, part.End);
                teacher.Train();
                ClassicAssert.IsTrue(teacher.LastTrainingSuccess);
            }

            return File.ReadAllText(_memoryLocation.NetworkMemoryFilePath);
        }

        [Test]
        public void Shuffle_ReproducibleAndIndependentOfPauses()
        {
            string shuffled = TrainBProp(true, 5, 30, -1);

            ClassicAssert.AreEqual(shuffled, TrainBProp(true, 5, 30, -1), "The same seed gives the same result");
            ClassicAssert.AreEqual(shuffled, TrainBProp(true, 5, 30, 7), "The order of an iteration does not depend on the parts");
            ClassicAssert.AreNotEqual(shuffled, TrainBProp(false, null, 30, -1), "Control: the dataset order gives another result");
            ClassicAssert.AreNotEqual(shuffled, TrainBProp(true, 6, 30, -1), "Control: another seed gives another order");
        }

        [Test]
        public void Shuffle_IsPermutation()
        {
            int[] items = Enumerable.Range(0, 50).ToArray();

            SingleNetworkTeacher.Shuffle(items, new Random(3));

            CollectionAssert.AreEquivalent(Enumerable.Range(0, 50), items);
            CollectionAssert.AreNotEqual(Enumerable.Range(0, 50), items);
        }

        #endregion

        #region Initial weights

        [Test]
        public void ClearMemory_XavierWeightsAndZeroBiases()
        {
            var structure = new NetworkStructure { InputVectorLength = 100, NeuronsByLayers = new[] { 50, 3 } };
            var location = new MemoryLocation(Path.Combine(TestContext.CurrentContext.WorkDirectory, "XavierTest"));

            if (Directory.Exists(location.FolderPath))
            {
                Directory.Delete(location.FolderPath, true);
            }

            ClassicAssert.IsTrue(FileManager.PrepareMemory(location, structure));
            NetworkMemory memory = FileManager.ReadClearMemory(location);

            for (int layer = 0; layer < structure.NeuronsByLayers.Length; layer++)
            {
                int inputsCount = layer == 0 ? structure.InputVectorLength : structure.NeuronsByLayers[layer - 1];
                double limit = Math.Sqrt(6.0 / (inputsCount + structure.NeuronsByLayers[layer]));

                double[] weights = Enumerable.Range(0, structure.NeuronsByLayers[layer])
                                             .SelectMany(neuron => memory.GetNeuron(layer, neuron).Weights).ToArray();

                // Before: [-0.5, 0.5) for any number of inputs
                ClassicAssert.LessOrEqual(weights.Max(Math.Abs), limit, $"layer {layer}");
                ClassicAssert.Greater(weights.Max(Math.Abs), limit * 0.8, $"layer {layer}: the whole range is used");

                for (int neuron = 0; neuron < structure.NeuronsByLayers[layer]; neuron++)
                {
                    NeuronMemory neuronMemory = memory.GetNeuron(layer, neuron);
                    ClassicAssert.AreEqual(0.0, neuronMemory.OffsetValue * neuronMemory.OffsetWeight, "Bias 0 (before: 0.5 · (-1))");
                }
            }

            ClassicAssert.AreEqual(Math.Sqrt(6.0 / 150), Generator.GetXavierLimit(100, 50), 1e-15);
        }

        #endregion
    }
}
