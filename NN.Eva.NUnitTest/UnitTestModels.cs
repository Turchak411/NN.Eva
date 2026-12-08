using System;
using System.Collections.Generic;
using NN.Eva.Models;
using NN.Eva.Models.RL;
using NUnit.Framework;
using NUnit.Framework.Legacy;

namespace NN.Eva.NUnitTest
{
    /// <summary>
    /// Defaults and checks of the models. Before, the tests checked ClassicAssert.IsNotNull of a just created object
    /// (always true, for the structure TrainObject - by definition)
    /// </summary>
    public class UnitTestModels
    {
        [Test]
        public void NetworkStructure_Valid_NoProblem()
        {
            var structure = new NetworkStructure { InputVectorLength = 2, NeuronsByLayers = new[] { 3, 1 } };

            ClassicAssert.IsNull(structure.FindProblem());
            ClassicAssert.AreEqual(ActivationFunction.Sigmoid, structure.ActivationFunction, "Default activation function (as before)");
            ClassicAssert.AreEqual(1.0, structure.Alpha);
        }

        private static IEnumerable<TestCaseData> InvalidStructures()
        {
            yield return new TestCaseData(new NetworkStructure { InputVectorLength = 0, NeuronsByLayers = new[] { 1 } }).SetName("NoInputs");
            yield return new TestCaseData(new NetworkStructure { InputVectorLength = 2, NeuronsByLayers = null }).SetName("NullLayers");
            yield return new TestCaseData(new NetworkStructure { InputVectorLength = 2, NeuronsByLayers = Array.Empty<int>() }).SetName("NoLayers");
            yield return new TestCaseData(new NetworkStructure { InputVectorLength = 2, NeuronsByLayers = new[] { 3, 0 } }).SetName("EmptyLayer");
            yield return new TestCaseData(new NetworkStructure { InputVectorLength = 2, NeuronsByLayers = new[] { 1 }, Alpha = double.NaN }).SetName("AlphaNaN");
            yield return new TestCaseData(new NetworkStructure { InputVectorLength = 2, NeuronsByLayers = new[] { 1 }, Alpha = double.PositiveInfinity }).SetName("AlphaInfinity");
            yield return new TestCaseData(new NetworkStructure { InputVectorLength = 2, NeuronsByLayers = new[] { 1 }, ActivationFunction = (ActivationFunction)99 }).SetName("UnknownFunction");
        }

        [TestCaseSource(nameof(InvalidStructures))]
        public void NetworkStructure_Invalid_Problem(NetworkStructure structure)
        {
            ClassicAssert.IsNotNull(structure.FindProblem());
        }

        [Test]
        public void TrainingConfiguration_Defaults()
        {
            var configuration = new TrainingConfiguration();

            ClassicAssert.AreEqual(TrainingAlgorithmType.BProp, configuration.TrainingAlgorithmType);
            ClassicAssert.AreEqual(0.01, configuration.LearningRate);
            ClassicAssert.AreEqual(150000, configuration.LearningRateDecayIterations);
            ClassicAssert.AreEqual(0, configuration.ValidationSetSize);
            ClassicAssert.AreEqual(100, configuration.ProgressReportInterval);
            ClassicAssert.AreEqual("Memory", configuration.MemoryFolder);
            ClassicAssert.IsNull(configuration.DatasetColumnSeparator);
            ClassicAssert.IsFalse(configuration.DatasetHasHeader);
            ClassicAssert.IsFalse(configuration.ShuffleTrainingSets);
            ClassicAssert.IsNull(configuration.Progress);
            ClassicAssert.IsNotNull(configuration.GeneticAlgorithmSettings);
        }

        [Test]
        public void TrainingConfiguration_InvalidValues_Throw()
        {
            var configuration = new TrainingConfiguration();

            Assert.Throws<ArgumentOutOfRangeException>(() => configuration.ValidationSetSize = -1);
            Assert.Throws<ArgumentOutOfRangeException>(() => configuration.ValidationSetSize = 101);
            Assert.Throws<ArgumentOutOfRangeException>(() => configuration.LearningRate = 0);
            Assert.Throws<ArgumentOutOfRangeException>(() => configuration.LearningRate = double.NaN);
            Assert.Throws<ArgumentOutOfRangeException>(() => configuration.LearningRate = double.PositiveInfinity);
            Assert.Throws<ArgumentOutOfRangeException>(() => configuration.LearningRateDecayIterations = -1);
            Assert.Throws<ArgumentNullException>(() => configuration.GeneticAlgorithmSettings = null);
            Assert.Throws<ArgumentException>(() => configuration.DatasetColumnSeparator = '.');

            // The configuration is not changed by a refused value:
            ClassicAssert.AreEqual(0, configuration.ValidationSetSize);
            ClassicAssert.AreEqual(0.01, configuration.LearningRate);
        }

        [TestCase(null)]
        [TestCase("")]
        [TestCase("  ")]
        public void MemoryFolder_NotSet_DefaultFolder(string? memoryFolder)
        {
            ClassicAssert.AreEqual("Memory", new TrainingConfiguration { MemoryFolder = memoryFolder }.MemoryFolder);
            ClassicAssert.AreEqual("Memory", new TrainingConfigurationLite { MemoryFolder = memoryFolder }.MemoryFolder);
        }

        [Test]
        public void TrainObject_PropertiesAndFieldsAreTheSame()
        {
            double[] vector = { 0.5, 1.5 };
            var trainObject = new TrainObject("row", vector);

            ClassicAssert.AreEqual("row", trainObject.Content);
            ClassicAssert.AreSame(vector, trainObject.VectorValues);
            ClassicAssert.AreEqual(trainObject._content, trainObject.Content, "The obsolete fields work as before");
            ClassicAssert.AreSame(trainObject._vectorValues, trainObject.VectorValues);
        }

        [Test]
        public void RLConfigModelTraining_Defaults()
        {
            var configModel = new RLConfigModelTraining(new RLConfigModel { ActionsCount = 3 });

            ClassicAssert.AreEqual(3, configModel.ActionsCount);
            ClassicAssert.AreEqual(0.1, configModel.PositivePrice);
            ClassicAssert.AreEqual(-0.1, configModel.NegativePrice);
            ClassicAssert.AreEqual(0.0, configModel.GreedyChance);
            CollectionAssert.IsEmpty(configModel.MainTail);
            CollectionAssert.IsEmpty(configModel.FantomTail);
        }
    }
}
