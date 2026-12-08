using System;
using System.Collections.Generic;
using NN.Eva.Models;
using NN.Eva.Models.RL;
using NUnit.Framework;

namespace NN.Eva.NUnitTest
{
    /// <summary>
    /// Defaults and checks of the models. Before, the tests checked Assert.IsNotNull of a just created object
    /// (always true, for the structure TrainObject - by definition)
    /// </summary>
    public class UnitTestModels
    {
        [Test]
        public void NetworkStructure_Valid_NoProblem()
        {
            var structure = new NetworkStructure { InputVectorLength = 2, NeuronsByLayers = new[] { 3, 1 } };

            Assert.IsNull(structure.FindProblem());
            Assert.AreEqual(ActivationFunction.Sigmoid, structure.ActivationFunction, "Default activation function (as before)");
            Assert.AreEqual(1.0, structure.Alpha);
        }

        private static IEnumerable<TestCaseData> InvalidStructures()
        {
            yield return new TestCaseData(new NetworkStructure { InputVectorLength = 0, NeuronsByLayers = new[] { 1 } }).SetName("NoInputs");
            yield return new TestCaseData(new NetworkStructure { InputVectorLength = 2, NeuronsByLayers = null }).SetName("NullLayers");
            yield return new TestCaseData(new NetworkStructure { InputVectorLength = 2, NeuronsByLayers = new int[0] }).SetName("NoLayers");
            yield return new TestCaseData(new NetworkStructure { InputVectorLength = 2, NeuronsByLayers = new[] { 3, 0 } }).SetName("EmptyLayer");
            yield return new TestCaseData(new NetworkStructure { InputVectorLength = 2, NeuronsByLayers = new[] { 1 }, Alpha = double.NaN }).SetName("AlphaNaN");
            yield return new TestCaseData(new NetworkStructure { InputVectorLength = 2, NeuronsByLayers = new[] { 1 }, Alpha = double.PositiveInfinity }).SetName("AlphaInfinity");
            yield return new TestCaseData(new NetworkStructure { InputVectorLength = 2, NeuronsByLayers = new[] { 1 }, ActivationFunction = (ActivationFunction)99 }).SetName("UnknownFunction");
        }

        [TestCaseSource(nameof(InvalidStructures))]
        public void NetworkStructure_Invalid_Problem(NetworkStructure structure)
        {
            Assert.IsNotNull(structure.FindProblem());
        }

        [Test]
        public void TrainingConfiguration_Defaults()
        {
            var configuration = new TrainingConfiguration();

            Assert.AreEqual(TrainingAlgorithmType.BProp, configuration.TrainingAlgorithmType);
            Assert.AreEqual(0.01, configuration.LearningRate);
            Assert.AreEqual(150000, configuration.LearningRateDecayIterations);
            Assert.AreEqual(0, configuration.ValidationSetSize);
            Assert.AreEqual(100, configuration.ProgressReportInterval);
            Assert.AreEqual("Memory", configuration.MemoryFolder);
            Assert.IsNull(configuration.DatasetColumnSeparator);
            Assert.IsFalse(configuration.DatasetHasHeader);
            Assert.IsFalse(configuration.ShuffleTrainingSets);
            Assert.IsNull(configuration.Progress);
            Assert.IsNotNull(configuration.GeneticAlgorithmSettings);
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
            Assert.AreEqual(0, configuration.ValidationSetSize);
            Assert.AreEqual(0.01, configuration.LearningRate);
        }

        [TestCase(null)]
        [TestCase("")]
        [TestCase("  ")]
        public void MemoryFolder_NotSet_DefaultFolder(string memoryFolder)
        {
            Assert.AreEqual("Memory", new TrainingConfiguration { MemoryFolder = memoryFolder }.MemoryFolder);
            Assert.AreEqual("Memory", new TrainingConfigurationLite { MemoryFolder = memoryFolder }.MemoryFolder);
        }

        [Test]
        public void TrainObject_PropertiesAndFieldsAreTheSame()
        {
            double[] vector = { 0.5, 1.5 };
            var trainObject = new TrainObject("row", vector);

            Assert.AreEqual("row", trainObject.Content);
            Assert.AreSame(vector, trainObject.VectorValues);
            Assert.AreEqual(trainObject._content, trainObject.Content, "The obsolete fields work as before");
            Assert.AreSame(trainObject._vectorValues, trainObject.VectorValues);
        }

        [Test]
        public void RLConfigModelTraining_Defaults()
        {
            var configModel = new RLConfigModelTraining(new RLConfigModel { ActionsCount = 3 });

            Assert.AreEqual(3, configModel.ActionsCount);
            Assert.AreEqual(0.1, configModel.PositivePrice);
            Assert.AreEqual(-0.1, configModel.NegativePrice);
            Assert.AreEqual(0.0, configModel.GreedyChance);
            CollectionAssert.IsEmpty(configModel.MainTail);
            CollectionAssert.IsEmpty(configModel.FantomTail);
        }
    }
}
