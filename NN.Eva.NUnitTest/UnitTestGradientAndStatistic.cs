using System;
using System.Collections.Generic;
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
    /// Numerical check of the BProp gradient and the statistic of training (review 14.1: there were no tests of them)
    /// </summary>
    public class UnitTestGradientAndStatistic
    {
        #region Gradient

        private static readonly NetworkStructure[] GradientStructures =
        {
            new NetworkStructure { InputVectorLength = 3, NeuronsByLayers = new[] { 4, 2 }, ActivationFunction = ActivationFunction.Sigmoid, Alpha = 1 },
            new NetworkStructure { InputVectorLength = 3, NeuronsByLayers = new[] { 4, 3, 2 }, ActivationFunction = ActivationFunction.Sigmoid, Alpha = 0.7 },
            new NetworkStructure { InputVectorLength = 3, NeuronsByLayers = new[] { 4, 2 }, ActivationFunction = ActivationFunction.Th, Alpha = 1 },
            new NetworkStructure { InputVectorLength = 3, NeuronsByLayers = new[] { 4, 2 }, ActivationFunction = ActivationFunction.SoftPlus, Alpha = 1 }
        };

        private static readonly double[] Input = { 0.3, -0.8, 0.5 };

        private static readonly double[] Target = { 0.2, 0.9 };

        /// <summary>
        /// Weights and biases of the network in the order of NetworkParameters.ToVector, all of them random (seeded)
        /// </summary>
        private static List<double> CreateParameters(NetworkStructure structure)
        {
            var rnd = new Random(11);
            List<double> parameters = new Generator().GenerateWeightsVector(structure, rnd);

            while (parameters.Count < NetworkParameters.GetVectorLength(structure.InputVectorLength, structure.NeuronsByLayers))
            {
                parameters.Add(rnd.NextDouble() - 0.5);
            }

            return parameters;
        }

        private static NeuralNetwork CreateNetwork(IReadOnlyList<double> parameters, NetworkStructure structure)
        {
            return new NeuralNetwork(NetworkParameters.FromVector(parameters, structure), structure);
        }

        /// <summary>
        /// Error of BProp: ½·Σ(target - output)²
        /// </summary>
        private static double GetError(IReadOnlyList<double> parameters, NetworkStructure structure)
        {
            string errorText = "";
            double[] output = CreateNetwork(parameters, structure).Handle(Input, ref errorText);

            return 0.5 * output.Select((value, i) => (Target[i] - value) * (Target[i] - value)).Sum();
        }

        [TestCaseSource(nameof(GradientStructures))]
        public void BPropStep_IsMinusLearningRateTimesNumericalGradient(NetworkStructure structure)
        {
            List<double> parameters = CreateParameters(structure);

            // A tiny step: the change of every parameter is -learningRate·∂E/∂p (the layers are updated one after another,
            // which differs from the exact gradient by O(learningRate))
            const double learningRate = 1e-6;

            NeuralNetwork network = CreateNetwork(parameters, structure);
            double error = network.Teach(Input, Target, learningRate);
            List<double> stepped = network.ExportParameters().ToVector();

            ClassicAssert.AreEqual(GetError(parameters, structure), error, 1e-12, "Teach returns the error before the step");

            const double h = 1e-6;

            for (int i = 0; i < parameters.Count; i++)
            {
                var plus = new List<double>(parameters);
                var minus = new List<double>(parameters);
                plus[i] += h;
                minus[i] -= h;

                double numericalGradient = (GetError(plus, structure) - GetError(minus, structure)) / (2 * h);
                double bpropGradient = -(stepped[i] - parameters[i]) / learningRate;

                ClassicAssert.AreEqual(numericalGradient, bpropGradient, 1e-5 + 1e-3 * Math.Abs(numericalGradient),
                                $"Parameter {i} of {parameters.Count} (weights, then biases)");
            }
        }

        #endregion

        #region Statistic

        [Test]
        public void IsClassificationSet_OnlyZerosAndOnes()
        {
            ClassicAssert.IsTrue(NetworksTeacher.IsClassificationSet(new List<double[]> { new double[] { 0, 1 }, new double[] { 1, 1 } }));
            ClassicAssert.IsFalse(NetworksTeacher.IsClassificationSet(new List<double[]> { new double[] { 0, 1 }, new double[] { 0.5, 1 } }));
        }

        [TestCase(new double[] { 1, 0 }, new double[] { 0.51, 0.49 }, true)]
        [TestCase(new double[] { 1, 0 }, new double[] { 0.5, 0.2 }, true)]
        [TestCase(new double[] { 1, 0 }, new double[] { 0.49, 0.2 }, false)]
        [TestCase(new double[] { 1, 0 }, new double[] { 0.9, 0.5 }, false)]
        [TestCase(new double[] { 1, 0 }, new double[] { 0.9 }, false)]
        public void IsAnswerCorrect_Classification_SideOfThreshold(double[] expected, double[] actual, bool isCorrect)
        {
            ClassicAssert.AreEqual(isCorrect, NetworksTeacher.IsAnswerCorrect(expected, actual, true));
        }

        [TestCase(0.5, 0.509, true)]
        [TestCase(0.5, 0.511, false)]
        [TestCase(-0.5, -0.491, true)]
        [TestCase(-0.5, -0.489, false)]
        [TestCase(0.0, 0.0, true)]
        [TestCase(0.0, 0.001, false)]
        public void IsAnswerCorrect_Regression_TwoPercentOfTarget(double expected, double actual, bool isCorrect)
        {
            ClassicAssert.AreEqual(isCorrect, NetworksTeacher.IsAnswerCorrect(new[] { expected }, new[] { actual }, false));
        }

        [Test]
        public void CalculateStatistic_CountsCorrectAnswersOfAllRows()
        {
            string folder = Path.Combine(TestContext.CurrentContext.WorkDirectory, "StatisticTest");

            if (Directory.Exists(folder))
            {
                Directory.Delete(folder, true);
            }

            Directory.CreateDirectory(folder);

            var structure = new NetworkStructure { InputVectorLength = 2, NeuronsByLayers = new[] { 8, 1 } };
            var location = new MemoryLocation(Path.Combine(folder, "Memory"));
            Directory.CreateDirectory(location.ClearMemoryFolderPath);
            new Generator().GenerateMemory(2, structure.NeuronsByLayers, location.ClearMemoryFilePath, new Random(1));

            var network = new ServiceEvaNN();
            ClassicAssert.IsTrue(network.CreateNetwork(location.FolderPath, structure));

            string inputPath = Path.Combine(folder, "inputSets.txt");
            string outputPath = Path.Combine(folder, "outputSets.txt");
            File.WriteAllLines(inputPath, new[] { "0 0", "0 1", "1 0", "1 1" });
            File.WriteAllLines(outputPath, new[] { "0", "0", "0", "1" });

            var configuration = new TrainingConfiguration
            {
                TrainingAlgorithmType = TrainingAlgorithmType.RProp,
                EndIteration = 100,
                InputDatasetFilename = inputPath,
                OutputDatasetFilename = outputPath,
                ProgressReportInterval = 0
            };

            network.Train(configuration, false);

            // The rows the network answers wrongly are counted as failed: the last target is changed
            File.WriteAllLines(outputPath, new[] { "0", "0", "0", "0" });

            using (var log = CapturingLogger.Capture())
            {
                network.CalculateStatistic(configuration);

                StringAssert.StartsWith("Test passed: 3\nTest failed: 1\nPercent learned: 75",
                                        log.Entries.Single(e => e.Message.StartsWith("Test passed", StringComparison.Ordinal)).Message);
            }
        }

        #endregion
    }
}
