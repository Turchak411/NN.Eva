using System;
using System.IO;
using System.Linq;
using NN.Eva.Core;
using NN.Eva.Core.GeneticAlgorithm;
using NN.Eva.Core.ResilientPropagation;
using NN.Eva.Core.ResilientPropagation.ActivationFunctions;
using NN.Eva.Models;
using NN.Eva.Services;
using NUnit.Framework;
using NUnit.Framework.Legacy;

namespace NN.Eva.NUnitTest
{
    /// <summary>
    /// One model of the parameters for BProp, RProp and the genetic algorithm (11.1): one forward pass, one memory reader
    /// and writer, one chromosome layout; the trained network goes from one algorithm to another in memory, not through memory.txt
    /// </summary>
    public class UnitTestNetworkParameters
    {
        private static readonly NetworkStructure Structure = new NetworkStructure
        {
            InputVectorLength = 3,
            NeuronsByLayers = new[] { 4, 2 },
            Alpha = 1.5,
            ActivationFunction = ActivationFunction.Th
        };

        private static readonly double[][] Inputs =
        {
            new double[] { 0.1, 0.9, -0.4 },
            new double[] { 1.0, 0.0, 0.5 },
            new double[] { -0.7, 0.3, 0.2 }
        };

        private MemoryLocation _memoryLocation;

        [SetUp]
        public void Setup()
        {
            string memoryFolder = Path.Combine(TestContext.CurrentContext.WorkDirectory, "NetworkParametersTest");

            if (Directory.Exists(memoryFolder))
            {
                Directory.Delete(memoryFolder, true);
            }

            _memoryLocation = new MemoryLocation(memoryFolder);
            ClassicAssert.IsTrue(FileManager.PrepareMemory(_memoryLocation, Structure));
        }

        private static NetworkParameters CreateParameters(int seed)
        {
            var rnd = new Random(seed);

            return NetworkParameters.FromVector(Enumerable.Range(0, Chromosome.Length(Structure)).Select(_ => rnd.NextDouble() * 2 - 1).ToList(),
                                                Structure);
        }

        private static void AssertEqual(NetworkParameters expected, NetworkParameters actual)
        {
            ClassicAssert.AreEqual(expected.InputVectorLength, actual.InputVectorLength);
            CollectionAssert.AreEqual(expected.ToVector(), actual.ToVector());
        }

        [Test]
        public void AllAlgorithms_SameParameters_SameAnswers()
        {
            NetworkParameters parameters = CreateParameters(1);
            IActivationFunction function = ActivationFunctionFactory.Create(Structure);

            var bProp = new NeuralNetwork(parameters, Structure);
            var rProp = new NeuralNetworkRProp(function, Structure, parameters);
            var parallelRProp = new MultiThreadNeuralNetworkRProp(function, Structure, parameters);
            var geneticAlg = NeuralNetworkGeneticAlg.FromChromosome(parameters.ToVector(), Structure);

            foreach (double[] input in Inputs)
            {
                double[] expected = parameters.Compute(function, input);

                // Exactly equal: all of them compute a neuron by NetworkParameters.ComputeNeuron
                CollectionAssert.AreEqual(expected, bProp.HandleUnsafe(input), "BProp");
                CollectionAssert.AreEqual(expected, rProp.Compute(input), "RProp");
                CollectionAssert.AreEqual(expected, parallelRProp.Compute(input), "ParallelRProp");
                CollectionAssert.AreEqual(expected, geneticAlg.HandleUnsafe(input), "Genetic algorithm");
            }
        }

        [Test]
        public void ExportParameters_EveryAlgorithm_SameParametersAndIndependentCopy()
        {
            NetworkParameters parameters = CreateParameters(2);
            IActivationFunction function = ActivationFunctionFactory.Create(Structure);

            var bProp = new NeuralNetwork(parameters, Structure);
            var rProp = new NeuralNetworkRProp(function, Structure, parameters);

            AssertEqual(parameters, bProp.ExportParameters());
            AssertEqual(parameters, rProp.ExportParameters());

            // The networks copy the arrays: training one does not change the parameters or the other network
            rProp.Train(Inputs, new[] { new double[] { 0, 1 }, new double[] { 1, 0 }, new double[] { 0, 0 } });

            AssertEqual(CreateParameters(2), parameters);
            AssertEqual(parameters, bProp.ExportParameters());
            CollectionAssert.AreNotEqual(parameters.ToVector(), rProp.ExportParameters().ToVector());
        }

        [Test]
        public void SaveAndFromMemory_RoundTrip()
        {
            NetworkParameters parameters = CreateParameters(3);
            string path = _memoryLocation.NetworkMemoryFilePath;

            parameters.Save(path);

            AssertEqual(parameters, NetworkParameters.FromMemory(FileManager.ReadMemoryFile(path), Structure));
            // The chromosome of the file is the same vector:
            CollectionAssert.AreEqual(parameters.ToVector(), Chromosome.Load(path, Structure));
            ClassicAssert.IsTrue(new MemoryChecker().IsValid(path, Structure));
        }

        [Test]
        public void SaveMemory_EveryAlgorithm_SameFile()
        {
            NetworkParameters parameters = CreateParameters(4);
            string folder = _memoryLocation.FolderPath;

            parameters.Save(Path.Combine(folder, "parameters.txt"));
            new NeuralNetwork(parameters, Structure).SaveMemory(Path.Combine(folder, "bProp.txt"), Structure);
            new NeuralNetworkRProp(ActivationFunctionFactory.Create(Structure), Structure, parameters).SaveMemory(Path.Combine(folder, "rProp.txt"), Structure);
            Chromosome.Save(parameters.ToVector(), Structure, Path.Combine(folder, "geneticAlg.txt"));

            string expected = File.ReadAllText(Path.Combine(folder, "parameters.txt"));

            ClassicAssert.AreEqual(expected, File.ReadAllText(Path.Combine(folder, "bProp.txt")));
            ClassicAssert.AreEqual(expected, File.ReadAllText(Path.Combine(folder, "rProp.txt")));
            ClassicAssert.AreEqual(expected, File.ReadAllText(Path.Combine(folder, "geneticAlg.txt")));
        }

        [Test]
        public void ToVector_WeightsThenBiases()
        {
            NetworkParameters parameters = CreateParameters(5);
            var vector = parameters.ToVector();

            ClassicAssert.AreEqual(3 * 4 + 4 * 2 + 4 + 2, vector.Count);
            ClassicAssert.AreEqual(parameters.Weights[0][0][0], vector[0]);
            ClassicAssert.AreEqual(parameters.Weights[0][1][0], vector[3], "Neuron by neuron");
            ClassicAssert.AreEqual(parameters.Weights[1][0][0], vector[12], "Layer by layer");
            ClassicAssert.AreEqual(parameters.Biases[0][0], vector[20], "The biases follow all weights");
            ClassicAssert.AreEqual(parameters.Biases[1][1], vector[25]);
        }

        [Test]
        public void WrongShape_Throws()
        {
            NetworkParameters parameters = CreateParameters(6);
            var otherStructure = new NetworkStructure { InputVectorLength = 3, NeuronsByLayers = new[] { 5, 2 } };

            Assert.Throws<ArgumentException>(() => NetworkParameters.FromVector(parameters.ToVector().Take(10).ToList(), Structure));
            Assert.Throws<ArgumentException>(() => new NeuralNetwork(parameters, otherStructure));
            Assert.Throws<ArgumentException>(() => new NeuralNetworkRProp(ActivationFunctionFactory.Create(Structure), otherStructure, parameters));
            Assert.Throws<ArgumentException>(() => new NetworkParameters(3, new[] { new[] { new double[2] } }, new[] { new double[1] }),
                                             "The neuron has 2 weights, the layer has 3 inputs");
        }

        [TestCase(TrainingAlgorithmType.RProp)]
        [TestCase(TrainingAlgorithmType.ParallelRProp)]
        [TestCase(TrainingAlgorithmType.GeneticAlg)]
        public void SingleNetworkTeacher_StartsFromNetworkAndReturnsTrainedNetwork(TrainingAlgorithmType algorithm)
        {
            NetworkParameters start = CreateParameters(7);

            // The memory file has another network (all parameters are 5: the outputs are saturated, the error is large).
            // Before, RProp and the genetic algorithm started from the file and ignored Network
            NetworkParameters.FromVector(Enumerable.Repeat(5.0, Chromosome.Length(Structure)).ToList(), Structure)
                             .Save(_memoryLocation.NetworkMemoryFilePath);

            var teacher = new SingleNetworkTeacher
            {
                Network = new NeuralNetwork(start, Structure),
                NetworkStructure = Structure,
                TrainingConfiguration = new TrainingConfiguration
                {
                    TrainingAlgorithmType = algorithm,
                    StartIteration = 0,
                    EndIteration = 3,
                    ProgressReportInterval = 0,
                    GeneticAlgorithmSettings = new GeneticAlgorithmSettings { Seed = 1, RandomChromosomesCount = 0 }
                },
                InputDatasets = Inputs,
                OutputDatasets = new[] { new double[] { 0.5, -0.5 }, new double[] { -0.2, 0.3 }, new double[] { 0.1, 0.1 } },
                MemoryLocation = _memoryLocation
            };

            NeuralNetwork networkBefore = teacher.Network;

            teacher.Train();

            ClassicAssert.IsTrue(teacher.LastTrainingSuccess);
            ClassicAssert.AreNotSame(networkBefore, teacher.Network, "Network is the trained network (before, it was not changed)");

            // The trained network in memory is the one saved to the file:
            NetworkParameters saved = NetworkParameters.FromMemory(FileManager.ReadMemoryFile(_memoryLocation.NetworkMemoryFilePath), Structure);
            AssertEqual(saved, teacher.Network.ExportParameters());

            if (algorithm == TrainingAlgorithmType.GeneticAlg)
            {
                // The first population has copies of Network and the best chromosome survives, so the result is
                // not worse than the start (from the saturated network of the file the error would stay large)
                ClassicAssert.LessOrEqual(GetError(saved), GetError(start));
            }
            else
            {
                // RProp steps start at 0.0125 and grow at most 1.2 times per iteration:
                // after 3 iterations every parameter is within 0.05 of the start
                var startVector = start.ToVector();
                var savedVector = saved.ToVector();

                for (int i = 0; i < startVector.Count; i++)
                {
                    ClassicAssert.AreEqual(startVector[i], savedVector[i], 0.1, $"Parameter {i}");
                }
            }
        }

        private static double GetError(NetworkParameters parameters)
        {
            IActivationFunction function = ActivationFunctionFactory.Create(Structure);
            double[][] outputs = { new double[] { 0.5, -0.5 }, new double[] { -0.2, 0.3 }, new double[] { 0.1, 0.1 } };
            double error = 0;

            for (int i = 0; i < Inputs.Length; i++)
            {
                double[] answer = parameters.Compute(function, Inputs[i]);

                for (int k = 0; k < answer.Length; k++)
                {
                    error += (outputs[i][k] - answer[k]) * (outputs[i][k] - answer[k]);
                }
            }

            return error;
        }
    }
}
