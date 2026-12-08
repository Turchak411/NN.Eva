using System;
using System.IO;
using NN.Eva.Models;
using NN.Eva.Models.GeneticAlgorithm;
using NN.Eva.Services;
using NN.Eva.Services.WeightsGenerator;
using NUnit.Framework;
using NUnit.Framework.Legacy;

namespace NN.Eva.NUnitTest
{
    /// <summary>
    /// Every algorithm learns the logical AND through ServiceEvaNN.
    /// Before: the tests shared folders in the current directory ("MemoryRProp" for RProp and ParallelRProp) and the global
    /// memory folder, started from a random memory, called Train with printLearnStatistic = true (the statistic reloaded the network
    /// from the file and hid that ParallelRProp left the untrained one, review 3.1) and only checked the answers within 0.15-0.3.
    /// Now every test has its own folder, a seeded clear memory (and the seed of the genetic algorithm), no statistic,
    /// and every answer must be on the right side of 0.5 and within the tolerance
    /// </summary>
    public class UnitTestCore
    {
        private static readonly double[][] Inputs = { new double[] { 0, 0 }, new double[] { 0, 1 }, new double[] { 1, 0 }, new double[] { 1, 1 } };

        private static readonly double[] Targets = { 0, 0, 0, 1 };

        private string _folder;

        [SetUp]
        public void Setup()
        {
            _folder = Path.Combine(TestContext.CurrentContext.WorkDirectory, "CoreTest", TestContext.CurrentContext.Test.Name);

            if (Directory.Exists(_folder))
            {
                Directory.Delete(_folder, true);
            }

            Directory.CreateDirectory(_folder);
        }

        /// <summary>
        /// Network on a clear memory generated with the seed (CreateNetwork keeps an existing clear memory)
        /// </summary>
        private static ServiceEvaNN CreateNetwork(string memoryFolder, NetworkStructure structure, int seed)
        {
            var location = new MemoryLocation(memoryFolder);
            Directory.CreateDirectory(location.ClearMemoryFolderPath);
            new Generator().GenerateMemory(structure.InputVectorLength, structure.NeuronsByLayers, location.ClearMemoryFilePath, new Random(seed));

            var network = new ServiceEvaNN();
            ClassicAssert.IsTrue(network.CreateNetwork(memoryFolder, structure));
            return network;
        }

        private TrainingConfiguration CreateConfiguration(TrainingAlgorithmType algorithm, int endIteration)
        {
            string inputPath = Path.Combine(_folder, "inputSets.txt");
            string outputPath = Path.Combine(_folder, "outputSets.txt");

            File.WriteAllLines(inputPath, new[] { "0 0", "0 1", "1 0", "1 1" });
            File.WriteAllLines(outputPath, new[] { "0", "0", "0", "1" });

            return new TrainingConfiguration
            {
                TrainingAlgorithmType = algorithm,
                StartIteration = 0,
                EndIteration = endIteration,
                InputDatasetFilename = inputPath,
                OutputDatasetFilename = outputPath,
                ProgressReportInterval = 0,
                GeneticAlgorithmSettings = new GeneticAlgorithmSettings { Seed = 1 }
            };
        }

        private static void AssertLearnedAnd(ServiceEvaNN network, double tolerance)
        {
            for (int i = 0; i < Inputs.Length; i++)
            {
                double answer = network.Handle(Inputs[i])[0];

                ClassicAssert.AreEqual(Targets[i] == 1, answer >= 0.5, $"Answer {answer} on {Inputs[i][0]} {Inputs[i][1]} is on the wrong side of 0.5");
                ClassicAssert.AreEqual(Targets[i], answer, tolerance, $"Answer on {Inputs[i][0]} {Inputs[i][1]}");
            }
        }

        [TestCase(TrainingAlgorithmType.BProp, 20000, 0.15)]
        [TestCase(TrainingAlgorithmType.RProp, 100, 0.1)]
        [TestCase(TrainingAlgorithmType.ParallelRProp, 100, 0.1)]
        [TestCase(TrainingAlgorithmType.GeneticAlg, 200, 0.15)]
        public void Train_LearnsAnd(TrainingAlgorithmType algorithm, int iterations, double tolerance)
        {
            var structure = new NetworkStructure { InputVectorLength = 2, NeuronsByLayers = new[] { 8, 1 } };
            ServiceEvaNN network = CreateNetwork(Path.Combine(_folder, "Memory"), structure, 1);

            // Handle right after Train, without the statistic (it used to hide an untrained network):
            network.Train(CreateConfiguration(algorithm, iterations), false);

            AssertLearnedAnd(network, tolerance);
        }

        [TestCase(TrainingAlgorithmType.BProp)]
        [TestCase(TrainingAlgorithmType.RProp)]
        [TestCase(TrainingAlgorithmType.GeneticAlg)]
        public void Train_SameSeeds_SameNetwork(TrainingAlgorithmType algorithm)
        {
            var structure = new NetworkStructure { InputVectorLength = 2, NeuronsByLayers = new[] { 8, 1 } };
            TrainingConfiguration configuration = CreateConfiguration(algorithm, 50);

            ServiceEvaNN network0 = CreateNetwork(Path.Combine(_folder, "Memory0"), structure, 5);
            network0.Train(configuration, false);

            ServiceEvaNN network1 = CreateNetwork(Path.Combine(_folder, "Memory1"), structure, 5);
            network1.Train(configuration, false);

            foreach (double[] input in Inputs)
            {
                ClassicAssert.AreEqual(network0.Handle(input)[0], network1.Handle(input)[0], 0.0, "The tests do not depend on chance");
            }
        }
    }
}
