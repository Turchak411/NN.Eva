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
    /// Progress of training instead of printing every iteration (6.6)
    /// </summary>
    public class UnitTestTrainingProgress
    {
        private static readonly NetworkStructure Structure = new NetworkStructure { InputVectorLength = 2, NeuronsByLayers = new[] { 4, 1 } };

        private MemoryLocation _memoryLocation;

        [SetUp]
        public void Setup()
        {
            string memoryFolder = Path.Combine(TestContext.CurrentContext.WorkDirectory, "TrainingProgressTest");

            if (Directory.Exists(memoryFolder))
            {
                Directory.Delete(memoryFolder, true);
            }

            _memoryLocation = new MemoryLocation(memoryFolder);
            ClassicAssert.IsTrue(FileManager.PrepareMemory(_memoryLocation, Structure));
        }

        /// <summary>
        /// Training of one teacher; returns what was printed to the console
        /// </summary>
        private string Train(TrainingConfiguration configuration)
        {
            var teacher = new SingleNetworkTeacher
            {
                Network = new NeuralNetwork(FileManager.ReadClearMemory(_memoryLocation), Structure),
                NetworkStructure = Structure,
                TrainingConfiguration = configuration,
                InputDatasets = new[] { new double[] { 0, 0 }, new double[] { 0, 1 }, new double[] { 1, 0 }, new double[] { 1, 1 } },
                OutputDatasets = new[] { new double[] { 0 }, new double[] { 0 }, new double[] { 0 }, new double[] { 1 } },
                MemoryLocation = _memoryLocation
            };

            TextWriter console = Console.Out;
            var output = new StringWriter();

            try
            {
                Console.SetOut(output);
                teacher.Train();
            }
            finally
            {
                Console.SetOut(console);
            }

            ClassicAssert.IsTrue(teacher.LastTrainingSuccess);

            return output.ToString();
        }

        [TestCase(TrainingAlgorithmType.BProp)]
        [TestCase(TrainingAlgorithmType.RProp)]
        [TestCase(TrainingAlgorithmType.ParallelRProp)]
        [TestCase(TrainingAlgorithmType.GeneticAlg)]
        public void Progress_EveryIntervalAndLastIteration(TrainingAlgorithmType algorithm)
        {
            var progress = new ProgressList();

            string console = Train(new TrainingConfiguration
            {
                TrainingAlgorithmType = algorithm,
                StartIteration = 5,
                EndIteration = 66,
                ProgressReportInterval = 20,
                Progress = progress,
                GeneticAlgorithmSettings = new GeneticAlgorithmSettings { Seed = 1 }
            });

            // Iterations are numbered as in the configuration; the last one is reported too:
            CollectionAssert.AreEqual(new[] { 19, 39, 59, 65 }, progress.Items.Select(p => p.Iteration));
            ClassicAssert.IsTrue(progress.Items.All(p => p.Algorithm == algorithm));
            ClassicAssert.IsTrue(progress.Items.All(p => p.Error >= 0 && !double.IsInfinity(p.Error)));

            // Before, RProp printed every iteration, the genetic algorithm - every generation:
            StringAssert.DoesNotContain("Iteration", console);
            StringAssert.DoesNotContain("generation", console);
        }

        [TestCase(TrainingAlgorithmType.BProp)]
        [TestCase(TrainingAlgorithmType.RProp)]
        public void Progress_ErrorDecreases(TrainingAlgorithmType algorithm)
        {
            var progress = new ProgressList();

            Train(new TrainingConfiguration
            {
                TrainingAlgorithmType = algorithm,
                EndIteration = 300,
                LearningRate = 0.5,
                ProgressReportInterval = 1,
                Progress = progress
            });

            ClassicAssert.AreEqual(300, progress.Items.Count);
            ClassicAssert.Less(progress.Items.Last().Error, progress.Items.First().Error / 2);
        }

        [Test]
        public void NoProgress_PrintedEveryInterval()
        {
            string console = Train(new TrainingConfiguration
            {
                TrainingAlgorithmType = TrainingAlgorithmType.RProp,
                EndIteration = 250
            });

            // Default interval - 100: iterations 99, 199 and the last one (before, all 250 were printed)
            string[] lines = console.Split(new[] { '\n' }, StringSplitOptions.RemoveEmptyEntries)
                                    .Where(line => line.StartsWith("Iteration: ", StringComparison.Ordinal)).ToArray();

            ClassicAssert.AreEqual(3, lines.Length);
            StringAssert.StartsWith("Iteration: 99\t", lines[0]);
            StringAssert.StartsWith("Iteration: 249\t", lines[2]);
        }

        [Test]
        public void ZeroInterval_NothingReported()
        {
            var progress = new ProgressList();

            string console = Train(new TrainingConfiguration
            {
                TrainingAlgorithmType = TrainingAlgorithmType.RProp,
                EndIteration = 50,
                ProgressReportInterval = 0,
                Progress = progress
            });

            ClassicAssert.IsEmpty(progress.Items);
            StringAssert.DoesNotContain("Iteration", console);
        }

        [Test]
        public void NegativeInterval_Throws()
        {
            Assert.Throws<ArgumentOutOfRangeException>(() => new TrainingConfiguration { ProgressReportInterval = -1 });
        }
    }
}
