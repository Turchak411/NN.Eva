using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using NN.Eva.Core.GeneticAlgorithm;
using NN.Eva.Models;
using NN.Eva.Models.GeneticAlgorithm;
using NN.Eva.Services;
using NN.Eva.Services.WeightsGenerator;
using NUnit.Framework;
using NUnit.Framework.Legacy;

namespace NN.Eva.NUnitTest
{
    /// <summary>
    /// Genetic algorithm (4.5)
    /// </summary>
    public class UnitTestGeneticAlgorithm
    {
        private static readonly NetworkStructure Structure = new NetworkStructure { InputVectorLength = 2, NeuronsByLayers = new[] { 23, 15, 1 } };

        private static readonly List<double[]> Inputs = new List<double[]>
        {
            new double[] { 0, 0 }, new double[] { 0, 1 }, new double[] { 1, 0 }, new double[] { 1, 1 }
        };

        private static List<double[]> Outputs(bool xor)
        {
            return new List<double[]>
            {
                new double[] { 0 }, new double[] { xor ? 1 : 0 }, new double[] { xor ? 1 : 0 }, new double[] { xor ? 0 : 1 }
            };
        }

        private string _memoryPath;

        [SetUp]
        public void Setup()
        {
            string folder = Path.Combine(TestContext.CurrentContext.WorkDirectory, "GeneticAlgorithmTest");
            Directory.CreateDirectory(folder);
            _memoryPath = Path.Combine(folder, "memory.txt");
        }

        /// <summary>
        /// Memory file as the clear memory: Xavier weights and zero biases from a seeded generator
        /// </summary>
        private void CreateMemory(int seed)
        {
            List<double> chromosome = new Generator().GenerateWeightsVector(Structure, new Random(seed));
            chromosome.AddRange(Enumerable.Repeat(0.0, Structure.NeuronsByLayers.Sum()));
            Chromosome.Save(chromosome, Structure, _memoryPath);
        }

        private static GeneticAlgorithmTeacher CreateTeacher(int seed, bool xor = false)
        {
            return new GeneticAlgorithmTeacher
            {
                NetworkStructure = Structure,
                InputDatasets = Inputs,
                OutputDatasets = Outputs(xor),
                Settings = new GeneticAlgorithmSettings { Seed = seed }
            };
        }

        private static TrainingProgressReporter Reporter(IProgress<TrainingProgress>? progress = null, int interval = 0)
        {
            return new TrainingProgressReporter(TrainingAlgorithmType.GeneticAlg, interval, int.MaxValue, progress);
        }

        private double[] HandleSavedNetwork(double[] input)
        {
            return NeuralNetworkGeneticAlg.FromChromosome(Chromosome.Load(_memoryPath, Structure), Structure).HandleUnsafe(input);
        }

        [TestCase(1, false, 200)]
        [TestCase(2, false, 200)]
        [TestCase(3, false, 200)]
        [TestCase(1, true, 300)]
        [TestCase(2, true, 300)]
        public void LearnsLogicalFunction(int seed, bool xor, int generations)
        {
            CreateMemory(seed);

            ClassicAssert.IsTrue(CreateTeacher(seed, xor).Train(0, generations, _memoryPath, Reporter()));

            // Before: about 0.185 for every input, the error of the population did not decrease
            List<double[]> outputs = Outputs(xor);

            for (int i = 0; i < Inputs.Count; i++)
            {
                ClassicAssert.AreEqual(outputs[i][0], HandleSavedNetwork(Inputs[i])[0], 0.15, $"Input {i}");
            }
        }

        [Test]
        public void SameSeed_SameResult_IndependentOfParts()
        {
            CreateMemory(7);
            ClassicAssert.IsTrue(CreateTeacher(7).Train(0, 60, _memoryPath, Reporter()));
            string whole = File.ReadAllText(_memoryPath);

            CreateMemory(7);
            ClassicAssert.IsTrue(CreateTeacher(7).Train(0, 60, _memoryPath, Reporter()));
            ClassicAssert.AreEqual(whole, File.ReadAllText(_memoryPath), "The same seed gives the same result");

            CreateMemory(7);
            GeneticAlgorithmTeacher teacher = CreateTeacher(7);
            ClassicAssert.IsTrue(teacher.Train(0, 25, _memoryPath, Reporter()));
            ClassicAssert.IsTrue(teacher.Train(25, 35, _memoryPath, Reporter()));
            ClassicAssert.AreEqual(whole, File.ReadAllText(_memoryPath), "Training by parts continues the population and the random numbers");

            CreateMemory(7);
            ClassicAssert.IsTrue(CreateTeacher(8).Train(0, 60, _memoryPath, Reporter()));
            ClassicAssert.AreNotEqual(whole, File.ReadAllText(_memoryPath), "Control: another seed gives another result");
        }

        [Test]
        public void BestError_NeverIncreases_AndBestIsSaved()
        {
            CreateMemory(4);
            var progress = new ProgressList();

            ClassicAssert.IsTrue(CreateTeacher(4).Train(0, 150, _memoryPath, Reporter(progress, 1)));

            ClassicAssert.AreEqual(150, progress.Items.Count);
            ClassicAssert.AreEqual(Enumerable.Range(0, 150), progress.Items.Select(p => p.Iteration));

            // The best chromosome always survives, the "cataclysm" does not replace it:
            for (int i = 1; i < progress.Items.Count; i++)
            {
                ClassicAssert.LessOrEqual(progress.Items[i].Error, progress.Items[i - 1].Error, $"Generation {i}");
            }

            // The saved network is the best one found:
            var fitness = new FitnessFunction();
            fitness.CalculateValue(NeuralNetworkGeneticAlg.FromChromosome(Chromosome.Load(_memoryPath, Structure), Structure),
                                   Inputs, Outputs(false), false);
            ClassicAssert.AreEqual(progress.Items.Last().Error, fitness.Value / 2, 1e-12);
        }

        [Test]
        public void PopulationOfOne_DoesNotHang()
        {
            CreateMemory(5);
            GeneticAlgorithmTeacher teacher = CreateTeacher(5);
            teacher.Settings = new GeneticAlgorithmSettings { PopulationSize = 1, RandomChromosomesCount = 0, LuckersCount = 0, Seed = 5 };

            // Before, the search for a partner of the crossover never ended. NUnit 4 has no [Timeout] on .NET (it aborted
            // the thread of the test), so the training runs in a task: a hang fails the test instead of hanging the run
            Task<bool> training = Task.Run(() => teacher.Train(0, 20, _memoryPath, Reporter()));

            ClassicAssert.IsTrue(training.Wait(TimeSpan.FromSeconds(30)), "The training has not finished in 30 s");
            ClassicAssert.IsTrue(training.Result);
        }

        [Test]
        public void InconsistentSettings_NotTrained()
        {
            CreateMemory(6);
            string memory = File.ReadAllText(_memoryPath);

            GeneticAlgorithmTeacher teacher = CreateTeacher(6);
            teacher.Settings = new GeneticAlgorithmSettings { PopulationSize = 3, LuckersCount = 3 };
            ClassicAssert.IsFalse(teacher.Train(0, 5, _memoryPath, Reporter()));

            teacher.Settings = new GeneticAlgorithmSettings { PopulationSize = 3, RandomChromosomesCount = 4 };
            ClassicAssert.IsFalse(teacher.Train(0, 5, _memoryPath, Reporter()));

            ClassicAssert.AreEqual(memory, File.ReadAllText(_memoryPath), "The memory file is not changed");
        }

        [Test]
        public void WrongInputLength_SafeMode_NotTrained()
        {
            CreateMemory(6);
            string memory = File.ReadAllText(_memoryPath);

            GeneticAlgorithmTeacher teacher = CreateTeacher(6);
            teacher.InputDatasets = Inputs.Select(input => new double[] { input[0] }).ToList();

            ClassicAssert.IsFalse(teacher.Train(0, 5, _memoryPath, Reporter()));
            ClassicAssert.AreEqual(memory, File.ReadAllText(_memoryPath));
        }

        [Test]
        public void FitnessFunction_HandlingFailed_WorstValue()
        {
            CreateMemory(1);
            NeuralNetworkGeneticAlg network = NeuralNetworkGeneticAlg.FromChromosome(Chromosome.Load(_memoryPath, Structure), Structure);

            var fitness = new FitnessFunction();
            fitness.CalculateValue(network, new List<double[]> { new double[] { 1 } }, new List<double[]> { new double[] { 1 } }, false);

            // Before, the value stayed 0 - the best one:
            ClassicAssert.AreEqual(double.PositiveInfinity, fitness.Value);
        }

        [Test]
        public void Settings_WrongValues_Throw()
        {
            Assert.Throws<ArgumentOutOfRangeException>(() => new GeneticAlgorithmSettings { PopulationSize = 0 });
            Assert.Throws<ArgumentOutOfRangeException>(() => new GeneticAlgorithmSettings { RandomChromosomesCount = -1 });
            Assert.Throws<ArgumentOutOfRangeException>(() => new GeneticAlgorithmSettings { LuckersCount = -1 });
            Assert.Throws<ArgumentOutOfRangeException>(() => new GeneticAlgorithmSettings { CrossoverChance = 1.1 });
            Assert.Throws<ArgumentOutOfRangeException>(() => new GeneticAlgorithmSettings { GeneMutationChance = double.NaN });
            Assert.Throws<ArgumentOutOfRangeException>(() => new GeneticAlgorithmSettings { MutationStandardDeviation = -0.1 });
            Assert.Throws<ArgumentOutOfRangeException>(() => new GeneticAlgorithmSettings { CataclysmPercent = -0.1 });
            Assert.Throws<ArgumentNullException>(() => new TrainingConfiguration { GeneticAlgorithmSettings = null });
            Assert.Throws<ArgumentNullException>(() => new GeneticAlgorithmTeacher { Settings = null });
        }
    }

    /// <summary>
    /// Progress receiver that keeps the reports (System.Progress&lt;T&gt; reports asynchronously)
    /// </summary>
    internal sealed class ProgressList : IProgress<TrainingProgress>
    {
        public List<TrainingProgress> Items { get; } = new List<TrainingProgress>();

        public void Report(TrainingProgress value)
        {
            Items.Add(value);
        }
    }
}
