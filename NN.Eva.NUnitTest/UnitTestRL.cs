using System;
using System.IO;
using System.Linq;
using NN.Eva.Models;
using NN.Eva.Models.RL;
using NN.Eva.RL;
using NN.Eva.RL.Services;
using NN.Eva.Services;
using NUnit.Framework;
using NUnit.Framework.Legacy;

namespace NN.Eva.NUnitTest
{
    /// <summary>
    /// The training tick of the RL agent (review 13.2, 13.3); the errors of the agent are tested in UnitTestErrorHandling
    /// </summary>
    public class UnitTestRL
    {
        /// <summary>
        /// The environment of one value and two actions
        /// </summary>
        private static readonly NetworkStructure AgentStructure = new NetworkStructure { InputVectorLength = 3, NeuronsByLayers = new[] { 4, 1 } };

        private static readonly double[] FailureEnvironment = { -1 };

        private string _memoryFolder;

        [SetUp]
        public void Setup()
        {
            _memoryFolder = Path.Combine(TestContext.CurrentContext.WorkDirectory, "RLTest");

            if (Directory.Exists(_memoryFolder))
            {
                Directory.Delete(_memoryFolder, true);
            }

            ClassicAssert.IsTrue(FileManager.PrepareMemory(new MemoryLocation(_memoryFolder), AgentStructure));
        }

        private ServiceEvaRL CreateAgent(RLConfigModelTraining config)
        {
            var agent = new ServiceEvaRL();
            ClassicAssert.IsTrue(agent.CreateAgent(config, AgentStructure, new TrainingConfigurationLite { EndIteration = 10, MemoryFolder = _memoryFolder }));
            return agent;
        }

        private static RLWorkingModel State(double value)
        {
            return new RLWorkingModel { CurrentEnvironment = new[] { value }, FailureEnvironment = FailureEnvironment };
        }

        [Test]
        public void TrimTails_LastStepsInMainTail_StepsBeforeInFantomTail()
        {
            var config = new RLConfigModelTraining { ActionsCount = 2, MainTailMaxLength = 2, FantomTailMaxLength = 3 };
            var agent = new RLManager(AgentStructure, config, new TrainingConfigurationLite { EndIteration = 10, MemoryFolder = _memoryFolder },
                                      new MemoryLocation(_memoryFolder));

            for (int i = 0; i < 10; i++)
            {
                agent.UseAgent(State(i / 10.0), true);
            }

            // Between the failures the tails are trimmed in batches (before, RemoveAt(0) on every tick):
            ClassicAssert.AreEqual(10, config.MainTail.Count + config.FantomTail.Count);

            agent.TrimTails();

            // The same tails as the step by step moving of before:
            CollectionAssert.AreEqual(new[] { 0.8, 0.9 }, config.MainTail.Select(t => t.Environment[0]));
            CollectionAssert.AreEqual(new[] { 0.5, 0.6, 0.7 }, config.FantomTail.Select(t => t.Environment[0]));
        }

        [Test]
        public void TrainingTick_LongEpisode_TailsBounded()
        {
            var config = new RLConfigModelTraining { ActionsCount = 2, MainTailMaxLength = 5, FantomTailMaxLength = 3 };
            ServiceEvaRL agent = CreateAgent(config);

            for (int i = 0; i < 1000; i++)
            {
                agent.TrainingTick(State(0.5));
            }

            ClassicAssert.LessOrEqual(config.MainTail.Count, 5 + 64);
            ClassicAssert.LessOrEqual(config.FantomTail.Count, 3);
        }

        [Test]
        public void TrainingTick_DoesNotReadMemoryFile()
        {
            var config = new RLConfigModelTraining { ActionsCount = 2, MainTailMaxLength = 5 };
            ServiceEvaRL agent = CreateAgent(config);

            // Before, every tick parsed and checked the whole memory file: a tick failed after the file was changed
            File.WriteAllText(Path.Combine(_memoryFolder, "memory.txt"), "changed by somebody else");

            ClassicAssert.IsNotNull(agent.TrainingTick(State(0.5)));
        }

        [Test]
        public void Failure_RetrainsOnHistoryAndSavesMemory()
        {
            var config = new RLConfigModelTraining { ActionsCount = 2, MainTailMaxLength = 1, FantomTailMaxLength = 3, NegativePrice = -0.5 };
            ServiceEvaRL agent = CreateAgent(config);
            string memoryPath = Path.Combine(_memoryFolder, "memory.txt");
            string memoryBefore = File.ReadAllText(memoryPath);

            double[] before = agent.UseAgent(State(0.9));
            agent.TrainingTick(State(0.9));
            int punishedAction = config.MainTail.Single().ActionIndex;

            using (var log = CapturingLogger.Capture())
            {
                ClassicAssert.IsNull(agent.TrainingTick(new RLWorkingModel { CurrentEnvironment = FailureEnvironment, FailureEnvironment = FailureEnvironment }));
                CollectionAssert.IsEmpty(log.Errors);
            }

            double[] after = agent.UseAgent(State(0.9));

            ClassicAssert.Less(after[punishedAction], before[punishedAction], "The action before the failure is punished");
            ClassicAssert.AreNotEqual(memoryBefore, File.ReadAllText(memoryPath), "The re-trained network is saved");
            ClassicAssert.IsTrue(new MemoryChecker().IsValid(memoryPath, AgentStructure));
            CollectionAssert.IsEmpty(config.MainTail);
            CollectionAssert.IsEmpty(config.FantomTail);
        }

        [Test]
        public void Failure_WithoutHistory_NothingIsTrained()
        {
            var config = new RLConfigModelTraining { ActionsCount = 2, MainTailMaxLength = 1, FantomTailMaxLength = 3 };
            ServiceEvaRL agent = CreateAgent(config);
            string memoryPath = Path.Combine(_memoryFolder, "memory.txt");
            File.SetLastWriteTimeUtc(memoryPath, new DateTime(2020, 1, 1, 0, 0, 0, DateTimeKind.Utc));

            double[] before = agent.UseAgent(State(0.5));

            // Before, the network was "trained" on no examples and saved:
            ClassicAssert.IsNull(agent.TrainingTick(new RLWorkingModel { CurrentEnvironment = FailureEnvironment, FailureEnvironment = FailureEnvironment }));

            CollectionAssert.AreEqual(before, agent.UseAgent(State(0.5)));
            ClassicAssert.AreEqual(new DateTime(2020, 1, 1, 0, 0, 0, DateTimeKind.Utc), File.GetLastWriteTimeUtc(memoryPath));
        }
    }
}
