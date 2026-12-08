using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using Microsoft.Extensions.Logging;
using NN.Eva.Models;
using NN.Eva.Models.Database;
using NN.Eva.Models.RL;
using NN.Eva.RL;
using NN.Eva.RL.Services;
using NN.Eva.Services;
using NUnit.Framework;
using NUnit.Framework.Legacy;

namespace NN.Eva.NUnitTest
{
    /// <summary>
    /// Swallowed errors (12.1), the logger (12.2), the output of the library (12.3), exceptions (12.4), errors of the RL module (13.1).
    /// Not parallel: Logger.Target and the console are shared by the process
    /// </summary>
    [NonParallelizable]
    public class UnitTestErrorHandling
    {
        private static readonly NetworkStructure Structure = new NetworkStructure { InputVectorLength = 2, NeuronsByLayers = new[] { 3, 1 } };

        /// <summary>
        /// Agent: the environment of one value and two actions
        /// </summary>
        private static readonly NetworkStructure AgentStructure = new NetworkStructure { InputVectorLength = 3, NeuronsByLayers = new[] { 4, 1 } };

        private string _testFolder;

        [SetUp]
        public void Setup()
        {
            _testFolder = Path.Combine(TestContext.CurrentContext.WorkDirectory, "ErrorHandlingTest");

            if (Directory.Exists(_testFolder))
            {
                Directory.Delete(_testFolder, true);
            }

            Directory.CreateDirectory(_testFolder);
        }

        [TearDown]
        public void TearDown()
        {
            Logger.Target = null;
        }

        private TrainingConfiguration CreateTrainingConfiguration()
        {
            string inputPath = Path.Combine(_testFolder, "inputSets.txt");
            string outputPath = Path.Combine(_testFolder, "outputSets.txt");

            File.WriteAllLines(inputPath, new[] { "0 0", "0 1", "1 0", "1 1" });
            File.WriteAllLines(outputPath, new[] { "0", "0", "0", "1" });

            return new TrainingConfiguration
            {
                TrainingAlgorithmType = TrainingAlgorithmType.BProp,
                StartIteration = 0,
                EndIteration = 3,
                InputDatasetFilename = inputPath,
                OutputDatasetFilename = outputPath,
                ProgressReportInterval = 1
            };
        }

        private static string CaptureConsole(Action action)
        {
            TextWriter previous = Console.Out;
            var writer = new StringWriter();
            Console.SetOut(writer);

            try
            {
                action();
            }
            finally
            {
                Console.SetOut(previous);
            }

            return writer.ToString();
        }

        private static InvalidOperationException Thrown(string message)
        {
            try
            {
                throw new InvalidOperationException(message);
            }
            catch (InvalidOperationException ex)
            {
                return ex;
            }
        }

        #region 12.2, 12.3: logger and output

        [Test]
        public void Target_Error_LoggedWithExceptionAndEventId()
        {
            Exception ex = Thrown("Connection lost");

            using (var log = CapturingLogger.Capture())
            {
                Logger.LogError(ErrorType.DBInsertError, ex);

                var error = log.Errors.Single();
                ClassicAssert.AreEqual(1000 + (int)ErrorType.DBInsertError, error.EventId.Id);
                ClassicAssert.AreEqual(nameof(ErrorType.DBInsertError), error.EventId.Name);
                ClassicAssert.AreSame(ex, error.Exception, "The whole exception with its stack (before, only ex.Message)");
            }
        }

        [Test]
        public void Target_TrainingAndChecks_NothingInConsoleAndNoTrainingLogFile()
        {
            string trainingLogs = Path.Combine(".logs", "trainingLogs");
            int trainingLogsCount = Directory.Exists(trainingLogs) ? Directory.GetFiles(trainingLogs).Length : 0;

            var network = new ServiceEvaNN();
            TrainingConfiguration trainingConfig = CreateTrainingConfiguration();

            using (var log = CapturingLogger.Capture())
            {
                string console = CaptureConsole(() =>
                {
                    ClassicAssert.IsTrue(network.CreateNetwork(Path.Combine(_testFolder, "Memory"), Structure));
                    network.Train(trainingConfig, true);
                    network.CalculateStatistic(trainingConfig);
                });

                ClassicAssert.AreEqual("", console, "Before, the library printed the checks, the progress and the statistic to the console");

                List<string> messages = log.Entries.Select(e => e.Message).ToList();
                CollectionAssert.Contains(messages, "Training start...");
                CollectionAssert.Contains(messages, "Training success!");
                ClassicAssert.IsTrue(messages.Any(m => m.StartsWith("Training results:", StringComparison.Ordinal)), "The training results go to the logger");
                ClassicAssert.IsTrue(messages.Any(m => m.Contains("Test passed: ")), "The statistic goes to the logger");
                ClassicAssert.IsTrue(messages.Any(m => m.StartsWith("Iteration", StringComparison.Ordinal)), "The progress goes to the logger");
                CollectionAssert.IsEmpty(log.Errors);
            }

            ClassicAssert.AreEqual(trainingLogsCount, Directory.Exists(trainingLogs) ? Directory.GetFiles(trainingLogs).Length : 0,
                            "With a logger the library writes no files to the current folder");
        }

        [Test]
        public void CheckDatasetsVectorsSimilarity_ReportFolder_ReportThere()
        {
            var network = new ServiceEvaNN();
            ClassicAssert.IsTrue(network.CreateNetwork(Path.Combine(_testFolder, "Memory"), Structure));
            string reportFolder = Path.Combine(_testFolder, "Reports");

            using (var log = CapturingLogger.Capture())
            {
                // Before, the report was always created in the current folder:
                network.CheckDatasetsVectorsSimilarity(CreateTrainingConfiguration(), reportFolder);

                CollectionAssert.IsEmpty(log.Errors);
            }

            string report = Directory.GetFiles(reportFolder, "report_dataset_*.zip").Single();

            using (var archive = System.IO.Compression.ZipFile.OpenRead(report))
            {
                string name = Path.GetFileNameWithoutExtension(report);
                ClassicAssert.IsNotNull(archive.GetEntry(name + ".png"), "The files of the report are inside the archive");
                ClassicAssert.IsNotNull(archive.GetEntry(name + ".txt"));
            }
        }

        [Test]
        public void CheckDatasetsVectorsSimilarity_Error_LoggedWithException()
        {
            var network = new ServiceEvaNN();
            ClassicAssert.IsTrue(network.CreateNetwork(Path.Combine(_testFolder, "Memory"), Structure));
            string dataset = Path.Combine(_testFolder, "oneRow.txt");
            File.WriteAllLines(dataset, new[] { "0 1" });

            using (var log = CapturingLogger.Capture())
            {
                network.CheckDatasetsVectorsSimilarity(dataset, _testFolder);

                // Before, only ex.Message was printed to the console:
                ClassicAssert.IsInstanceOf<InvalidDataException>(log.ErrorsOfType(ErrorType.ReportError).Single().Exception);
            }
        }

        [Test]
        public void Target_TextWithBraces_IsNotTemplate()
        {
            using (var log = CapturingLogger.Capture())
            {
                Logger.Info("Dataset \"{0} {path}\"");

                ClassicAssert.AreEqual("Dataset \"{0} {path}\"", log.Entries.Single().Message);
                ClassicAssert.AreEqual(LogLevel.Information, log.Entries.Single().Level);
            }
        }

        [Test]
        public void NullLogger_LibraryIsSilent()
        {
            Logger.Target = Microsoft.Extensions.Logging.Abstractions.NullLogger.Instance;

            string console = CaptureConsole(() =>
            {
                Logger.Info("Training start...");
                Logger.LogError(ErrorType.TrainError, "Silent");
            });

            ClassicAssert.AreEqual("", console);
        }

        [Test]
        public void WithoutTarget_ErrorsOfOneDayInOneFileWithStack()
        {
            ClassicAssert.IsNull(Logger.Target);

            string marker1 = Guid.NewGuid().ToString();
            string marker2 = Guid.NewGuid().ToString();

            string console = CaptureConsole(() =>
            {
                Logger.LogError(ErrorType.TrainError, Thrown(marker1));
                Logger.LogError(ErrorType.TrainError, Thrown(marker2));
            });

            StringAssert.Contains("[ERROR] " + "Network training error!", console, "As before, the error is printed to the console");

            // Before, every message was written to a new file:
            string logFile = Path.Combine(".logs", "errorLogs", Logger.GetLogFileName(DateTime.Now));
            string text = File.ReadAllText(logFile);

            StringAssert.Contains(marker1, text);
            StringAssert.Contains(marker2, text);
            StringAssert.Contains(nameof(Thrown), text, "The stack of the exception is written (before, only ex.Message)");
        }

        [Test]
        public void WithoutTarget_WarningInWarningLogs()
        {
            string marker = Guid.NewGuid().ToString();

            CaptureConsole(() => Logger.LogWarning(WarningType.ProcessPriorityNotChanged, marker));

            DateTime now = DateTime.Now;
            StringAssert.Contains(marker, File.ReadAllText(Path.Combine(".logs", "warningLogs", Logger.GetLogFileName(now))));

            // Before, warnings were written to the folder of the errors:
            string errorLog = Path.Combine(".logs", "errorLogs", Logger.GetLogFileName(now));
            ClassicAssert.IsFalse(File.Exists(errorLog) && File.ReadAllText(errorLog).Contains(marker));
        }

        #endregion

        #region 12.1: errors are not swallowed

        [Test]
        public void FacadeCall_Exception_LoggedOnce()
        {
            using (var log = CapturingLogger.Capture())
            {
                Exception notLogged = Thrown("Not logged by the operation");
                ClassicAssert.IsFalse(FacadeCall.TryRun(new object(), ErrorType.DBDeleteError, "Aborting failed!", () => throw notLogged));

                // Before, false without a log:
                ClassicAssert.AreSame(notLogged, log.ErrorsOfType(ErrorType.DBDeleteError).Single().Exception);

                Exception logged = Thrown("Logged by the operation");
                ClassicAssert.IsFalse(FacadeCall.TryRun(new object(), ErrorType.DBDeleteError, "Aborting failed!", () =>
                {
                    Logger.LogError(ErrorType.DBInsertError, logged);
                    throw logged;
                }));

                ClassicAssert.AreEqual(2, log.Errors.Count, "The exception logged by the operation is not logged again");
                ClassicAssert.AreSame(logged, log.ErrorsOfType(ErrorType.DBInsertError).Single().Exception);
            }
        }

        [Test]
        public void DBMemoryAbort_NoBackup_FalseAndLoggedOnce()
        {
            var network = new ServiceEvaNN();
            ClassicAssert.IsTrue(network.CreateNetwork(Path.Combine(_testFolder, "Memory"), Structure));

            using (var log = CapturingLogger.Capture())
            {
                ClassicAssert.IsFalse(network.DBMemoryAbort(new DatabaseConfig()));

                var error = log.Errors.Single();
                ClassicAssert.AreEqual(1000 + (int)ErrorType.DBDeleteError, error.EventId.Id);
                ClassicAssert.IsInstanceOf<InvalidOperationException>(error.Exception);
            }
        }

        [Test]
        public void CreateNetwork_MemoryCannotBeLoaded_FalseAndReasonLogged()
        {
            string memoryFolder = Path.Combine(_testFolder, "Memory");
            var location = new MemoryLocation(memoryFolder);
            ClassicAssert.IsTrue(FileManager.PrepareMemory(location, Structure));
            File.WriteAllText(location.NetworkMemoryFilePath, "damaged");

            var network = new ServiceEvaNN();

            using (var log = CapturingLogger.Capture())
            {
                // Before, true, and every Handle returned null:
                ClassicAssert.IsFalse(network.CreateNetwork(memoryFolder, Structure));

                var error = log.ErrorsOfType(ErrorType.MemoryInitializeError).Single();
                ClassicAssert.IsNotNull(error.Exception, "The reason is logged");

                ClassicAssert.IsNull(network.Handle(new double[] { 1, 1 }));
                ClassicAssert.AreEqual(1, log.ErrorsOfType(ErrorType.OperationWithNonexistentNetwork).Count);
            }
        }

        [Test]
        public void CreateNetwork_ClearMemoryDoesNotMatch_ReasonLogged()
        {
            string memoryFolder = Path.Combine(_testFolder, "Memory");
            var location = new MemoryLocation(memoryFolder);
            ClassicAssert.IsTrue(FileManager.PrepareMemory(location, Structure));

            using (var log = CapturingLogger.Capture())
            {
                var otherStructure = new NetworkStructure { InputVectorLength = 3, NeuronsByLayers = new[] { 3, 1 } };
                ClassicAssert.IsFalse(new ServiceEvaNN().CreateNetwork(memoryFolder, otherStructure));

                var error = log.ErrorsOfType(ErrorType.MemoryInitializeError).Single();
                StringAssert.Contains(location.ClearMemoryFilePath, error.Message, "Before, only \"Memory initialize error!\"");
            }
        }

        [Test]
        public void Handle_WrongInput_NullAndLogged()
        {
            var network = new ServiceEvaNN();
            ClassicAssert.IsTrue(network.CreateNetwork(Path.Combine(_testFolder, "Memory"), Structure));

            using (var log = CapturingLogger.Capture())
            {
                ClassicAssert.IsNull(network.Handle(new double[] { 1, 1, 1 }));
                ClassicAssert.IsNull(network.Handle(null));

                ClassicAssert.AreEqual(2, log.ErrorsOfType(ErrorType.NonEqualsInputLengths).Count);
                ClassicAssert.AreEqual(2, log.Errors.Count);

                ClassicAssert.IsNotNull(network.Handle(new double[] { 1, 1 }));
                ClassicAssert.AreEqual(2, log.Errors.Count);
            }
        }

        #endregion

        #region 13.1: RL

        private static RLConfigModelTraining CreateAgentConfig(double greedyChance)
        {
            return new RLConfigModelTraining { ActionsCount = 2, GreedyChance = greedyChance, MainTailMaxLength = 1000, FantomTailMaxLength = 1000 };
        }

        private ServiceEvaRL CreateTrainingAgent(RLConfigModelTraining config)
        {
            var agent = new ServiceEvaRL();
            ClassicAssert.IsTrue(agent.CreateAgent(config, AgentStructure,
                                            new TrainingConfigurationLite { EndIteration = 1, MemoryFolder = Path.Combine(_testFolder, "Agent") }));
            return agent;
        }

        private ServiceEvaRL CreateAgentWithoutTraining()
        {
            var agent = new ServiceEvaRL();
            ClassicAssert.IsTrue(agent.CreateAgent(new RLConfigModel { ActionsCount = 2 }, AgentStructure, Path.Combine(_testFolder, "Agent")));
            return agent;
        }

        [Test]
        public void UseAgent_WithoutFailureEnvironment_QValues()
        {
            ServiceEvaRL agent = CreateAgentWithoutTraining();

            using (var log = CapturingLogger.Capture())
            {
                double[] qValues = agent.UseAgent(new RLWorkingModel { CurrentEnvironment = new[] { 0.5 } });

                ClassicAssert.AreEqual(2, qValues.Length);
                ClassicAssert.IsTrue(qValues.All(q => q > 0), "Sigmoid outputs: zeros were the silent error of before");
                CollectionAssert.IsEmpty(log.Errors);
            }
        }

        [Test]
        public void TrainingTick_WithoutFailureEnvironment_Works()
        {
            RLConfigModelTraining config = CreateAgentConfig(0);
            ServiceEvaRL agent = CreateTrainingAgent(config);

            using (var log = CapturingLogger.Capture())
            {
                // Before, SequenceEqual with null threw ArgumentNullException, and zeros were returned:
                double[] qValues = agent.TrainingTick(new RLWorkingModel { CurrentEnvironment = new[] { 0.5 } });

                ClassicAssert.IsTrue(qValues.All(q => q > 0));
                ClassicAssert.AreEqual(1, config.MainTail.Count);
                CollectionAssert.IsEmpty(log.Errors);
            }
        }

        [Test]
        public void TrainingTick_Exploration_HistoryKeepsQValuesOfNetwork()
        {
            RLConfigModelTraining config = CreateAgentConfig(1);
            ServiceEvaRL agent = CreateTrainingAgent(config);
            var model = new RLWorkingModel { CurrentEnvironment = new[] { 0.5 }, FailureEnvironment = new[] { 1.0 } };

            double[] networkQValues = agent.UseAgent(model);

            for (int i = 0; i < 20; i++)
            {
                double[] result = agent.TrainingTick(model);
                RLTail tail = config.MainTail[i];

                // Before, the swapped vector was the target of the re-training:
                CollectionAssert.AreEqual(networkQValues, tail.QValues, "The history keeps the Q-values of the network");
                ClassicAssert.AreEqual(result.Max(), result[tail.ActionIndex], "The caller takes the chosen action as the greatest one");
                CollectionAssert.AreEquivalent(networkQValues, result);
            }

            // GreedyChance = 1: every action is random, both of them are chosen in 20 ticks (the chance of the opposite is 2^-19):
            ClassicAssert.AreEqual(2, config.MainTail.Select(t => t.ActionIndex).Distinct().Count());
        }

        [Test]
        public void TrainingTick_WithoutExploration_BestAction()
        {
            RLConfigModelTraining config = CreateAgentConfig(0);
            ServiceEvaRL agent = CreateTrainingAgent(config);
            var model = new RLWorkingModel { CurrentEnvironment = new[] { 0.5 }, FailureEnvironment = new[] { 1.0 } };

            double[] networkQValues = agent.UseAgent(model);
            double[] result = agent.TrainingTick(model);

            CollectionAssert.AreEqual(networkQValues, result);
            ClassicAssert.AreEqual(Array.IndexOf(networkQValues, networkQValues.Max()), config.MainTail.Single().ActionIndex);
        }

        [Test]
        public void WithChosenActionGreatest_SwapsCopy()
        {
            double[] qValues = { 0.1, 0.7, 0.3 };

            CollectionAssert.AreEqual(new[] { 0.1, 0.3, 0.7 }, RLManager.WithChosenActionGreatest(qValues, 2));
            CollectionAssert.AreEqual(new[] { 0.1, 0.7, 0.3 }, RLManager.WithChosenActionGreatest(qValues, 1));
            CollectionAssert.AreEqual(new[] { 0.1, 0.7, 0.3 }, qValues, "The Q-values of the network are not changed");
        }

        [Test]
        public void UseAgent_WrongEnvironmentLength_NullOrArgumentException()
        {
            RLConfigModelTraining config = CreateAgentConfig(0);
            ServiceEvaRL agent = CreateTrainingAgent(config);
            var model = new RLWorkingModel { CurrentEnvironment = new[] { 0.5, 0.5 } };

            using (var log = CapturingLogger.Capture())
            {
                // Before, NullReferenceException was caught, and zeros were returned:
                ClassicAssert.IsNull(agent.UseAgent(model));
                ClassicAssert.AreEqual(1, log.ErrorsOfType(ErrorType.NonEqualsInputLengths).Count);
                ClassicAssert.AreEqual(1, log.Errors.Count, "Logged once");

                Assert.Throws<ArgumentException>(() => agent.TrainingTick(model));
                ClassicAssert.AreEqual(2, log.Errors.Count);
                CollectionAssert.IsEmpty(config.MainTail);
            }
        }

        [Test]
        public void TrainingTick_FailureWithoutTrainingConfiguration_InvalidOperationException()
        {
            ServiceEvaRL agent = CreateAgentWithoutTraining();

            using (var log = CapturingLogger.Capture())
            {
                // Before, Exception (and it was caught: the agent returned zeros):
                Assert.Throws<InvalidOperationException>(() =>
                    agent.TrainingTick(new RLWorkingModel { CurrentEnvironment = new[] { 1.0 }, FailureEnvironment = new[] { 1.0 } }));

                ClassicAssert.AreEqual(1, log.ErrorsOfType(ErrorType.NoTrainingConfiguration).Count);
                ClassicAssert.AreEqual(1, log.Errors.Count);
            }
        }

        [Test]
        public void TrainingTick_AgentNotCreated_InvalidOperationException()
        {
            Assert.Throws<InvalidOperationException>(() => new ServiceEvaRL().TrainingTick(new RLWorkingModel { CurrentEnvironment = new[] { 0.5 } }));
        }

        [Test]
        public void BackupMemory_AgentWithoutTrainingConfiguration_True()
        {
            ServiceEvaRL agent = CreateAgentWithoutTraining();
            string backupFolder = Path.Combine(_testFolder, "Backup");

            // Before, CheckMemory threw NullReferenceException without TrainingConfigurationLite:
            ClassicAssert.IsTrue(agent.BackupMemory(backupFolder));
            ClassicAssert.AreEqual(1, Directory.GetDirectories(Path.Combine(backupFolder, ".memory_backups")).Length);
        }

        [Test]
        public void CreateAgent_MemoryCannotBeLoaded_False()
        {
            string memoryFolder = Path.Combine(_testFolder, "Agent");
            var location = new MemoryLocation(memoryFolder);
            ClassicAssert.IsTrue(FileManager.PrepareMemory(location, AgentStructure));
            File.WriteAllText(location.NetworkMemoryFilePath, "damaged");

            var agent = new ServiceEvaRL();

            using (var log = CapturingLogger.Capture())
            {
                ClassicAssert.IsFalse(agent.CreateAgent(new RLConfigModel { ActionsCount = 2 }, AgentStructure, memoryFolder));
                ClassicAssert.AreEqual(1, log.ErrorsOfType(ErrorType.MemoryInitializeError).Count);

                ClassicAssert.IsNull(agent.UseAgent(new RLWorkingModel { CurrentEnvironment = new[] { 0.5 } }));
            }
        }

        #endregion
    }
}
