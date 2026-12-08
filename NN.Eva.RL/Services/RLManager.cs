using System;
using System.Linq;
using System.Collections.Generic;
using NN.Eva.Core;
using NN.Eva.Models;
using NN.Eva.Models.Database;
using NN.Eva.Services;
using NN.Eva.Models.RL;

namespace NN.Eva.RL.Services
{
    /// <summary>
    /// Agent machinery of ServiceEvaRL. Will be internal in 2.0
    /// </summary>
    [Obsolete("RLManager will be internal in 2.0: use ServiceEvaRL (CreateAgent, UseAgent, TrainingTick, BackupMemory and others). See docs/MIGRATION.md in https://github.com/Turchak411/NN.Eva")]
    public class RLManager
    {
        /// <summary>
        /// The agent's network and the operations with its memory (shared with NetworksTeacher;
        /// before, this class had its own copies of all of them)
        /// </summary>
        private readonly NetworkMemoryKeeper _keeper;

        private NetworkStructure _networkStructure;

        private TrainingConfigurationLite _trainingConfiguration;

        private RLConfigModelTraining _configModel;

        #region Local services

        private DatasetGenerator _datasetGenerator;

        #endregion

        /// <summary>
        /// Global current iterations
        /// </summary>
        public int IterationsDone { get; private set; } = 0;

        /// <summary>
        /// The memory of the agent is loaded: false - its creation failed (the reason is logged)
        /// </summary>
        internal bool IsNetworkLoaded => _keeper.Network != null;

        /// <summary>
        /// Agent from the memory folder of the last created network (FileManager.MemoryFolderPath)
        /// </summary>
        public RLManager(NetworkStructure networkStructure, RLConfigModelTraining configModel, TrainingConfigurationLite trainingConfiguration)
            : this(networkStructure, configModel, trainingConfiguration, FileManager.GetGlobalMemoryLocation()) { }

        /// <summary>
        /// Agent from the memory folder of the last created network (FileManager.MemoryFolderPath)
        /// </summary>
        public RLManager(NetworkStructure networkStructure, RLConfigModel RLConfigModel)
            : this(networkStructure, RLConfigModel, FileManager.GetGlobalMemoryLocation()) { }

        /// <exception cref="ArgumentNullException">trainingConfiguration is null</exception>
        /// <exception cref="ArgumentOutOfRangeException">StartIteration is negative or EndIteration is not greater than StartIteration
        /// (before, EndIteration == StartIteration hung the first re-training)</exception>
        internal RLManager(NetworkStructure networkStructure, RLConfigModelTraining configModel, TrainingConfigurationLite trainingConfiguration, MemoryLocation memoryLocation)
        {
            TrainingSchedule.Validate(trainingConfiguration, TrainingSchedule.WithoutPauses, nameof(trainingConfiguration));

            _networkStructure = networkStructure;
            _trainingConfiguration = trainingConfiguration;
            _configModel = configModel;
            _datasetGenerator = new DatasetGenerator();

            _keeper = new NetworkMemoryKeeper(networkStructure, memoryLocation);
            _keeper.LoadInitialNetwork();
        }

        internal RLManager(NetworkStructure networkStructure, RLConfigModel RLConfigModel, MemoryLocation memoryLocation)
        {
            _networkStructure = networkStructure;
            _configModel = new RLConfigModelTraining(RLConfigModel);
            _datasetGenerator = new DatasetGenerator();

            _keeper = new NetworkMemoryKeeper(networkStructure, memoryLocation);
            _keeper.LoadInitialNetwork();
        }

        /// <summary>
        /// Q-values of the actions in the current environment. With training: a failure environment re-trains the agent
        /// (the result is null), otherwise the action is chosen ε-greedy and remembered in the history.
        /// An error is logged and thrown: before, the agent logged it and returned zero Q-values,
        /// which the caller could not tell from an answer
        /// </summary>
        /// <exception cref="ArgumentException">The length of the environment plus the count of actions differs from
        /// the network's input vector length (before, NullReferenceException was caught, and zeros were returned)</exception>
        /// <exception cref="InvalidOperationException">The agent's memory is not loaded, or a failure environment
        /// with training and the agent is created without a training configuration</exception>
        public double[] UseAgent(RLWorkingModel workingModel, bool withTraining = false)
        {
            try
            {
                // withTraining is checked first: the inference does not need FailureEnvironment (before, null threw
                // ArgumentNullException, and the agent returned zero Q-values):
                if (withTraining && workingModel.FailureEnvironment != null &&
                    Enumerable.SequenceEqual(workingModel.CurrentEnvironment, workingModel.FailureEnvironment))
                {
                    // Before, it was wrapped in catch (Exception ex) { throw ex; }, which lost the stack:
                    HandleAgentFailure();

                    return null;
                }

                return Handle(workingModel, withTraining);
            }
            catch (Exception ex)
            {
                // Logged once: the errors found by Handle and HandleAgentFailure are logged there with their own types
                if (!Logger.IsLogged(ex))
                {
                    Logger.LogError(withTraining ? ErrorType.TrainError : ErrorType.UnknownError, ex);
                }

                throw;
            }
        }

        private double[] Handle(RLWorkingModel workingModel, bool withTraining = false)
        {
            int actionsCount = _configModel.ActionsCount;
            double[] agentQValues = new double[actionsCount];

            // One network for all actions (DBMemoryLoad can replace it):
            NeuralNetwork network = _keeper.Network;

            if (network == null)
            {
                throw new InvalidOperationException("The agent's memory is not loaded: see the error of its creation in the log.");
            }

            double[] environment = workingModel.CurrentEnvironment;

            // One input vector for all actions: the environment, then the one-hot code of the action.
            // Before, two arrays and a Concat for every action. One pass per action stays in 1.x: the network of the agent
            // has one output (a Q-network with an output per action is RL 2.0, see docs/RL.md)
            double[] input = new double[environment.Length + actionsCount];
            Array.Copy(environment, input, environment.Length);

            for(int i = 0; i < actionsCount; i++)
            {
                if (i > 0)
                {
                    input[environment.Length + i - 1] = 0;
                }

                input[environment.Length + i] = 1;

                string handlingErrorText = "";
                double[] result = network.Handle(input, ref handlingErrorText);

                // Before, [0] of null threw NullReferenceException, and the check of the error text after the loop was unreachable:
                if (result == null)
                {
                    var error = new ArgumentException(handlingErrorText + "\n(the input vector is the environment and " +
                                                   actionsCount + " values of the action)", nameof(workingModel));
                    Logger.LogError(ErrorType.NonEqualsInputLengths, error, "");
                    throw error;
                }

                agentQValues[i] = result[0];
            }

            if (withTraining)
            {
                // By-value coping environment array:
                double[] newEnvironment = (double[])environment.Clone();

                // ε-greedy: with the probability GreedyChance a random action is explored instead of the best one
                int actionIndex = ChooseAction(agentQValues);

                // Writing to history tail: the Q-values of the network and the chosen action. Before, the Q-values were swapped,
                // so that the random action looked the best, and the swapped vector was the target of the re-training:
                _configModel.MainTail.Add(
                new RLTail
                {
                    Environment = newEnvironment,
                    QValues = agentQValues,
                    ActionIndex = actionIndex
                });

                // The oldest steps go to the fantom tail in batches (before, RemoveAt(0) of both lists on every tick - O(n) each).
                // The tails get their exact lengths before the re-training (TrimTails); between the failures
                // MainTail is at most MainTailMaxLength + TailTrimBatch steps long
                if (_configModel.MainTail.Count > Math.Max(0, _configModel.MainTailMaxLength) + TailTrimBatch(_configModel.MainTailMaxLength))
                {
                    TrimTails();
                }

                // The caller takes the action with the greatest value (as before): the chosen action is the greatest one in the result.
                // A copy: the history keeps the values of the network (the caller can change the returned array)
                return WithChosenActionGreatest(agentQValues, actionIndex);
            }

            return agentQValues;
        }

        /// <summary>
        /// Steps above MainTailMaxLength kept until they are moved to the fantom tail at once
        /// </summary>
        private static int TailTrimBatch(int mainTailMaxLength)
        {
            return Math.Max(64, mainTailMaxLength);
        }

        /// <summary>
        /// MainTail - the last MainTailMaxLength steps, FantomTail - at most FantomTailMaxLength steps before them
        /// (the same tails as the step by step moving of before)
        /// </summary>
        internal void TrimTails()
        {
            List<RLTail> mainTail = _configModel.MainTail;
            List<RLTail> fantomTail = _configModel.FantomTail;

            int mainOverflow = mainTail.Count - Math.Max(0, _configModel.MainTailMaxLength);

            if (mainOverflow > 0)
            {
                fantomTail.AddRange(mainTail.GetRange(0, mainOverflow));
                mainTail.RemoveRange(0, mainOverflow);
            }

            int fantomOverflow = fantomTail.Count - Math.Max(0, _configModel.FantomTailMaxLength);

            if (fantomOverflow > 0)
            {
                fantomTail.RemoveRange(0, fantomOverflow);
            }
        }

        private static int GetMaxIndex(double[] qValues)
        {
            double maxValue = qValues.Max();

            for(int i = 0; i < qValues.Length - 1; i++)
            {
                if(qValues[i] == maxValue)
                {
                    return i;
                }
            }

            return qValues.Length - 1;
        }

        /// <summary>
        /// One generator for the whole agent (before, a new Random on every call: the calls within one tick of the clock
        /// on .NET Framework got the same sequence)
        /// </summary>
        private readonly Random _random = RandomFactory.Create();

        /// <summary>
        /// ε-greedy choice of the action: a random one with the probability GreedyChance, otherwise the best one
        /// </summary>
        private int ChooseAction(double[] qValues)
        {
            if (_random.NextDouble() < _configModel.GreedyChance)
            {
                // Before, "Used Greedy Strategy!" was printed here: on a large part of the agent's actions
                return _random.Next(qValues.Length);
            }

            return GetMaxIndex(qValues);
        }

        /// <summary>
        /// Copy of the Q-values where the chosen action has the greatest value: its value and the greatest one are swapped
        /// </summary>
        internal static double[] WithChosenActionGreatest(double[] qValues, int actionIndex)
        {
            double[] result = (double[])qValues.Clone();
            int maxIndex = GetMaxIndex(result);

            double temp = result[actionIndex];
            result[actionIndex] = result[maxIndex];
            result[maxIndex] = temp;

            return result;
        }

        #region Training

        /// <summary>
        /// Failure of the agent: the Q-value of the chosen action of the last MainTailMaxLength steps is changed by NegativePrice,
        /// of the steps before them (FantomTail) - by PositivePrice, both clipped to [0, 1]; the network is re-trained on these
        /// targets, and the history is cleared (see docs/RL.md)
        /// </summary>
        private void HandleAgentFailure()
        {
            if(_trainingConfiguration == null)
            {
                // InvalidOperationException (before, Exception): the agent is used correctly, but it can't be re-trained
                var error = new InvalidOperationException("No training configuration! Create the agent with TrainingConfigurationLite to train it.");
                Logger.LogError(ErrorType.NoTrainingConfiguration, error, "");
                throw error;
            }

            TrimTails();

            // Updating values for tails:
            UpdateTail(_configModel.FantomTail, _configModel.PositivePrice);
            UpdateTail(_configModel.MainTail, _configModel.NegativePrice);

            // The history is built once (before, twice: for the inputs and for the outputs):
            List<RLTail> history = _configModel.FantomTail.Concat(_configModel.MainTail).ToList();

            // Nothing to re-train on (a failure on the first step after the previous one). Before, the network was "trained"
            // on no examples and saved:
            bool isRetrained = history.Count == 0 || RetrainAgent(history, TrainingSchedule.WithoutPauses);

            // Clear tails:
            _configModel.MainTail = new List<RLTail>();
            _configModel.FantomTail = new List<RLTail>();

            // The memory is saved by the re-training. Before, it was saved once more here, also after a failed re-training
            // (with the partially trained network):
            if (isRetrained)
            {
                Logger.Info("Correcting success for Agent's memory!");
            }
        }

        private static void UpdateTail(List<RLTail> tail, double changingValue)
        {
            for(int i = 0; i < tail.Count; i++)
            {
                tail[i].QValues[tail[i].ActionIndex] += changingValue;

                if(tail[i].QValues[tail[i].ActionIndex] < 0)
                {
                    tail[i].QValues[tail[i].ActionIndex] = 0;
                }

                if (tail[i].QValues[tail[i].ActionIndex] > 1)
                {
                    tail[i].QValues[tail[i].ActionIndex] = 1;
                }
            }
        }

        /// <summary>
        /// Re-training a copy of the agent's network by BProp on its history; the agent takes it, and its memory is saved,
        /// only if the re-training succeeded. Before, the agent's network itself was trained, so a failed re-training
        /// left it partially trained (and it was saved). Before, it also ran in the "unsafe mode"
        /// (without the check of the lengths of the input vectors); now the lengths are checked once before the training
        /// </summary>
        /// <returns>The re-training succeeded; false - the reason is logged, the network and its memory are not changed</returns>
        private bool RetrainAgent(List<RLTail> history, int iterationsToPause)
        {
            // Generate sets for Agent learning:
            List<double[]> inputDataSets = _datasetGenerator.CreateInputSets(history);
            List<double[]> outputDataSets = _datasetGenerator.CreateOutputSets(history);

            Logger.Info("Re-training start...");
            try
            {
                var wholeRetraining = new TrainingConfiguration
                {
                    TrainingAlgorithmType = TrainingAlgorithmType.BProp,
                    StartIteration = _trainingConfiguration.StartIteration,
                    EndIteration = _trainingConfiguration.EndIteration,
                    MemoryFolder = _trainingConfiguration.MemoryFolder,
                    // The re-training after every failure of the agent does not print its progress (as before):
                    ProgressReportInterval = 0
                };

                // The same parts as of ServiceEvaNN.Train: the learning rate decreases from the start of the re-training, not of the part
                List<TrainingConfiguration> trainingConfigs = TrainingSchedule.CreateParts(wholeRetraining, iterationsToPause);

                // BProp trains a copy (UseAgent keeps using the agent's network until the re-training succeeds)
                // and saves it to the memory file of the agent:
                SingleNetworkTeacher netSubTeacher = new SingleNetworkTeacher
                {
                    Network = _keeper.Network.Clone(),
                    NetworkStructure = _networkStructure,
                    TrainingConfiguration = wholeRetraining,
                    InputDatasets = inputDataSets.ToArray(),
                    OutputDatasets = outputDataSets.ToArray(),
                    MemoryLocation = _keeper.MemoryLocation
                };

                if (!netSubTeacher.TrainParts(trainingConfigs, "Re-training", null))
                {
                    return false;
                }

                _keeper.Network = netSubTeacher.Network;

                // Only the finished re-trainings (before, also the failed ones):
                IterationsDone += _trainingConfiguration.EndIteration - _trainingConfiguration.StartIteration;

                Logger.Info("Re-training success!");
                return true;
            }
            catch (Exception ex)
            {
                Logger.LogError(ErrorType.TrainError, ex);
                return false;
            }
        }

        #endregion

        #region Memory checking

        /// <summary>
        /// Checking network's memory validity
        /// </summary>
        /// <returns></returns>
        public bool CheckMemory()
        {
            return CheckMemory(true);
        }

        /// <summary>
        /// Checking network's memory validity. A problem is always printed;
        /// the start of the check and a valid result - only if printValidResult (the training tick does not print them)
        /// </summary>
        internal bool CheckMemory(bool printValidResult)
        {
            return _keeper.CheckMemory(null, printValidResult);
        }

        #endregion

        #region Database actions

        /// <summary>
        /// Saving network's memory to local folder OR/AND to database
        /// </summary>
        /// <param name="memoryFolder"></param>
        /// <param name="backupsDirectoryName"></param>
        /// <param name="dbConfig"></param>
        /// <param name="networkStructureInfo"></param>
        /// <exception cref="MySql.Data.MySqlClient.MySqlException">Saving to the database failed: nothing is saved there, the local backup is kept</exception>
        /// <remarks>The user id of the database rows is the first folder of memoryFolder named as a Guid ("Users/{userId}/Memory"),
        /// or Guid.Empty. ServiceEvaRL.BackupMemory with userId passes it explicitly</remarks>
        public void BackupMemory(string memoryFolder = "Memory", string backupsDirectoryName = ".memory_backups",
            DatabaseConfig dbConfig = null, string networkStructureInfo = "no information")
        {
            BackupMemory(memoryFolder, backupsDirectoryName, dbConfig, MemoryLocation.ParseUserId(memoryFolder), networkStructureInfo);
        }

        /// <summary>
        /// Saving network's memory to local folder OR/AND to database
        /// </summary>
        /// <param name="userId">User id of the database rows (before, it was always parsed from memoryFolder)</param>
        /// <exception cref="MySql.Data.MySqlClient.MySqlException">Saving to the database failed: nothing is saved there, the local backup is kept</exception>
        internal void BackupMemory(string memoryFolder, string backupsDirectoryName, DatabaseConfig dbConfig, Guid userId, string networkStructureInfo)
        {
            _keeper.BackupMemory(memoryFolder, backupsDirectoryName, dbConfig, userId, networkStructureInfo, IterationsDone);
        }

        /// <summary>
        /// Deleting the last database backup of the agent's network
        /// </summary>
        /// <param name="dbConfig"></param>
        /// <exception cref="InvalidOperationException">No database backup was made</exception>
        public void DBMemoryAbort(DatabaseConfig dbConfig)
        {
            _keeper.DBMemoryAbort(dbConfig);
        }

        /// <summary>
        /// Load network's memory from database
        /// </summary>
        /// <param name="dbConfig"></param>
        /// <param name="networkID"></param>
        /// <param name="destinationMemoryFilePath"></param>
        /// <remarks>If the destination is the agent's own memory file, the agent's network is reloaded from it.
        /// Before, the agent kept the previous network and overwrote the loaded memory after the next re-training</remarks>
        public void DBMemoryLoad(DatabaseConfig dbConfig, Guid networkID, string destinationMemoryFilePath)
        {
            _keeper.DBMemoryLoad(dbConfig, networkID, destinationMemoryFilePath);
        }

        #endregion
    }
}
