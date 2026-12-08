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

        public double[] UseAgent(RLWorkingModel workingModel, bool withTraining = false)
        {
            try 
            {
                if(Enumerable.SequenceEqual(workingModel.CurrentEnvironment, workingModel.FailureEnvironment) &&
                   withTraining)
                {
                    try
                    {
                        HandleAgentFailure();
                    }
                    catch (Exception ex)
                    {
                        throw ex;
                    }

                    return null;
                }

                return Handle(workingModel, withTraining);
            }
            catch (Exception ex)
            {
                Logger.LogError(ErrorType.TrainError, ex);
                return new double[_configModel.ActionsCount];
            }
        }

        private double[] Handle(RLWorkingModel workingModel, bool withTraining = false)
        {
            string handlingErrorText = "";
            double[] agentQValues = new double[_configModel.ActionsCount];

            // One network for all actions (DBMemoryLoad can replace it):
            NeuralNetwork network = _keeper.Network;

            for(int i = 0; i < agentQValues.Length; i++)
            {
                double[] actionsVector = new double[_configModel.ActionsCount];
                actionsVector[i] = 1;

                agentQValues[i] = network.Handle(workingModel.CurrentEnvironment.Concat(actionsVector).ToArray(), ref handlingErrorText)[0];
            }

            if(handlingErrorText != "")
            {
                Logger.LogError(ErrorType.UnknownError, handlingErrorText);
            }

            if (withTraining)
            {
                // By-value coping environment array:
                double[] newEnvironment = new double[workingModel.CurrentEnvironment.Length];
                Array.Copy(workingModel.CurrentEnvironment, newEnvironment, workingModel.CurrentEnvironment.Length);

                // User greedy strategy feature:
                agentQValues = UseGreedyStrategy(agentQValues);

                // Writing to history tail:
                _configModel.MainTail.Add(
                new RLTail
                {
                    Environment = newEnvironment,
                    QValues = agentQValues,
                    ActionIndex = GetMaxIndex(agentQValues)
                });

                if (_configModel.MainTail.Count > _configModel.MainTailMaxLength)
                {
                    _configModel.FantomTail.Add(
                        new RLTail
                        {
                            Environment = _configModel.MainTail[0].Environment,
                            QValues = _configModel.MainTail[0].QValues,
                            ActionIndex = _configModel.MainTail[0].ActionIndex
                        });

                    _configModel.MainTail.RemoveAt(0);

                    if (_configModel.FantomTail.Count > _configModel.FantomTailMaxLength)
                    {
                        _configModel.FantomTail.RemoveAt(0);
                    }
                }
            }

            return agentQValues;
        }

        private int GetMaxIndex(double[] qValues)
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

        private double[] UseGreedyStrategy(double[] values)
        {
            Random rnd = new Random();

            if(rnd.NextDouble() < _configModel.GreedyChance)
            {
                int fakeIndex = rnd.Next(values.Length);
                int maxIndex = GetMaxIndex(values);

                double temp = values[fakeIndex];
                values[fakeIndex] = values[maxIndex];
                values[maxIndex] = temp;

                // Before, "Used Greedy Strategy!" was printed here: on a large part of the agent's actions
            }

            return values;
        }

        #region Training

        private void HandleAgentFailure()
        {
            if(_trainingConfiguration == null)
            {
                Logger.LogError(ErrorType.NoTrainingConfiguration);
                throw new Exception("No training configuration!");
            }

            // Updating values for tails:
            _configModel.FantomTail = UpdateTail(_configModel.FantomTail, _configModel.PositivePrice);
            _configModel.MainTail = UpdateTail(_configModel.MainTail, _configModel.NegativePrice);

            // Re-training agent:
            RetrainAgent(TrainingSchedule.WithoutPauses);

            // Clear tails:
            _configModel.MainTail = new List<RLTail>();
            _configModel.FantomTail = new List<RLTail>();

            // Save memory:
            _keeper.Network.SaveMemory(_keeper.MemoryLocation.NetworkMemoryFilePath, _networkStructure);

            Console.WriteLine("Correcting success for Agent's memory!");
        }

        private List<RLTail> UpdateTail(List<RLTail> tail, double changingValue)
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

            return tail;
        }

        /// <summary>
        /// Re-training the agent's network by BProp on its history. Before, it ran in the "unsafe mode"
        /// (without the check of the lengths of the input vectors); now the lengths are checked once before the training
        /// </summary>
        private void RetrainAgent(int iterationsToPause)
        {
            IterationsDone += _trainingConfiguration.EndIteration - _trainingConfiguration.StartIteration;

            // Generate sets for Agent learning:
            List<double[]> inputDataSets = _datasetGenerator.CreateInputSets(_configModel.FantomTail.Concat(_configModel.MainTail).ToList());
            List<double[]> outputDataSets = _datasetGenerator.CreateOutputSets(_configModel.FantomTail.Concat(_configModel.MainTail).ToList());

            Console.WriteLine("Re-training start...");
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

                // BProp trains the agent's network itself (as before):
                SingleNetworkTeacher netSubTeacher = new SingleNetworkTeacher
                {
                    Network = _keeper.Network,
                    NetworkStructure = _networkStructure,
                    TrainingConfiguration = wholeRetraining,
                    InputDatasets = inputDataSets.ToArray(),
                    OutputDatasets = outputDataSets.ToArray(),
                    MemoryLocation = _keeper.MemoryLocation
                };

                if (!netSubTeacher.TrainParts(trainingConfigs, "Re-training", null))
                {
                    return;
                }

                // Проведение завершающих операций после обучения модели:
                // В общем случае - получение данных обученной сети от "подучителя":
                _keeper.Network = netSubTeacher.Network;

                Console.WriteLine("Re-training success!");
            }
            catch (Exception ex)
            {
                Logger.LogError(ErrorType.TrainError, ex);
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
