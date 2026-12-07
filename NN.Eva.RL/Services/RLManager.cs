using System;
using System.IO;
using System.Linq;
using System.Collections.Generic;
using NN.Eva.Core;
using NN.Eva.Core.Database;
using NN.Eva.Models;
using NN.Eva.Models.Database;
using NN.Eva.Services;
using NN.Eva.Models.RL;
using NN.Eva.Extensions;

namespace NN.Eva.RL.Services
{
    public class RLManager
    {
        private NeuralNetwork _net;

        private NetworkStructure _networkStructure;

        private TrainingConfigurationLite _trainingConfiguration;

        private RLConfigModelTraining _configModel;

        #region Local services

        private MemoryChecker _memoryChecker;

        private DatasetGenerator _datasetGenerator;

        #endregion

        /// <summary>
        /// Id of the network saved by the last database backup (the network object
        /// and its Id are recreated after training, so the Id has to be remembered)
        /// </summary>
        private Guid? _lastDBBackupNetworkId;

        /// <summary>
        /// Global current iterations
        /// </summary>
        public int IterationsDone { get; private set; } = 0;

        /// <summary>
        /// Memory folder of this agent: its memory is loaded from and saved there
        /// </summary>
        private readonly MemoryLocation _memoryLocation;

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

        internal RLManager(NetworkStructure networkStructure, RLConfigModelTraining configModel, TrainingConfigurationLite trainingConfiguration, MemoryLocation memoryLocation)
        {
            _networkStructure = networkStructure;
            _trainingConfiguration = trainingConfiguration;
            _configModel = configModel;
            _memoryLocation = memoryLocation;

            _memoryChecker = new MemoryChecker();
            _datasetGenerator = new DatasetGenerator();

            InitializeNetwork();
        }

        internal RLManager(NetworkStructure networkStructure, RLConfigModel RLConfigModel, MemoryLocation memoryLocation)
        {
            _networkStructure = networkStructure;
            _configModel = new RLConfigModelTraining(RLConfigModel);
            _memoryLocation = memoryLocation;

            _memoryChecker = new MemoryChecker();
            _datasetGenerator = new DatasetGenerator();

            InitializeNetwork();
        }

        private void InitializeNetwork()
        {
            if (!_memoryChecker.IsValid(_memoryLocation.ClearMemoryFilePath, _networkStructure))
            {
                Logger.LogError(ErrorType.MemoryInitializeError);
                return;
            }

            try
            {
                // Ицициализация сети по одинаковому шаблону:
                _net = new NeuralNetwork(FileManager.ReadNetworkMemory(_memoryLocation, MemoryLocation.NetworkMemoryFileName),
                                         _networkStructure.NeuronsByLayers, _networkStructure.Alpha);
            }
            catch (Exception ex)
            {
                Logger.LogError(ErrorType.MemoryInitializeError, ex);
            }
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

            for(int i = 0; i < agentQValues.Length; i++)
            {
                double[] actionsVector = new double[_configModel.ActionsCount];
                actionsVector[i] = 1;

                agentQValues[i] = _net.Handle(workingModel.CurrentEnvironment.ConcatArray(actionsVector), ref handlingErrorText)[0];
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

                Console.WriteLine("Used Greedy Strategy!");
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
            RetrainAgent(_trainingConfiguration.EndIteration - _trainingConfiguration.StartIteration, true);

            // Clear tails:
            _configModel.MainTail = new List<RLTail>();
            _configModel.FantomTail = new List<RLTail>();

            // Save memory:
            _net.SaveMemory(_memoryLocation.NetworkMemoryFilePath, _networkStructure);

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

        private void RetrainAgent(int iterationsToPause, bool unsafeTrainingMode = false)
        {
            IterationsDone += _trainingConfiguration.EndIteration - _trainingConfiguration.StartIteration;

            // Generate sets for Agent learning:
            List<double[]> inputDataSets = _datasetGenerator.CreateInputSets(_configModel.FantomTail.Concat(_configModel.MainTail).ToList());
            List<double[]> outputDataSets = _datasetGenerator.CreateOutputSets(_configModel.FantomTail.Concat(_configModel.MainTail).ToList());

            Console.WriteLine("Re-training start...");
            try
            {
                List<TrainingConfiguration> trainingConfigs = InitializeTrainingSubConfigs(iterationsToPause);

                // Initialize teachers:
                SingleNetworkTeacher netSubTeacher = new SingleNetworkTeacher
                {
                    Network = _net,
                    NetworkStructure = _networkStructure,
                    TrainingConfiguration = new TrainingConfiguration
                    {
                        TrainingAlgorithmType = TrainingAlgorithmType.BProp,
                        StartIteration = _trainingConfiguration.StartIteration,
                        EndIteration = _trainingConfiguration.EndIteration,
                        MemoryFolder = _trainingConfiguration.MemoryFolder
                    },
                    InputDatasets = inputDataSets.ToArray(),
                    OutputDatasets = outputDataSets.ToArray(),
                    SafeTrainingMode = !unsafeTrainingMode,
                    MemoryLocation = _memoryLocation
                };

                // Training by parts of iterations:
                for (int j = 0; j < trainingConfigs.Count; j++)
                {
                    netSubTeacher.TrainingConfiguration = trainingConfigs[j];

                    // Training runs in the calling thread: an exception goes to the catch-block below
                    // instead of terminating the whole process (as it does in a separate Thread),
                    // and no CPU core is spent on waiting for a thread:
                    netSubTeacher.Train();

                    if (!netSubTeacher.LastTrainingSuccess)
                    {
                        return;
                    }

                    if (j != trainingConfigs.Count - 1)
                    {
                        Console.WriteLine("Iterations already finished: " + iterationsToPause * (j + 1));
                    }
                    else
                    {
                        Console.WriteLine("Iterations already finished: " + _trainingConfiguration.EndIteration);
                    }
                }

                // Проведение завершающих операций после обучения модели:
                // В общем случае - получение данных обученной сети от "подучителя":
                _net = netSubTeacher.Network;

                Console.WriteLine("Re-training success!");
            }
            catch (Exception ex)
            {
                Logger.LogError(ErrorType.TrainError, ex);
            }
        }

        private List<TrainingConfiguration> InitializeTrainingSubConfigs(int iterationsToPause)
        {
            List<TrainingConfiguration> trainingConfigs = new List<TrainingConfiguration>();

            int currentIterPosition = _trainingConfiguration.StartIteration;
            while (true)
            {
                if (_trainingConfiguration.EndIteration - currentIterPosition - 1 >= iterationsToPause)
                {
                    var trainingConfigItem = new TrainingConfiguration
                    {
                        TrainingAlgorithmType = TrainingAlgorithmType.BProp,
                        StartIteration = currentIterPosition,
                        EndIteration = currentIterPosition + iterationsToPause,
                        MemoryFolder = _trainingConfiguration.MemoryFolder
                    };

                    trainingConfigs.Add(trainingConfigItem);

                    currentIterPosition += iterationsToPause;
                }
                else
                {
                    var trainingConfigItem = new TrainingConfiguration
                    {
                        TrainingAlgorithmType = TrainingAlgorithmType.BProp,
                        StartIteration = currentIterPosition,
                        EndIteration = _trainingConfiguration.EndIteration,
                        MemoryFolder = _trainingConfiguration.MemoryFolder
                    };

                    trainingConfigs.Add(trainingConfigItem);

                    break;
                }
            }

            Console.WriteLine("Train sub-configuration objects created!");

            return trainingConfigs;
        }

        #endregion

        #region Memory checking

        /// <summary>
        /// Checking network's memory validity
        /// </summary>
        /// <param name="memoryFolder"></param>
        /// <returns></returns>
        public bool CheckMemory()
        {
            bool isValid = true;

            Console.WriteLine("Start memory cheсking...");

            string memoryFilePath = _memoryLocation.NetworkMemoryFilePath;

            bool isCurrentNetMemoryValid = _networkStructure == null ?
                _memoryChecker.IsFileNotCorrupted(memoryFilePath)
                : _memoryChecker.IsValid(memoryFilePath, _networkStructure) &&
                  FileManager.IsMemoryEqualsDefault(_memoryLocation, memoryFilePath);

            if (isCurrentNetMemoryValid)
            {
                Console.ForegroundColor = ConsoleColor.Green;
                Console.WriteLine("memory.txt is valid.");
            }
            else
            {
                isValid = false;
                Console.ForegroundColor = ConsoleColor.Red;
                Console.WriteLine("memory.txt - is invalid!");
            }

            Console.ForegroundColor = ConsoleColor.Gray;

            return isValid;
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
        public void BackupMemory(string memoryFolder = "Memory", string backupsDirectoryName = ".memory_backups",
            DatabaseConfig dbConfig = null, string networkStructureInfo = "no information")
        {
            // Check for existing main backups-directory:
            string backupsDirectoryPath = Path.Combine(memoryFolder, backupsDirectoryName);

            if (!Directory.Exists(backupsDirectoryPath))
            {
                Directory.CreateDirectory(backupsDirectoryPath);
            }

            // Creating path of backuped memory:
            string backupedMemoryFoldersPath = Path.Combine(backupsDirectoryPath, $"{DateTime.Now.Day}_{DateTime.Now.Month}_{DateTime.Now.Year}_{DateTime.Now.Ticks}_{IterationsDone}");

            // Check for already-existing sub-directory (trainCount-named):
            if (!Directory.Exists(backupedMemoryFoldersPath))
            {
                Directory.CreateDirectory(backupedMemoryFoldersPath);
            }

            // Saving memory:
            _net.SaveMemory(Path.Combine(backupedMemoryFoldersPath, MemoryLocation.NetworkMemoryFileName), _networkStructure);

            // Parsing userID:
            Guid userId = NetworksTeacher.ParseUserId(memoryFolder);

            // Saving memory to database:
            if (dbConfig != null)
            {
                Console.WriteLine("Backuping memory to database...");

                SavingMemoryToDB(dbConfig, networkStructureInfo, userId);
            }

            Console.WriteLine("Memory backuped!");
        }

        private void SavingMemoryToDB(DatabaseConfig dbConfig, string networkStructure, Guid userId)
        {
            try
            {
                DBInserter dbInserter = new DBInserter(dbConfig);

                // Remembering the id first, so even a partially saved backup can be aborted:
                _lastDBBackupNetworkId = _net.Id;

                // Saving networks info:
                _net.SaveMemoryToDB(IterationsDone, networkStructure, userId, dbInserter);
                Console.WriteLine("Networks memory backuped to database successfully!");
            }
            catch (Exception ex)
            {
                Logger.LogError(ErrorType.DBInsertError, "Save memory to database error!\n" + ex);
                Console.WriteLine($" {DateTime.Now} Save memory to database error!\n {ex}");
            }
        }

        /// <summary>
        /// Deleting the last database backup of the agent's network
        /// </summary>
        /// <param name="dbConfig"></param>
        /// <exception cref="InvalidOperationException">No database backup was made</exception>
        public void DBMemoryAbort(DatabaseConfig dbConfig)
        {
            if (_lastDBBackupNetworkId == null)
            {
                Logger.LogError(ErrorType.DBDeleteError, "There is no database backup of the network to abort!");
                throw new InvalidOperationException("There is no database backup of the network to abort.");
            }

            try
            {
                new DBDeleter(dbConfig).DeleteNetwork(_lastDBBackupNetworkId.Value);
                _lastDBBackupNetworkId = null;

                Console.WriteLine("Another network's memory backup aborted successfully!");
            }
            catch (Exception ex)
            {
                Logger.LogError(ErrorType.DBDeleteError, "DB Memory backup aborting error!\n" + ex);
                Console.WriteLine($" {DateTime.Now } DB Memory backup aborting error!\n {ex}");
                throw;
            }
        }

        /// <summary>
        /// Load network's memory from database
        /// </summary>
        /// <param name="dbConfig"></param>
        /// <param name="networkID"></param>
        /// <param name="destinationMemoryFilePath"></param>
        public void DBMemoryLoad(DatabaseConfig dbConfig, Guid networkID, string destinationMemoryFilePath)
        {
            try
            {
                new DBSelector(dbConfig).LoadMemoryToFile(networkID, destinationMemoryFilePath);
            }
            catch (Exception ex)
            {
                Logger.LogError(ErrorType.DBMemoryLoadError, "DB Memory loading error!\n" + ex);
                Console.WriteLine($" {DateTime.Now } DB Memory loading error!\n {ex}");
                throw;
            }
        }

        #endregion
    }
}