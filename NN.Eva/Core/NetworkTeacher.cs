using NN.Eva.Models;
using NN.Eva.Services;
using System;
using System.Collections.Generic;
using NN.Eva.Models.Database;
using System.Diagnostics;

namespace NN.Eva.Core
{
    /// <summary>
    /// Training machinery of ServiceEvaNN. Will be internal in 2.0
    /// </summary>
    [Obsolete("NetworksTeacher will be internal in 2.0: use ServiceEvaNN (CreateNetwork, Train, Handle, CalculateStatistic, BackupMemory and others). See docs/MIGRATION.md in https://github.com/Turchak411/NN.Eva")]
    public class NetworksTeacher
    {
        /// <summary>
        /// The network used by Handle, the tests and the statistic, and the operations with its memory (shared with RLManager).
        /// Training never changes the network object: it trains its own copy, and after every part of the training
        /// the keeper gets a copy of the trained network, so Handle from another thread sees either the previous
        /// or the new network, never partially changed weights
        /// </summary>
        private readonly NetworkMemoryKeeper _keeper;

        /// <summary>
        /// Trainings of one network run one after another
        /// </summary>
        private readonly object _trainingSync = new object();

        private NetworkStructure _networkStructure;

        /// <summary>
        /// Global current iterations
        /// </summary>
        public int Iteration { get; set; } = 0;

        /// <summary>
        /// Testing objects
        /// </summary>
        public List<TrainObject> TestVectors { get; set; }

        /// <summary>
        /// Memory folder of this network: its memory is loaded from and saved there
        /// </summary>
        internal MemoryLocation MemoryLocation => _keeper.MemoryLocation;

        /// <summary>
        /// Teacher of the network from the memory folder of the last created network (FileManager.MemoryFolderPath)
        /// </summary>
        /// <param name="networkStructure"></param>
        public NetworksTeacher(NetworkStructure networkStructure)
            : this(networkStructure, FileManager.GetGlobalMemoryLocation()) { }

        /// <summary>
        /// Teacher of the network from the memory folder
        /// </summary>
        internal NetworksTeacher(NetworkStructure networkStructure, MemoryLocation memoryLocation)
        {
            _networkStructure = networkStructure;

            _keeper = new NetworkMemoryKeeper(networkStructure, memoryLocation);
            _keeper.LoadInitialNetwork();
        }

        #region Trained testing

        /// <summary>
        /// Common test data from TestVector datafile
        /// </summary>
        /// <param name="isColorized"></param>
        public void CommonTest(bool isColorized = false)
        {
            if (TestVectors == null) return;

            // One network for all test vectors (a training in another thread can replace it):
            NeuralNetwork net = _keeper.Network;

            for (int k = 0; k < TestVectors.Count; k++)
            {
                // Получение ответа:
                string handlingErrorText = "";
                var outputVector = net.Handle(TestVectors[k].VectorValues, ref handlingErrorText);

                if (outputVector != null)
                {
                    // All outputs of the network (before, only the first one); one output is printed as before:
                    if (outputVector.Length == 1)
                    {
                        Console.ForegroundColor = GetColorByActivation(outputVector[0]);
                        Console.Write($"{outputVector[0]:f5}\t");
                        continue;
                    }

                    Console.ForegroundColor = ConsoleColor.Gray;
                    Console.Write('[');

                    for (int i = 0; i < outputVector.Length; i++)
                    {
                        Console.ForegroundColor = GetColorByActivation(outputVector[i]);
                        Console.Write(i == 0 ? $"{outputVector[i]:f5}" : $" {outputVector[i]:f5}");
                    }

                    Console.ForegroundColor = ConsoleColor.Gray;
                    Console.Write("]\t");
                }
                else
                {
                    Logger.LogError(ErrorType.NonEqualsInputLengths, handlingErrorText);
                    break;
                }
            }

            Console.ForegroundColor = ConsoleColor.Gray;
            Console.Write('\n');
        }

        private ConsoleColor GetColorByActivation(double value)
        {
            if (value > 0.95)
            {
                return ConsoleColor.Red;
            }

            if (value > 0.8)
            {
                return ConsoleColor.Magenta;
            }

            if (value > 0.5)
            {
                return ConsoleColor.Yellow;
            }

            return ConsoleColor.Gray;
        }

        /// <summary>
        /// Calculating learning statistic on all rows of the datasets from the training configuration
        /// </summary>
        /// <param name="trainingConfig"></param>
        public void CalculateStatistic(TrainingConfiguration trainingConfig)
        {
            if (!FileManager.TryLoadTrainingDatasets(trainingConfig, out List<double[]> inputDataSets, out List<double[]> outputDataSets))
            {
                return;
            }

            PrintLearningStatistic(trainingConfig, inputDataSets, outputDataSets, true);
        }

        /// <summary>
        /// Printing the share of correct answers of the current network (the same network that Handle() uses)
        /// </summary>
        private void PrintLearningStatistic(TrainingConfiguration trainingConfig, List<double[]> inputSets, List<double[]> outputSets, bool withLogging = false, string elapsedTime = "")
        {
            Console.WriteLine("Start calculating statistic...");

            if (inputSets.Count == 0)
            {
                Console.WriteLine("There is no data to calculate statistic!");
                return;
            }

            bool isClassification = IsClassificationSet(outputSets);

            Console.WriteLine(isClassification
                ? "All targets are 0 or 1: an answer is correct if it is on the right side of " + ClassificationThreshold
                : "An answer is correct if its relative error is at most " + RegressionRelativeTolerance * 100 + "%");

            // Testing:
            int testPassed = 0;
            int testFailed = 0;

            // One network for all rows (a training in another thread can replace it):
            NeuralNetwork net = _keeper.Network;

            for (int i = 0; i < inputSets.Count; i++)
            {
                // Получение ответа:
                string handlingErrorText = "";
                double[] netResult = net.Handle(inputSets[i], ref handlingErrorText);

                if (netResult != null)
                {
                    if (IsAnswerCorrect(outputSets[i], netResult, isClassification))
                    {
                        testPassed++;
                    }
                    else
                    {
                        testFailed++;
                    }
                }
                else
                {
                    Logger.LogError(ErrorType.NonEqualsInputLengths, handlingErrorText);
                    return;
                }
            }

            // Logging (optional):
            if (withLogging)
            {
                Logger.LogTrainingResults(testPassed, testFailed, trainingConfig, elapsedTime);
            }

            // inputSets is not empty here, so the sum is not zero:
            Console.WriteLine("Test passed: {0}\nTest failed: {1}\nPercent learned: {2:f2}", testPassed,
                                                                                             testFailed,
                                                                                             (double)testPassed * 100 / (testPassed + testFailed));
        }

        /// <summary>
        /// Answer above this value means class 1 (when all targets are 0 or 1)
        /// </summary>
        private const double ClassificationThreshold = 0.5;

        /// <summary>
        /// Maximal relative error of a correct answer for other targets (2%)
        /// </summary>
        private const double RegressionRelativeTolerance = 0.02;

        private static bool IsClassificationSet(List<double[]> outputSets)
        {
            return outputSets.TrueForAll(set => Array.TrueForAll(set, value => value == 0.0 || value == 1.0));
        }

        /// <summary>
        /// Checking the answer of the network:
        /// classification - every output is on the right side of the threshold;
        /// regression - every output differs from the target by at most 2% of the target's absolute value
        /// (no division, so zero and negative targets are handled correctly)
        /// </summary>
        private static bool IsAnswerCorrect(double[] expected, double[] actual, bool isClassification)
        {
            if (expected.Length != actual.Length)
            {
                return false;
            }

            for (int i = 0; i < expected.Length; i++)
            {
                bool isCorrect = isClassification
                    ? (actual[i] >= ClassificationThreshold) == (expected[i] == 1.0)
                    : Math.Abs(expected[i] - actual[i]) <= RegressionRelativeTolerance * Math.Abs(expected[i]);

                if (!isCorrect)
                {
                    return false;
                }
            }

            return true;
        }

        #endregion

        #region Memory checking

        /// <summary>
        /// Checking network's memory validity
        /// </summary>
        /// <param name="memoryFolder">Folder with memory.txt to check; null - the network's memory folder</param>
        /// <returns></returns>
        public bool CheckMemory(string memoryFolder = null)
        {
            return _keeper.CheckMemory(memoryFolder, true);
        }

        #endregion

        #region Datasets checking

        public bool CheckDatasets(TrainingConfiguration trainConfig, NetworkStructure networkStructure)
        {
            if (!FileManager.TryLoadTrainingDatasets(trainConfig, out List<double[]> inputSets, out List<double[]> outputSets))
            {
                return false;
            }

            return CheckDatasets(trainConfig, networkStructure, inputSets, outputSets);
        }

        /// <summary>
        /// Checking already loaded datasets (all rows): the files are not read again
        /// </summary>
        internal bool CheckDatasets(TrainingConfiguration trainConfig, NetworkStructure networkStructure, List<double[]> inputSets, List<double[]> outputSets)
        {
            Console.WriteLine("Start datasets cheсking...");

            DatasetChecker datasetChecker = new DatasetChecker();

            string errorMessage = "";
            bool isDatasetsRowsCountEquals = datasetChecker.CheckTrainingSetsCounts(ref errorMessage, inputSets, outputSets);

            if (isDatasetsRowsCountEquals)
            {
                Console.ForegroundColor = ConsoleColor.Green;
                Console.WriteLine("Dataset's rows counts is valid!");
            }
            else
            {
                Console.ForegroundColor = ConsoleColor.Red;
                Console.WriteLine($"Dataset's rows counts is invalid!");
                Console.WriteLine(errorMessage);
            }

            Console.ForegroundColor = ConsoleColor.Gray;

            return CheckSingleDataset(trainConfig.InputDatasetFilename, inputSets, datasetChecker, networkStructure, true) &&
                   CheckSingleDataset(trainConfig.OutputDatasetFilename, outputSets, datasetChecker, networkStructure, false) && isDatasetsRowsCountEquals;
        }

        public bool CheckSingleDataset(TrainingConfiguration trainConfig, DatasetChecker datasetChecker, NetworkStructure networkStructure, bool isItInputDataset)
        {
            var datasetFilename = isItInputDataset ? trainConfig.InputDatasetFilename : trainConfig.OutputDatasetFilename;

            List<double[]> dataset;

            try
            {
                dataset = FileManager.LoadTrainingDataset(datasetFilename, trainConfig);
            }
            catch (Exception ex)
            {
                Logger.LogError(ErrorType.SetMissing, ex);
                return false;
            }

            return CheckSingleDataset(datasetFilename, dataset, datasetChecker, networkStructure, isItInputDataset);
        }

        private bool CheckSingleDataset(string datasetFilename, List<double[]> dataset, DatasetChecker datasetChecker, NetworkStructure networkStructure, bool isItInputDataset)
        {
            bool isValid = true;

            Console.WriteLine($"Start dataset \"{datasetFilename}\" cheсking...");

            string errorMessage = "";

            bool isCurrentDatasetValid = isItInputDataset ? 
                                         datasetChecker.CheckInputDataset(ref errorMessage, dataset, networkStructure) :
                                         datasetChecker.CheckOutputDataset(ref errorMessage, dataset, networkStructure);

            if (isCurrentDatasetValid)
            {
                Console.ForegroundColor = ConsoleColor.Green;
                Console.WriteLine($"\"{datasetFilename}\" is valid for inputed network structure!");
            }
            else
            {
                isValid = false;
                Console.ForegroundColor = ConsoleColor.Red;
                Console.WriteLine($"\"{datasetFilename}\" - is invalid!");
                Console.WriteLine(errorMessage);
            }

            Console.ForegroundColor = ConsoleColor.Gray;

            return isValid;
        }

        public void CheckDatasetsVectorsSimilarity(TrainingConfiguration trainConfig)
        {
            // The input dataset is read in the format of the training configuration:
            CheckDatasetsVectorsSimilarity((datasetChecker, reportName) => datasetChecker.DoSimilarityGraphicReport(trainConfig, reportName));
        }

        public void CheckDatasetsVectorsSimilarity(string inputDatasetFilename)
        {
            CheckDatasetsVectorsSimilarity((datasetChecker, reportName) => datasetChecker.DoSimilarityGraphicReport(inputDatasetFilename, reportName));
        }

        private void CheckDatasetsVectorsSimilarity(Action<DatasetChecker, string> doReport)
        {
            Console.WriteLine("Starting dataset's vectors similarity...");

            DatasetChecker datasetChecker = new DatasetChecker();

            try
            {
                string reportName = "report_dataset_" + DateTime.Now.Ticks;

                doReport(datasetChecker, reportName);

                Console.ForegroundColor = ConsoleColor.Green;
                Console.WriteLine("Report created successfully!\nFilename: " + reportName + ".zip");
            }
            catch (Exception ex)
            {
                // The reason is printed (before, only "Error in report creating!"):
                Console.ForegroundColor = ConsoleColor.Red;
                Console.WriteLine("Error in report creating: " + ex.Message);
            }

            Console.ForegroundColor = ConsoleColor.Gray;
        }

        #endregion

        #region Training

        /// <summary>
        /// Training network
        /// </summary>
        /// <param name="trainingConfig"></param>
        /// <param name="iterationsToPause"></param>
        /// <param name="printLearnStatistic"></param>
        /// <param name="unsafeTrainingMode">Ignored: the lengths of the input vectors are always checked, once before the training</param>
        [Obsolete("Since 1.0.3.5 the third parameter is printLearnStatistic (before it was unsafeTrainingMode): " +
                  "a call TrainNet(config, n, true) compiles, but means something else. Use named arguments or ServiceEvaNN.Train. " +
                  "NetworksTeacher will be internal in 2.0, see docs/MIGRATION.md in https://github.com/Turchak411/NN.Eva")]
        public void TrainNet(TrainingConfiguration trainingConfig, int iterationsToPause, bool printLearnStatistic = true, bool unsafeTrainingMode = false)
        {
            TrainingSchedule.Validate(trainingConfig, iterationsToPause, nameof(trainingConfig));

            if (!FileManager.TryLoadTrainingDatasets(trainingConfig, out List<double[]> inputSets, out List<double[]> outputSets))
            {
                return;
            }

            TrainNet(trainingConfig, iterationsToPause, printLearnStatistic, inputSets, outputSets);
        }

        /// <summary>
        /// Training network on already loaded datasets (all rows): the files are not read again,
        /// the rows are split into training and validation sets here, once
        /// </summary>
        /// <exception cref="OperationCanceledException">TrainingConfiguration.CancellationToken is canceled: the network
        /// and its memory stay after the last finished part</exception>
        internal void TrainNet(TrainingConfiguration trainingConfig, int iterationsToPause, bool printLearnStatistic,
                               List<double[]> inputSets, List<double[]> outputSets)
        {
            // Before, iterationsToPause <= 0 (except -1) or EndIteration == StartIteration hung the training
            // (the list of parts grew until OutOfMemoryException):
            TrainingSchedule.Validate(trainingConfig, iterationsToPause, nameof(trainingConfig));

            // Two trainings of one network at once would write the same memory file:
            lock (_trainingSync)
            {
                TrainNetLocked(trainingConfig, iterationsToPause, printLearnStatistic, inputSets, outputSets);
            }
        }

        private void TrainNetLocked(TrainingConfiguration trainingConfig, int iterationsToPause, bool printLearnStatistic,
                                    List<double[]> inputSets, List<double[]> outputSets)
        {
            // Start process timer:
            Stopwatch stopWatch = new Stopwatch();
            stopWatch.Start();

            Iteration = trainingConfig.EndIteration;

            #region Split data into training and validation sets

            List<double[]> inputDataSets_training;
            List<double[]> inputDataSets_validation;
            List<double[]> outputDataSets_training;
            List<double[]> outputDataSets_validation;

            try
            {
                (inputDataSets_training, inputDataSets_validation, outputDataSets_training, outputDataSets_validation) =
                    FileManager.SplitTrainingSets(inputSets, outputSets, trainingConfig.ValidationSetSize, trainingConfig.ValidationSplitSeed);
            }
            catch (Exception ex)
            {
                Logger.LogError(ErrorType.SetMissing, ex);
                return;
            }

            #endregion

            Console.WriteLine("Training start...");
            try
            {
                // All settings are copied to the parts (learning rate, shuffling...); the learning rate decreases
                // from the start of the whole training:
                List<TrainingConfiguration> trainingConfigs = TrainingSchedule.CreateParts(trainingConfig, iterationsToPause);

                // BProp trains a copy: Handle from another thread keeps using the keeper's network, which training does not change
                // (before, it read partially changed weights and changed the answers the training used):
                SingleNetworkTeacher netSubTeacher = new SingleNetworkTeacher
                {
                    Network = _keeper.Network?.Clone(),
                    NetworkStructure = _networkStructure,
                    TrainingConfiguration = trainingConfig,
                    InputDatasets = inputDataSets_training.ToArray(),
                    OutputDatasets = outputDataSets_training.ToArray(),
                    MemoryLocation = MemoryLocation
                };

                bool isTrained = netSubTeacher.TrainParts(trainingConfigs, "Training", part =>
                {
                    // Taking the trained network, so the test below and Handle() use it. The next part goes on training
                    // netSubTeacher.Network, so the keeper gets a separate network that nobody changes:
                    _keeper.Network = GetTrainedNetwork(netSubTeacher);

                    // Test after this iteration's part
                    CommonTest(true);
                });

                stopWatch.Stop();

                if (!isTrained)
                {
                    return;
                }

                Console.WriteLine("Training success!");

                // Print spend time in [HH:MM:SS]:
                string elapsedTime = Logger.FormatElapsedTime(stopWatch.Elapsed);
                Console.WriteLine("Time spend: " + elapsedTime);

                if(printLearnStatistic)
                {
                    if (inputDataSets_validation.Count > 0)
                    {
                        PrintLearningStatistic(trainingConfig, inputDataSets_validation, outputDataSets_validation, true, elapsedTime);
                    }
                    else
                    {
                        Console.WriteLine("Validation set is empty (ValidationSetSize = 0): statistic is calculated on the training set.");
                        PrintLearningStatistic(trainingConfig, inputDataSets_training, outputDataSets_training, true, elapsedTime);
                    }
                }
            }
            catch (OperationCanceledException)
            {
                // Canceled by the user, not an error: the network and its memory stay after the last finished part
                Console.WriteLine("Training canceled.");
                throw;
            }
            catch (Exception ex)
            {
                Logger.LogError(ErrorType.TrainError, ex);
            }
        }

        /// <summary>
        /// Getting the network trained by the sub-teacher: a copy of its Network, which every algorithm leaves trained.
        /// Before, the network trained by RProp, ParallelRProp or the genetic algorithm was reloaded from memory.txt
        /// </summary>
        private static NeuralNetwork GetTrainedNetwork(SingleNetworkTeacher netSubTeacher)
        {
            return netSubTeacher.Network.Clone();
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
        /// or Guid.Empty. ServiceEvaNN.BackupMemory with userId passes it explicitly</remarks>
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
            _keeper.BackupMemory(memoryFolder, backupsDirectoryName, dbConfig, userId, networkStructureInfo, Iteration);
        }

        /// <summary>
        /// Deleting the last database backup of the network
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
        /// <remarks>If the destination is the network's own memory file, the network is reloaded from it:
        /// Handle and the next training use the loaded memory. Before, only RProp and the genetic algorithm
        /// used it (they read the file), BProp and Handle kept the previous network and BProp overwrote the file</remarks>
        public void DBMemoryLoad(DatabaseConfig dbConfig, Guid networkID, string destinationMemoryFilePath)
        {
            _keeper.DBMemoryLoad(dbConfig, networkID, destinationMemoryFilePath);
        }

        #endregion

        #region Handling

        public double[] Handle(double[] data)
        {
            try
            {
                string handlingErrorText = "";
                double[] netResult = _keeper.Network.Handle(data, ref handlingErrorText);

                if (netResult == null)
                {
                    Logger.LogError(ErrorType.NonEqualsInputLengths, handlingErrorText);
                    return null;
                }
                else
                {
                    return netResult;
                }
            }
            catch
            {
                return null;
            }
        }

        #endregion
    }
}
