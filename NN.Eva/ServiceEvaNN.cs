using System;
using System.Diagnostics;
using NN.Eva.Core;
using NN.Eva.Models;
using NN.Eva.Models.Database;
using NN.Eva.Services;

namespace NN.Eva
{
    /// <summary>
    /// Facade of a feed-forward network.
    /// Thread safety:
    /// - Handle can be called from several threads at once, also while Train runs in another thread:
    ///   it uses the network after the last finished part of the training (iterationsToPause), never partially changed weights;
    /// - two Train calls of one instance run one after another;
    /// - CreateNetwork must finish before any other call; BackupMemory, DBMemoryLoad and DBMemoryAbort
    ///   must not run concurrently with Train or with each other;
    /// - different instances with different memory folders are independent.
    /// Console output and the log files are shared by all instances
    /// </summary>
    public class ServiceEvaNN
    {
        // NetworksTeacher is obsolete only as a public type (it will be internal in 2.0); the facade keeps using it:
#pragma warning disable CS0618
        private NetworksTeacher _networkTeacher = null;
#pragma warning restore CS0618

        private NetworkStructure _networkStructure = null;

        private readonly object _trainingSync = new object();

        /// <summary>
        /// Creating FeedForward - Neural Network
        /// </summary>
        /// <param name="memoryFolderName">Folder with Network's memory: the network is loaded from and saved to it.
        /// Every ServiceEvaNN keeps its own folder, so several networks can work in one process</param>
        /// <param name="networkStructure">Network's structure</param>
        /// <param name="testDatasetPath">Filepath to dataset to test memory</param>
        /// <returns>Returns success result of network creating</returns>
        public bool CreateNetwork(string memoryFolderName,
                                  NetworkStructure networkStructure,
                                  string testDatasetPath = null)
        {
            _networkStructure = networkStructure;

            if (FileManager.PrepareMemory(memoryFolderName, networkStructure))
            {
#pragma warning disable CS0618 // See the field
                NetworksTeacher networkTeacher;
#pragma warning restore CS0618

                try
                {
#pragma warning disable CS0618 // See the field
                    networkTeacher = new NetworksTeacher(networkStructure, new MemoryLocation(memoryFolderName));
#pragma warning restore CS0618
                }
                catch (Exception ex)
                {
                    // Before, it was not logged:
                    Logger.LogError(ErrorType.MemoryInitializeError, ex);
                    return false;
                }

                // The reason is logged by the teacher. Before, a network whose memory could not be loaded was kept,
                // CreateNetwork returned true, and Handle returned null:
                if (!networkTeacher.IsNetworkLoaded)
                {
                    return false;
                }

                _networkTeacher = networkTeacher;

                if (testDatasetPath != null)
                {
                    _networkTeacher.TestVectors = FileManager.LoadTestDataset(testDatasetPath);
                }

                return true;
            }
            else
            {
                return false;
            }
        }

        /// <summary>
        /// Training FeedForward - NeuralNetwork
        /// </summary>
        /// <param name="trainingConfiguration"></param>
        /// <param name="printLearnStatistic"></param>
        /// <param name="processPriorityClass">Priority class of the process for the time of the training;
        /// the previous one is restored after it. A failure to change it is a warning</param>
        /// <param name="unsafeTrainingMode">Ignored: the lengths of the input vectors are always checked, once before the training</param>
        /// <param name="iterationsToPause">Iterations between pauses for testing and printing the progress (positive),
        /// -1 - without pauses. Pauses do not change the result of training</param>
        /// <exception cref="ArgumentNullException">trainingConfiguration is null</exception>
        /// <exception cref="ArgumentOutOfRangeException">StartIteration is negative, EndIteration is not greater than StartIteration
        /// or iterationsToPause is neither positive nor -1</exception>
        /// <exception cref="OperationCanceledException">TrainingConfiguration.CancellationToken is canceled</exception>
        [Obsolete("The priority of the process is the responsibility of the application: set Process.PriorityClass yourself if you need it " +
                  "and use Train(trainingConfiguration, printLearnStatistic, iterationsToPause). " +
                  "Will be removed in 2.0, see docs/MIGRATION.md in https://github.com/Turchak411/NN.Eva")]
        public void Train(TrainingConfiguration trainingConfiguration,
                          bool printLearnStatistic,
                          ProcessPriorityClass processPriorityClass,
                          bool unsafeTrainingMode = false,
                          int iterationsToPause = -1)
        {
            // Before, the priority of the whole process was set and never restored (Normal by default, so a priority
            // set by the application was reset), and a raise without rights on Linux threw Win32Exception:
            using (new ProcessPriorityScope(processPriorityClass))
            {
                Train(trainingConfiguration, printLearnStatistic, iterationsToPause);
            }
        }

        /// <summary>
        /// Training FeedForward - NeuralNetwork. The priority of the process is not changed
        /// </summary>
        /// <param name="trainingConfiguration"></param>
        /// <param name="printLearnStatistic"></param>
        /// <param name="unsafeTrainingMode">Ignored: the lengths of the input vectors are always checked, once before the training.
        /// Before, true turned off the check of every example in BProp and the genetic algorithm and logged a warning</param>
        /// <param name="iterationsToPause">Iterations between pauses for testing and printing the progress (positive),
        /// -1 - without pauses. Pauses do not change the result of training</param>
        /// <exception cref="ArgumentNullException">trainingConfiguration is null</exception>
        /// <exception cref="ArgumentOutOfRangeException">StartIteration is negative, EndIteration is not greater than StartIteration
        /// or iterationsToPause is neither positive nor -1</exception>
        /// <exception cref="OperationCanceledException">TrainingConfiguration.CancellationToken is canceled</exception>
        [Obsolete("unsafeTrainingMode is ignored: the lengths of the input vectors are always checked, once before the training (it costs nothing). " +
                  "Use Train(trainingConfiguration, printLearnStatistic, iterationsToPause). " +
                  "Will be removed in 2.0, see docs/MIGRATION.md in https://github.com/Turchak411/NN.Eva")]
        public void Train(TrainingConfiguration trainingConfiguration,
                          bool printLearnStatistic,
                          bool unsafeTrainingMode,
                          int iterationsToPause = -1)
        {
            Train(trainingConfiguration, printLearnStatistic, iterationsToPause);
        }

        /// <summary>
        /// Training FeedForward - NeuralNetwork. The priority of the process is not changed.
        /// The training blocks the calling thread: to keep it free, call it in Task.Run;
        /// to stop it, set TrainingConfiguration.CancellationToken; the progress - TrainingConfiguration.Progress
        /// </summary>
        /// <param name="trainingConfiguration"></param>
        /// <param name="printLearnStatistic"></param>
        /// <param name="iterationsToPause">Iterations between pauses for testing and printing the progress (positive),
        /// -1 - without pauses. Pauses do not change the result of training</param>
        /// <exception cref="ArgumentNullException">trainingConfiguration is null</exception>
        /// <exception cref="ArgumentOutOfRangeException">StartIteration is negative, EndIteration is not greater than StartIteration
        /// or iterationsToPause is neither positive nor -1</exception>
        /// <exception cref="OperationCanceledException">TrainingConfiguration.CancellationToken is canceled: the network
        /// and memory.txt stay after the last finished part (iterationsToPause)</exception>
        public void Train(TrainingConfiguration trainingConfiguration,
                          bool printLearnStatistic = false,
                          int iterationsToPause = -1)
        {
            // Before, iterationsToPause <= 0 (except -1) or EndIteration == StartIteration hung the training
            // (the list of parts grew until OutOfMemoryException):
            TrainingSchedule.Validate(trainingConfiguration, iterationsToPause);

            // Check for unexistent network:
            if (_networkTeacher == null)
            {
                Logger.LogError(ErrorType.OperationWithNonexistentNetwork, "Training failed!");
                return;
            }

            // The network's memory folder is the one passed to CreateNetwork. Before, BProp saved memory
            // to TrainingConfiguration.MemoryFolder while the network was reloaded from the other folder:
            if (trainingConfiguration.IsMemoryFolderSet &&
                !_networkTeacher.MemoryLocation.IsSameFolder(trainingConfiguration.MemoryFolder))
            {
                Logger.LogWarning(WarningType.TrainingMemoryFolderIgnored,
                    $"TrainingConfiguration.MemoryFolder: \"{trainingConfiguration.MemoryFolder}\", network's memory folder: \"{_networkTeacher.MemoryLocation.FolderPath}\".");
            }

            // Trainings of this instance run one after another: the memory check of a second training
            // must not read the memory file while the first one writes it:
            lock (_trainingSync)
            {
                // The datasets are read once: the same rows are checked and then trained on
                // (before, the files were read and split three times by the checks and once more by the training):
                if (!_networkTeacher.CheckMemory() ||
                    !FileManager.TryLoadTrainingDatasets(trainingConfiguration, out var inputSets, out var outputSets) ||
                    !_networkTeacher.CheckDatasets(trainingConfiguration, _networkStructure, inputSets, outputSets))
                {
                    Logger.Problem("Training failed!");
                    return;
                }

                _networkTeacher.TrainNet(trainingConfiguration, iterationsToPause, printLearnStatistic, inputSets, outputSets);
            }
        }

        /// <summary>
        /// Handling vector data
        /// </summary>
        /// <param name="data"></param>
        /// <returns>Vector-classes; null - an error, it is logged (a wrong length of the input - as NonEqualsInputLengths)</returns>
        public double[] Handle(double[] data)
        {
            if (_networkTeacher == null)
            {
                Logger.LogError(ErrorType.OperationWithNonexistentNetwork, "Handling failed!");
                return null;
            }

            try
            {
                return _networkTeacher.Handle(data);
            }
            catch (Exception ex)
            {
                // Before, null without a log:
                Logger.LogError(ErrorType.UnknownError, ex, "Handling failed!");
                return null;
            }
        }

        /// <summary>
        /// Calculating and printing learning statistic on all rows of the datasets from the training configuration
        /// </summary>
        /// <param name="trainingConfig"></param>
        public void CalculateStatistic(TrainingConfiguration trainingConfig)
        {
            if (_networkTeacher == null)
            {
                Logger.LogError(ErrorType.OperationWithNonexistentNetwork, "Calculate statistic failed!");
                return;
            }

            _networkTeacher.CalculateStatistic(trainingConfig);
        }

        /// <summary>
        /// Checking datasets vector similarity: the report "report_dataset_{ticks}.zip" is created in the current folder
        /// </summary>
        /// <param name="inputDatasetFilename">Input dataset file</param>
        public void CheckDatasetsVectorsSimilarity(string inputDatasetFilename)
        {
            CheckDatasetsVectorsSimilarity(inputDatasetFilename, null);
        }

        /// <summary>
        /// Checking datasets vector similarity: the report "report_dataset_{ticks}.zip" is created in the folder
        /// </summary>
        /// <param name="inputDatasetFilename">Input dataset file</param>
        /// <param name="reportFolder">Folder of the report (created if missing); null - the current folder</param>
        public void CheckDatasetsVectorsSimilarity(string inputDatasetFilename, string reportFolder)
        {
            if (_networkTeacher == null)
            {
                Logger.LogError(ErrorType.OperationWithNonexistentNetwork, "Checking datasets vectors similarity failed!");
                return;
            }

            _networkTeacher.CheckDatasetsVectorsSimilarity(inputDatasetFilename, reportFolder);
        }

        /// <summary>
        /// Checking datasets vector similarity: the report "report_dataset_{ticks}.zip" is created in the current folder
        /// </summary>
        /// <param name="trainConfig"></param>
        public void CheckDatasetsVectorsSimilarity(TrainingConfiguration trainConfig)
        {
            CheckDatasetsVectorsSimilarity(trainConfig, null);
        }

        /// <summary>
        /// Checking datasets vector similarity: the report "report_dataset_{ticks}.zip" is created in the folder
        /// </summary>
        /// <param name="trainConfig"></param>
        /// <param name="reportFolder">Folder of the report (created if missing); null - the current folder</param>
        public void CheckDatasetsVectorsSimilarity(TrainingConfiguration trainConfig, string reportFolder)
        {
            if (_networkTeacher == null)
            {
                // Before, "Calculate statistic failed!":
                Logger.LogError(ErrorType.OperationWithNonexistentNetwork, "Checking datasets vectors similarity failed!");
                return;
            }

            _networkTeacher.CheckDatasetsVectorsSimilarity(trainConfig, reportFolder);
        }

        /// <summary>
        /// Backuping network's memory to the local folder "{memoryFolder}/.memory_backups"
        /// </summary>
        /// <param name="memoryFolder"></param>
        /// <returns>State of operation success</returns>
        public bool BackupMemory(string memoryFolder)
        {
            return Backup(memoryFolder, null, Guid.Empty, null);
        }

        /// <summary>
        /// Backuping network's memory to db OR/AND local folder.
        /// The user id of the database rows is parsed from memoryFolder ("Users/{userId}/Memory"), otherwise Guid.Empty
        /// </summary>
        /// <param name="memoryFolder"></param>
        /// <param name="dbConfig"></param>
        /// <param name="networkStructureInfo"></param>
        /// <returns>State of operation success</returns>
        [Obsolete("The user id of the database rows is parsed from the memory folder (\"Users/{userId}/Memory\"): a hidden convention, other paths save Guid.Empty. Use BackupMemory(memoryFolder) for a local backup or BackupMemory(memoryFolder, dbConfig, userId, networkStructureInfo). Will be removed in 2.0, see docs/MIGRATION.md in https://github.com/Turchak411/NN.Eva")]
        public bool BackupMemory(string memoryFolder, DatabaseConfig dbConfig = null, string networkStructureInfo = "no information")
        {
            return Backup(memoryFolder, dbConfig, MemoryLocation.ParseUserId(memoryFolder), networkStructureInfo);
        }

        /// <summary>
        /// Backuping network's memory to the local folder "{memoryFolder}/.memory_backups" and to the database
        /// in one transaction (see docs/database/schema.sql)
        /// </summary>
        /// <param name="memoryFolder"></param>
        /// <param name="dbConfig"></param>
        /// <param name="userId">User id of the database rows</param>
        /// <param name="networkStructureInfo">Text of the column "networkStructure"</param>
        /// <returns>State of operation success: false if the memory is invalid or saving to the database failed</returns>
        /// <exception cref="ArgumentNullException">dbConfig is null (for a local backup use BackupMemory(memoryFolder))</exception>
        public bool BackupMemory(string memoryFolder, DatabaseConfig dbConfig, Guid userId, string networkStructureInfo = "no information")
        {
            if (dbConfig == null)
            {
                throw new ArgumentNullException(nameof(dbConfig), "For a local backup use BackupMemory(memoryFolder).");
            }

            return Backup(memoryFolder, dbConfig, userId, networkStructureInfo);
        }

        private bool Backup(string memoryFolder, DatabaseConfig dbConfig, Guid userId, string networkStructureInfo)
        {
            return FacadeCall.TryRun(_networkTeacher, ErrorType.MemoryBackupError, "Database memory backuping failed!", () =>
            {
                if (!_networkTeacher.CheckMemory(memoryFolder))
                {
                    return false;
                }

                _networkTeacher.BackupMemory(memoryFolder, ".memory_backups", dbConfig, userId, networkStructureInfo);

                return true;
            });
        }

        /// <summary>
        /// Deleting the last database backup made by BackupMemory
        /// </summary>
        /// <param name="dbConfig"></param>
        /// <returns>State of operation success: false if there is no backup to delete or deleting failed</returns>
        public bool DBMemoryAbort(DatabaseConfig dbConfig)
        {
            return FacadeCall.TryRun(_networkTeacher, ErrorType.DBDeleteError, "Database memory aborting failed!", () =>
            {
                _networkTeacher.DBMemoryAbort(dbConfig);
                return true;
            });
        }

        /// <summary>
        /// Loading network's memory from database
        /// </summary>
        /// <param name="dbConfig"></param>
        /// <param name="networkID"></param>
        /// <param name="destinationMemoryFilePath">Memory-file to create or overwrite</param>
        /// <returns>State of operation success: false if the network is not found, its data is inconsistent or loading failed</returns>
        public bool DBMemoryLoad(DatabaseConfig dbConfig, Guid networkID, string destinationMemoryFilePath)
        {
            return FacadeCall.TryRun(_networkTeacher, ErrorType.DBMemoryLoadError, "Database memory loading failed!", () =>
            {
                _networkTeacher.DBMemoryLoad(dbConfig, networkID, destinationMemoryFilePath);
                return true;
            });
        }
    }
}
