using System;
using System.IO;
using NN.Eva.Core.Database;
using NN.Eva.Models;
using NN.Eva.Models.Database;
using NN.Eva.Services;

namespace NN.Eva.Core
{
    /// <summary>
    /// The current network of a ServiceEvaNN or a ServiceEvaRL agent and the operations with its memory:
    /// loading, checking, backups and the database. Before, NetworksTeacher and RLManager had their own copies of all of them
    /// (and RLManager.DBMemoryLoad did not reload the network)
    /// </summary>
    internal sealed class NetworkMemoryKeeper
    {
        /// <summary>
        /// Volatile: a network replaced after a part of the training is visible to other threads at once
        /// </summary>
        private volatile NeuralNetwork _network;

        private readonly MemoryChecker _memoryChecker = new MemoryChecker();

        /// <summary>
        /// Id of the network saved by the last database backup (the network object
        /// and its Id are recreated after training, so the Id has to be remembered)
        /// </summary>
        private Guid? _lastDBBackupNetworkId;

        public NetworkMemoryKeeper(NetworkStructure networkStructure, MemoryLocation memoryLocation)
        {
            NetworkStructure = networkStructure;
            MemoryLocation = memoryLocation;
        }

        public NetworkStructure NetworkStructure { get; }

        /// <summary>
        /// Memory folder of the network: its memory is loaded from and saved there
        /// </summary>
        public MemoryLocation MemoryLocation { get; }

        /// <summary>
        /// The current network; null - its memory could not be loaded
        /// </summary>
        public NeuralNetwork Network
        {
            get { return _network; }
            set { _network = value; }
        }

        /// <summary>
        /// Loading the network when it is created: the clear memory must match the structure.
        /// A failure is logged, Network stays null
        /// </summary>
        public void LoadInitialNetwork()
        {
            if (!_memoryChecker.IsValid(MemoryLocation.ClearMemoryFilePath, NetworkStructure))
            {
                Logger.LogError(ErrorType.MemoryInitializeError);
                return;
            }

            try
            {
                _network = LoadNetwork();
            }
            catch (Exception ex)
            {
                Logger.LogError(ErrorType.MemoryInitializeError, ex);
            }
        }

        /// <summary>
        /// Loading the network from memory.txt of its memory folder
        /// (the file is created from the clear memory if it does not exist yet)
        /// </summary>
        public NeuralNetwork LoadNetwork()
        {
            return new NeuralNetwork(FileManager.ReadNetworkMemory(MemoryLocation, MemoryLocation.NetworkMemoryFileName), NetworkStructure);
        }

        #region Memory checking

        /// <summary>
        /// Checking the memory file against the structure. A problem is always printed;
        /// the start of the check and a valid result - only if printValidResult
        /// </summary>
        /// <param name="memoryFolder">Folder with memory.txt to check; null - the network's memory folder</param>
        public bool CheckMemory(string memoryFolder, bool printValidResult)
        {
            if (printValidResult)
            {
                Console.WriteLine("Start memory cheсking...");
            }

            string memoryFilePath = memoryFolder == null
                ? MemoryLocation.NetworkMemoryFilePath
                : Path.Combine(memoryFolder, MemoryLocation.NetworkMemoryFileName);

            string memoryProblem = _memoryChecker.FindMemoryProblem(memoryFilePath, NetworkStructure);

            if (memoryProblem == null)
            {
                if (printValidResult)
                {
                    Console.ForegroundColor = ConsoleColor.Green;
                    Console.WriteLine("memory.txt is valid.");
                }
            }
            else
            {
                Console.ForegroundColor = ConsoleColor.Red;
                Console.WriteLine("memory.txt - is invalid!");
                Console.WriteLine(memoryProblem);
            }

            Console.ForegroundColor = ConsoleColor.Gray;

            return memoryProblem == null;
        }

        #endregion

        #region Backups and database

        /// <summary>
        /// Saving the network's memory to "{memoryFolder}/{backupsDirectoryName}/{date}_{ticks}_{iterations}/memory.txt"
        /// and, if dbConfig is set, to the database
        /// </summary>
        /// <param name="iterations">Iterations of the training: the name of the backup folder and the column of the database</param>
        /// <exception cref="MySql.Data.MySqlClient.MySqlException">Saving to the database failed: nothing is saved there, the local backup is kept</exception>
        public void BackupMemory(string memoryFolder, string backupsDirectoryName, DatabaseConfig dbConfig, Guid userId,
                                 string networkStructureInfo, int iterations)
        {
            // One network for the file and the database (a training in another thread can replace it):
            NeuralNetwork network = _network;

            DateTime now = DateTime.Now;
            string backupFolderPath = Path.Combine(memoryFolder, backupsDirectoryName,
                                                   $"{now.Day}_{now.Month}_{now.Year}_{now.Ticks}_{iterations}");

            // Creates the backups folder too:
            Directory.CreateDirectory(backupFolderPath);

            network.SaveMemory(Path.Combine(backupFolderPath, MemoryLocation.NetworkMemoryFileName), NetworkStructure);

            if (dbConfig != null)
            {
                Console.WriteLine("Backuping memory to database...");

                SaveMemoryToDB(network, dbConfig, networkStructureInfo, userId, iterations);
            }

            Console.WriteLine("Memory backuped!");
        }

        private void SaveMemoryToDB(NeuralNetwork network, DatabaseConfig dbConfig, string networkStructureInfo, Guid userId, int iterations)
        {
            try
            {
                // One transaction: the whole network is saved, or nothing (before, a failure left a part of it):
                network.SaveMemoryToDB(iterations, networkStructureInfo, userId, new DBInserter(dbConfig));

                // Remembered only when saved, so DBMemoryAbort deletes the last saved backup:
                _lastDBBackupNetworkId = network.Id;

                Console.WriteLine("Networks memory backuped to database successfully!");
            }
            catch (Exception ex)
            {
                Logger.LogError(ErrorType.DBInsertError, "Save memory to database error!\n" + ex);
                Console.WriteLine($" {DateTime.Now} Save memory to database error!\n {ex}");

                // Before, the error was only logged, and BackupMemory of the facades returned true:
                throw;
            }
        }

        /// <summary>
        /// Deleting the last database backup of the network
        /// </summary>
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
                Console.WriteLine($" {DateTime.Now} DB Memory backup aborting error!\n {ex}");
                throw;
            }
        }

        /// <summary>
        /// Loading network's memory from the database to the file. If the file is the network's own memory file,
        /// the network is reloaded from it: Handle and the next training use the loaded memory
        /// (before, RLManager did not reload it, so the agent kept the previous network and overwrote the file)
        /// </summary>
        public void DBMemoryLoad(DatabaseConfig dbConfig, Guid networkID, string destinationMemoryFilePath)
        {
            try
            {
                new DBSelector(dbConfig).LoadMemoryToFile(networkID, destinationMemoryFilePath);

                if (MemoryLocation.IsNetworkMemoryFile(destinationMemoryFilePath))
                {
                    // InvalidDataException if the loaded memory does not match the structure (the previous network is kept):
                    _network = LoadNetwork();
                }
            }
            catch (Exception ex)
            {
                Logger.LogError(ErrorType.DBMemoryLoadError, "DB Memory loading error!\n" + ex);
                Console.WriteLine($" {DateTime.Now} DB Memory loading error!\n {ex}");
                throw;
            }
        }

        #endregion
    }
}
