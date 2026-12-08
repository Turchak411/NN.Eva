using System;
using System.Diagnostics;
using NN.Eva.Core;
using NN.Eva.Models;
using NN.Eva.Services;
using NN.Eva.RL.Services;
using NN.Eva.Models.RL;
using NN.Eva.Models.Database;

namespace NN.Eva.RL
{
    /// <summary>
    /// Facade of a reinforcement learning agent.
    /// Thread safety: not thread-safe - UseAgent and TrainingTick change the agent's history and re-train its network,
    /// so call the methods of one instance from one thread at a time. Different instances with different memory folders are independent
    /// </summary>
    public class ServiceEvaRL
    {
        // RLManager is obsolete only as a public type (it will be internal in 2.0); the facade keeps using it:
#pragma warning disable CS0618
        private RLManager _RLManager = null;
#pragma warning restore CS0618

        private NetworkStructure _networkStructure = null;

        /// <summary>
        /// Create RL-Agent for training
        /// </summary>
        /// <param name="trainingConfiguration">*Only BProp available to agent retraining</param>
        /// <param name="networkStructure">Network's structure</param>
        /// <returns>Returns success result of Agent creating</returns>
        /// <exception cref="ArgumentNullException">trainingConfiguration is null</exception>
        /// <exception cref="ArgumentOutOfRangeException">StartIteration is negative or EndIteration is not greater than StartIteration
        /// (before, EndIteration == StartIteration hung the first re-training)</exception>
        public bool CreateAgent(RLConfigModelTraining configModel,
                                NetworkStructure networkStructure,
                                TrainingConfigurationLite trainingConfiguration)
        {
            TrainingSchedule.Validate(trainingConfiguration, TrainingSchedule.WithoutPauses);

            _networkStructure = networkStructure;

            if (FileManager.PrepareMemory(trainingConfiguration.MemoryFolder, networkStructure))
            {
#pragma warning disable CS0618 // See the field
                return TrySetAgent(() => new RLManager(networkStructure, configModel, trainingConfiguration, new MemoryLocation(trainingConfiguration.MemoryFolder)));
#pragma warning restore CS0618
            }
            else
            {
                return false;
            }
        }

        /// <summary>
        /// Create RL-Agent
        /// </summary>
        /// <param name="configModel">*</param>
        /// <param name="networkStructure">Network's structure</param>
        /// <param name="memoryFolder">Folder with Network's memory</param>
        /// <returns>Returns success result of Agent creating</returns>
        public bool CreateAgent(RLConfigModel configModel,
                                NetworkStructure networkStructure,
                                string memoryFolder)
        {
            _networkStructure = networkStructure;

            if (FileManager.PrepareMemory(memoryFolder, networkStructure))
            {
#pragma warning disable CS0618 // See the field
                return TrySetAgent(() => new RLManager(networkStructure, configModel, new MemoryLocation(memoryFolder)));
#pragma warning restore CS0618
            }
            else
            {
                return false;
            }
        }

#pragma warning disable CS0618 // See the field
        /// <summary>
        /// The created agent replaces the previous one only if its memory is loaded. Before, an agent whose memory
        /// could not be loaded was kept, CreateAgent returned true, and UseAgent returned zero Q-values;
        /// an exception of the creation was not logged
        /// </summary>
        private bool TrySetAgent(Func<RLManager> createAgent)
        {
            RLManager agent;

            try
            {
                agent = createAgent();
            }
            catch (Exception ex)
            {
                Logger.LogError(ErrorType.MemoryInitializeError, ex);
                return false;
            }

            // The reason is logged by the agent:
            if (!agent.IsNetworkLoaded)
            {
                return false;
            }

            _RLManager = agent;
            return true;
        }
#pragma warning restore CS0618

        /// <summary>
        /// Handling data by Agent
        /// </summary>
        /// <param name="environmentInteractionModel">Environment interaction model</param>
        /// <returns>Q-values of the actions; null - an error (it is logged with the whole exception:
        /// before, the agent returned zero Q-values instead, and the reason was not logged)</returns>
        public double[] UseAgent(RLWorkingModel environmentInteractionModel)
        {
            if (_RLManager == null)
            {
                Logger.LogError(ErrorType.OperationWithNonexistentNetwork, "Agent using failed! Please, create the Agent first!");
                return null;
            }

            try
            {
                return _RLManager.UseAgent(environmentInteractionModel);
            }
            catch (Exception ex)
            {
                // Logged by the agent, also an exception it did not expect:
                if (!Logger.IsLogged(ex))
                {
                    Logger.LogError(ErrorType.UnknownError, ex, "Agent using failed!");
                }

                return null;
            }
        }

        /// <summary>
        /// Training tick for RL-Agent
        /// </summary>
        /// <param name="workingModel"></param>
        /// <param name="processPriorityClass">Priority class of the process for the time of the tick;
        /// the previous one is restored after it. A failure to change it is a warning</param>
        [Obsolete("The priority of the process is the responsibility of the application: set Process.PriorityClass yourself if you need it " +
                  "and use TrainingTick(workingModel). Will be removed in 2.0, see docs/MIGRATION.md in https://github.com/Turchak411/NN.Eva")]
        public double[] TrainingTick(RLWorkingModel workingModel,
                                     ProcessPriorityClass processPriorityClass)
        {
            // Before, the priority of the whole process was set on every tick and never restored
            // (Normal by default, so a priority set by the application was reset):
            using (new ProcessPriorityScope(processPriorityClass))
            {
                return TrainingTick(workingModel);
            }
        }

        /// <summary>
        /// Training tick for RL-Agent. The priority of the process is not changed.
        /// The algorithm of the agent (a re-training on the signal of a failure, not Q-learning) is described in docs/RL.md
        /// </summary>
        /// <param name="workingModel"></param>
        /// <returns>Q-values of the actions (the action chosen ε-greedy has the greatest value);
        /// null - the environment is the failure one, and the agent is re-trained (a failed re-training is logged,
        /// the network and its memory are not changed)</returns>
        /// <exception cref="InvalidOperationException">The agent is not created
        /// or it is created without a training configuration (before, Exception)</exception>
        /// <exception cref="ArgumentException">The length of the environment does not match the network
        /// (before, zero Q-values were returned)</exception>
        public double[] TrainingTick(RLWorkingModel workingModel)
        {
            // Check for unexistent network:
            if (_RLManager == null)
            {
                Logger.LogError(ErrorType.OperationWithNonexistentNetwork, "Training tick failed!");
                throw new InvalidOperationException("Training tick failed: the agent is not created.");
            }

            // The memory file is not read on every tick: the agent uses its network in memory, which is checked when it is
            // loaded (CreateAgent, DBMemoryLoad), and the file is written only by the agent. Before, every tick parsed and
            // checked the whole memory file (and printed the result and the time of the tick).
            // An error is logged by the agent and thrown with its stack (before, catch (Exception ex) { throw ex; } lost it,
            // and most errors were not thrown at all: the agent returned zero Q-values):
            return _RLManager.UseAgent(workingModel, true);
        }

        /// <summary>
        /// Backuping Agent's memory to the local folder "{memoryFolder}/.memory_backups"
        /// </summary>
        /// <param name="memoryFolder"></param>
        /// <returns>State of operation success</returns>
        public bool BackupMemory(string memoryFolder)
        {
            return Backup(memoryFolder, null, Guid.Empty, null);
        }

        /// <summary>
        /// Backuping Agent's memory to db OR/AND local folder.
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
        /// Backuping Agent's memory to the local folder "{memoryFolder}/.memory_backups" and to the database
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
            return FacadeCall.TryRun(_RLManager, ErrorType.MemoryBackupError, "Database memory backuping failed!", () =>
            {
                if (!_RLManager.CheckMemory())
                {
                    return false;
                }

                _RLManager.BackupMemory(memoryFolder, ".memory_backups", dbConfig, userId, networkStructureInfo);

                return true;
            });
        }

        /// <summary>
        /// Deleting the last database backup of agent's memory made by BackupMemory
        /// </summary>
        /// <param name="dbConfig"></param>
        /// <returns>State of operation success: false if there is no backup to delete or deleting failed</returns>
        public bool DBMemoryAbort(DatabaseConfig dbConfig)
        {
            return FacadeCall.TryRun(_RLManager, ErrorType.DBDeleteError, "Database memory aborting failed!", () =>
            {
                _RLManager.DBMemoryAbort(dbConfig);
                return true;
            });
        }

        /// <summary>
        /// Loading agent's memory from database
        /// </summary>
        /// <param name="dbConfig"></param>
        /// <param name="networkID"></param>
        /// <param name="destinationMemoryFilePath">Memory-file to create or overwrite. If it is the agent's own memory file,
        /// the agent's network is reloaded from it (before, the agent kept the previous network)</param>
        /// <returns>State of operation success: false if the network is not found, its data is inconsistent or loading failed</returns>
        public bool DBMemoryLoad(DatabaseConfig dbConfig, Guid networkID, string destinationMemoryFilePath)
        {
            return FacadeCall.TryRun(_RLManager, ErrorType.DBMemoryLoadError, "Database memory loading failed!", () =>
            {
                _RLManager.DBMemoryLoad(dbConfig, networkID, destinationMemoryFilePath);
                return true;
            });
        }
    }
}
