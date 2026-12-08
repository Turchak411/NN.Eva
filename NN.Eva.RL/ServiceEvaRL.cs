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
        private RLManager _RLManager = null;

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

            if (FileManager.CheckMemoryIntegrity(networkStructure, trainingConfiguration.MemoryFolder))
            {
                try
                {
                    _RLManager = new RLManager(networkStructure, configModel, trainingConfiguration, new MemoryLocation(trainingConfiguration.MemoryFolder));
                }
                catch
                {
                    return false;
                }

                return true;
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

            if (FileManager.CheckMemoryIntegrity(networkStructure, memoryFolder))
            {
                try
                {
                    _RLManager = new RLManager(networkStructure, configModel, new MemoryLocation(memoryFolder));
                }
                catch
                {
                    return false;
                }

                return true;
            }
            else
            {
                return false;
            }
        }

        /// <summary>
        /// Handling data by Agent
        /// </summary>
        /// <param name="environmentInteractionModel">Environment interaction model</param>
        /// <returns>Vector-classes</returns>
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
            catch
            {
                return null;
            }
        }

        /// <summary>
        /// Training tick for RL-Agent
        /// </summary>
        /// <param name="workingModel"></param>
        /// <param name="processPriorityClass"></param>
        public double[] TrainingTick(RLWorkingModel workingModel,
                                     ProcessPriorityClass processPriorityClass = ProcessPriorityClass.Normal)
        {
            // Check for unexistent network:
            if (_RLManager == null)
            {
                Logger.LogError(ErrorType.OperationWithNonexistentNetwork, "Training tick failed!");
                throw new Exception("Training tick failed!");
            }

            // Set the process priority class:
            Process thisProc = Process.GetCurrentProcess();
            thisProc.PriorityClass = processPriorityClass;

            // A tick prints nothing if everything is right (before, the start of the memory check, its result
            // and the time of the tick were printed on every tick):
            if (_RLManager.CheckMemory(false))
            {
                double[] agentResult;

                try
                {
                    agentResult = _RLManager.UseAgent(workingModel, true);
                }
                catch(Exception ex)
                {
                    throw ex;
                }

                return agentResult;
            }
            else
            {
                Console.WriteLine("Training tick failed!");
                throw new Exception("Training tick failed!");
            }
        }

        /// <summary>
        /// Backuping Agent's memory to db OR/AND local folder
        /// </summary>
        /// <param name="memoryFolder"></param>
        /// <param name="dbConfig"></param>
        /// <param name="networkStructureInfo"></param>
        /// <returns>State of operation success</returns>
        public bool BackupMemory(string memoryFolder, DatabaseConfig dbConfig = null, string networkStructureInfo = "no information")
        {
            if (_RLManager == null)
            {
                Logger.LogError(ErrorType.OperationWithNonexistentNetwork, "Database memory backuping failed!");
                return false;
            }

            try
            {
                if (_RLManager.CheckMemory())
                {
                    _RLManager.BackupMemory(memoryFolder, ".memory_backups", dbConfig, networkStructureInfo);
                }
                else
                {
                    return false;
                }

                return true;
            }
            catch
            {
                return false;
            }
        }

        /// <summary>
        /// Deleting the last database backup of agent's memory made by BackupMemory
        /// </summary>
        /// <param name="dbConfig"></param>
        /// <returns>State of operation success: false if there is no backup to delete or deleting failed</returns>
        public bool DBMemoryAbort(DatabaseConfig dbConfig)
        {
            if (_RLManager == null)
            {
                Logger.LogError(ErrorType.OperationWithNonexistentNetwork, "Database memory aborting failed!");
                return false;
            }

            try
            {
                _RLManager.DBMemoryAbort(dbConfig);

                return true;
            }
            catch
            {
                return false;
            }
        }

        /// <summary>
        /// Loading agent's memory from database
        /// </summary>
        /// <param name="dbConfig"></param>
        /// <param name="networkID"></param>
        /// <param name="destinationMemoryFilePath">Memory-file to create or overwrite</param>
        /// <returns>State of operation success: false if the network is not found, its data is inconsistent or loading failed</returns>
        public bool DBMemoryLoad(DatabaseConfig dbConfig, Guid networkID, string destinationMemoryFilePath)
        {
            if (_RLManager == null)
            {
                Logger.LogError(ErrorType.OperationWithNonexistentNetwork, "Database memory loading failed!");
                return false;
            }

            try
            {
                _RLManager.DBMemoryLoad(dbConfig, networkID, destinationMemoryFilePath);

                return true;
            }
            catch
            {
                return false;
            }
        }
    }
}
