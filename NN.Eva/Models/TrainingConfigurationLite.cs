
namespace NN.Eva.Models
{
    public class TrainingConfigurationLite
    {
        /// <summary>
        /// Start iteration
        /// </summary>
        public int StartIteration { get; set; } = 0;

        /// <summary>
        /// End iteration
        /// </summary>
        public int EndIteration { get; set; }

        /// <summary>
        /// Memory folder. Default - "Memory" (also when null, empty or whitespace is set).
        /// ServiceEvaRL.CreateAgent: folder of the agent's memory.
        /// ServiceEvaNN.Train: not used, the network's memory folder is the one passed to CreateNetwork
        /// (a different folder set here is reported by a warning)
        /// </summary>
        public string MemoryFolder
        {
            get
            {
                return memoryFolder ?? Services.MemoryLocation.DefaultFolderPath;
            }
            set
            {
                memoryFolder = string.IsNullOrWhiteSpace(value) ? null : value;
            }
        }

        private string memoryFolder;

        /// <summary>
        /// Whether the memory folder is set by the user (not the default one)
        /// </summary>
        internal bool IsMemoryFolderSet => memoryFolder != null;
    }
}
