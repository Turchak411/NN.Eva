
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
        /// Memory folder.
        /// ServiceEvaRL.CreateAgent: folder of the agent's memory.
        /// ServiceEvaNN.Train: not used, the network's memory folder is the one passed to CreateNetwork
        /// (a different folder here is reported by a warning)
        /// </summary>
        public string MemoryFolder { get; set; }
    }
}
