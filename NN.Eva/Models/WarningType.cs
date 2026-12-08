
namespace NN.Eva.Models
{
    public enum WarningType
    {
        UsingUnsafeTrainingMode,
        TrainingMemoryFolderIgnored,

        /// <summary>
        /// The priority class passed to an obsolete overload could not be set or restored (for example, raising it on Linux without rights)
        /// </summary>
        ProcessPriorityNotChanged
    }
}
