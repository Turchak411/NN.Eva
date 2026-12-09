using System;

namespace NN.Eva.Models
{
    public enum WarningType
    {
        /// <summary>
        /// No longer logged: the "unsafe training mode" is removed, the lengths of the input vectors are always checked
        /// </summary>
        [Obsolete("No longer logged: the \"unsafe training mode\" is removed. Will be removed in 2.0, see docs/MIGRATION.md in https://github.com/Turchak411/NN.Eva")]
        UsingUnsafeTrainingMode,
        TrainingMemoryFolderIgnored,

        /// <summary>
        /// The priority class passed to an obsolete overload could not be set or restored (for example, raising it on Linux without rights)
        /// </summary>
        ProcessPriorityNotChanged
    }
}
