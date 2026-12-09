using System;

namespace NN.Eva.Models
{
    public enum ErrorType
    {
        UnknownError,
        /// <summary>
        /// No longer logged: a missing clear memory is generated, a missing memory.txt is created from it
        /// </summary>
        [Obsolete("No longer logged by the library. Will be removed in 2.0, see docs/MIGRATION.md in https://github.com/Turchak411/NN.Eva")]
        MemoryMissing,
        MemoryInitializeError,
        MemoryGenerateError,
        SetMissing,
        TrainError,
        /// <summary>
        /// Never logged: a wrong input of Handle is logged as NonEqualsInputLengths
        /// </summary>
        [Obsolete("Never logged by the library. Will be removed in 2.0, see docs/MIGRATION.md in https://github.com/Turchak411/NN.Eva")]
        HandleError,
        DBConnectionError,
        DBInsertError,
        DBDeleteError,
        DBMemoryLoadError,
        NonEqualsInputLengths,
        OperationWithNonexistentNetwork,
        NoTrainingConfiguration,
        MemoryFolderNotSet,
        /// <summary>
        /// Saving the local backup of the memory failed (before, the facade returned false without a log)
        /// </summary>
        MemoryBackupError,
        /// <summary>
        /// Creating the similarity report failed (before, only ex.Message was printed to the console)
        /// </summary>
        ReportError
    }
}
