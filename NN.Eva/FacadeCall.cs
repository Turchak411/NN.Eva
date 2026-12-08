using System;
using NN.Eva.Models;
using NN.Eva.Services;

namespace NN.Eva
{
    /// <summary>
    /// Common frame of the facade methods that report the result by a bool (ServiceEvaNN and ServiceEvaRL):
    /// no network - the error is logged; an exception of the operation - false, and the exception is logged once,
    /// with its stack (the operation may have logged it with a more exact type).
    /// Before, every method of both facades repeated this frame, and an exception not logged by the operation
    /// (a local backup that could not be written, no database backup to abort) gave false without any log
    /// </summary>
    internal static class FacadeCall
    {
        /// <param name="owner">Object of the network (NetworksTeacher, RLManager); null - the network is not created</param>
        /// <param name="errorType">Type of the error logged for an exception of the operation</param>
        /// <param name="failureText">Text of the error logged when there is no network or the operation throws</param>
        /// <param name="operation">Result of the operation</param>
        public static bool TryRun(object owner, ErrorType errorType, string failureText, Func<bool> operation)
        {
            if (owner == null)
            {
                Logger.LogError(ErrorType.OperationWithNonexistentNetwork, failureText);
                return false;
            }

            try
            {
                return operation();
            }
            catch (Exception ex)
            {
                if (!Logger.IsLogged(ex))
                {
                    Logger.LogError(errorType, ex, failureText);
                }

                return false;
            }
        }
    }
}
