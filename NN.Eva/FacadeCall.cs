using System;
using NN.Eva.Models;
using NN.Eva.Services;

namespace NN.Eva
{
    /// <summary>
    /// Common frame of the facade methods that report the result by a bool (ServiceEvaNN and ServiceEvaRL):
    /// no network - the error is logged; an exception of the operation - false (the operation has logged it).
    /// Before, every method of both facades repeated this frame
    /// </summary>
    internal static class FacadeCall
    {
        /// <param name="owner">Object of the network (NetworksTeacher, RLManager); null - the network is not created</param>
        /// <param name="failureText">Text of the error logged when there is no network</param>
        /// <param name="operation">Result of the operation</param>
        public static bool TryRun(object owner, string failureText, Func<bool> operation)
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
            catch
            {
                return false;
            }
        }
    }
}
