using System;
using System.ComponentModel;
using System.Diagnostics;
using NN.Eva.Models;

namespace NN.Eva.Services
{
    /// <summary>
    /// Priority class of the process for the time of one call of the obsolete overloads with processPriorityClass.
    /// Before, the priority of the whole host process was set and never restored (RL - on every tick),
    /// a raise without rights on Linux threw Win32Exception, and the Process object was not disposed.
    /// Now the priority is changed only if it differs, restored by Dispose, and a failure is a warning, not an error.
    /// The priority is the responsibility of the application: the overloads without processPriorityClass do not touch it
    /// </summary>
    internal sealed class ProcessPriorityScope : IDisposable
    {
        private readonly ProcessPriorityClass? _previousPriority;

        public ProcessPriorityScope(ProcessPriorityClass priority)
        {
            try
            {
                using (Process process = Process.GetCurrentProcess())
                {
                    ProcessPriorityClass current = process.PriorityClass;

                    if (current != priority)
                    {
                        process.PriorityClass = priority;
                        _previousPriority = current;
                    }
                }
            }
            catch (Exception ex) when (IsPriorityError(ex))
            {
                Logger.LogWarning(WarningType.ProcessPriorityNotChanged, $"{priority}: {ex.Message}");
            }
        }

        /// <summary>
        /// Whether the priority was changed (and will be restored)
        /// </summary>
        public bool IsChanged => _previousPriority != null;

        public void Dispose()
        {
            if (_previousPriority == null)
            {
                return;
            }

            try
            {
                using (Process process = Process.GetCurrentProcess())
                {
                    process.PriorityClass = _previousPriority.Value;
                }
            }
            catch (Exception ex) when (IsPriorityError(ex))
            {
                // On Linux the priority lowered by the call can't be raised back without rights:
                Logger.LogWarning(WarningType.ProcessPriorityNotChanged, $"restoring {_previousPriority.Value}: {ex.Message}");
            }
        }

        private static bool IsPriorityError(Exception ex)
        {
            return ex is Win32Exception || ex is PlatformNotSupportedException || ex is InvalidOperationException ||
                   ex is NotSupportedException || ex is UnauthorizedAccessException;
        }
    }
}
