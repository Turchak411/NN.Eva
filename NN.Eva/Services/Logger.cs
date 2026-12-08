using NN.Eva.Models;
using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Runtime.InteropServices;
using System.Text;
using Microsoft.Extensions.Logging;

namespace NN.Eva.Services
{
    /// <summary>
    /// Messages of the library: errors, warnings and the information about training and checks.
    /// By default they go to the console, and errors, warnings and training results also to files in ".logs"
    /// of the current folder (as before). Set Target to receive them in the logger of the application instead
    /// </summary>
    public static class Logger
    {
        private static string TrainLogsDirectoryName { get; set; } = Path.Combine(".logs", "trainingLogs");

        private static string ErrorLogsDirectoryName { get; set; } = Path.Combine(".logs", "errorLogs");

        /// <summary>
        /// Before, warnings were written to the folder of the errors
        /// </summary>
        private static string WarningLogsDirectoryName { get; set; } = Path.Combine(".logs", "warningLogs");

        /// <summary>
        /// The log files of one day are written by several threads
        /// </summary>
        private static readonly object FileSync = new object();

        private static readonly object ConsoleSync = new object();

        private static volatile ILogger _target;

        /// <summary>
        /// Receiver of all messages of the library. Null (default) - as before: the messages are printed to the console,
        /// errors, warnings and training results are written to files in ".logs" of the current folder.
        /// An ILogger of the application - the messages go only there: nothing is printed or written to files.
        /// NullLogger.Instance - the library is silent.
        /// Errors are logged with the level Error and EventId 1000 + ErrorType (with the exception, if there is one),
        /// warnings - Warning and 2000 + WarningType, problems found by the checks - Warning, the rest - Information.
        /// One setting for the whole process: set it at the start of the application (it will be a parameter of the network in 2.0)
        /// </summary>
        public static ILogger Target
        {
            get { return _target; }
            set { _target = value; }
        }

        #region Training results

        public static void LogTrainingResults(int testPassed, int testFailed, TrainingConfiguration trainConfig, string elapsedTime)
        {
            var log = new StringWriter();

            log.WriteLine("Test passed: " + testPassed);
            log.WriteLine("Test failed: " + testFailed);

            if (testPassed + testFailed > 0)
            {
                log.WriteLine("Percent learned: {0:f2}", (double)testPassed * 100 / (testPassed + testFailed));
            }
            else
            {
                log.WriteLine("Percent learned: no data");
            }

            // Writing additional training data:
            log.WriteLine("\n============================\n");

            // Writing elapsed time:
            if (elapsedTime != "")
            {
                log.WriteLine("Time spend: " + elapsedTime);
                log.WriteLine("Start iteration: " + trainConfig.StartIteration);
                log.WriteLine("End iteration: " + trainConfig.EndIteration);
                log.WriteLine("============================\n");
            }

            WriteSystemCharacteristics(log);

            ILogger target = _target;

            if (target != null)
            {
                target.LogInformation("Training results:\n{Results}", log.ToString());
                return;
            }

            Directory.CreateDirectory(TrainLogsDirectoryName);

            // Save log (to a new file: before, the log was named by EndIteration only and the previous one was overwritten):
            File.WriteAllText(GetNewTrainingLogPath(trainConfig.EndIteration, DateTime.Now), log.ToString());

            Info($"Learn statistic logs saved in {TrainLogsDirectoryName}!");
        }

        /// <summary>
        /// System characteristics of the training log. Works on every OS without dependencies: before, the processor
        /// was read by WMI (System.Management), which throws PlatformNotSupportedException outside Windows,
        /// so a successful training ended with "Network training error!"; on Windows the name and the clock speed
        /// were always "-" (the properties of the WMI class, not of an instance, were read)
        /// </summary>
        internal static void WriteSystemCharacteristics(TextWriter fileWriter)
        {
            fileWriter.WriteLine("System characteristics:");
            fileWriter.WriteLine("OS: {0} ({1})", RuntimeInformation.OSDescription.Trim(), RuntimeInformation.OSArchitecture);
            fileWriter.WriteLine("Runtime: {0} ({1} process)", RuntimeInformation.FrameworkDescription.Trim(), RuntimeInformation.ProcessArchitecture);
            fileWriter.WriteLine("Processors count: " + Environment.ProcessorCount);
        }

        /// <summary>
        /// Path of a training log that does not exist yet: "{endIteration}_{date}_{time}.txt",
        /// with "_2", "_3"... if the logs are written within one second
        /// </summary>
        internal static string GetNewTrainingLogPath(int endIteration, DateTime time)
        {
            string fileName = endIteration.ToString(CultureInfo.InvariantCulture) + "_" +
                              time.ToString("yyyy-MM-dd_HH-mm-ss", CultureInfo.InvariantCulture);

            string path = Path.Combine(TrainLogsDirectoryName, fileName + ".txt");

            for (int number = 2; File.Exists(path); number++)
            {
                path = Path.Combine(TrainLogsDirectoryName, fileName + "_" + number.ToString(CultureInfo.InvariantCulture) + ".txt");
            }

            return path;
        }

        /// <summary>
        /// Elapsed time as [HH:MM:SS]; hours are not limited by 24 (before, the days were dropped)
        /// </summary>
        internal static string FormatElapsedTime(TimeSpan elapsed)
        {
            return string.Format(CultureInfo.InvariantCulture, "{0:00}:{1:00}:{2:00}",
                                 (long)elapsed.TotalHours, elapsed.Minutes, elapsed.Seconds);
        }

        #endregion

        #region Errors and warnings

        public static void LogWarning(WarningType warningType)
        {
            LogWarning(warningType, "");
        }

        public static void LogWarning(WarningType warningType, string warningText)
        {
            string text = GetWarningTextByType(warningType);
            ILogger target = _target;

            if (target != null)
            {
                target.LogWarning(new EventId(2000 + (int)warningType, warningType.ToString()), "{Warning} {Details}", text, warningText ?? "");
                return;
            }

            WriteToConsole("[WARNING] " + text, ConsoleColor.DarkYellow);
            WriteLogFile(WarningLogsDirectoryName, text, warningText);
        }

        /// <summary>
        /// Error with the exception: the whole exception is logged, with its stack and inner exceptions
        /// (before, only ex.Message)
        /// </summary>
        public static void LogError(ErrorType errorType, Exception ex)
        {
            LogError(errorType, ex, "");
        }

        public static void LogError(ErrorType errorType, string errorText = "")
        {
            LogError(errorType, null, errorText);
        }

        /// <summary>
        /// Error with the exception (may be null) and the details
        /// </summary>
        internal static void LogError(ErrorType errorType, Exception ex, string details)
        {
            string text = GetErrorTextByType(errorType);
            details = details ?? "";
            ILogger target = _target;

            if (target != null)
            {
                target.LogError(new EventId(1000 + (int)errorType, errorType.ToString()), ex, "{Error} {Details}", text, details);
            }

            else
            {
                WriteToConsole("[ERROR] " + text, ConsoleColor.Red);

                string additionalText = ex == null ? details : (details == "" ? ex.ToString() : details + "\n" + ex);
                WriteLogFile(ErrorLogsDirectoryName, text, additionalText);
            }

            if (ex != null)
            {
                MarkLogged(ex);
            }
        }

        /// <summary>
        /// Key of Exception.Data: the exception is logged, the callers that catch it do not log it again
        /// </summary>
        private const string LoggedExceptionKey = "NN.Eva.Logged";

        /// <summary>
        /// The exception is already logged by the operation that threw it (before, the facades logged nothing
        /// or the inner operation logged its text, and the facade printed it once more)
        /// </summary>
        internal static bool IsLogged(Exception ex)
        {
            return ex.Data.Contains(LoggedExceptionKey);
        }

        private static void MarkLogged(Exception ex)
        {
            try
            {
                ex.Data[LoggedExceptionKey] = true;
            }
            catch (NotSupportedException) { }  // Read-only Data of a custom exception: it may be logged twice
            catch (ArgumentException) { }
        }

        /// <summary>
        /// Text of the warning. Before, it also printed the warning to the console
        /// </summary>
        private static string GetWarningTextByType(WarningType warningType)
        {
            // The obsolete types are still described for the code of previous versions that logs them:
#pragma warning disable CS0618
            switch (warningType)
            {
                case WarningType.UsingUnsafeTrainingMode:
                    return "You are using unsafe training mode! Make sure that your input-vectors lengths are equals with Network's ones!";
                case WarningType.TrainingMemoryFolderIgnored:
                    return "TrainingConfiguration.MemoryFolder differs from the network's memory folder and is ignored: the network's memory is loaded from and saved to the folder passed to CreateNetwork!";
                case WarningType.ProcessPriorityNotChanged:
                    return "The process priority class could not be changed: the call goes on with the current one!";
                default:
                    return "";
            }
#pragma warning restore CS0618
        }

        /// <summary>
        /// Text of the error. Before, it also printed the error to the console
        /// </summary>
        private static string GetErrorTextByType(ErrorType errorType)
        {
#pragma warning disable CS0618 // See GetWarningTextByType
            switch (errorType)
            {
                case ErrorType.MemoryMissing:
                    return "Memory is missing!";
                case ErrorType.MemoryInitializeError:
                    return "Memory initialize error! Check compliance the network structure and the memory-file!";
                case ErrorType.MemoryGenerateError:
                    return "Memory generate error!";
                case ErrorType.SetMissing:
                    return "One or more train set is missing!";
                case ErrorType.TrainError:
                    return "Network training error!";
                case ErrorType.HandleError:
                    return "Network handling error!";
                case ErrorType.DBConnectionError:
                    return "Database connection error!";
                case ErrorType.DBInsertError:
                    return "Database inserting error!";
                case ErrorType.DBDeleteError:
                    return "Database deleting error!";
                case ErrorType.DBMemoryLoadError:
                    return "Database loading error!";
                case ErrorType.NonEqualsInputLengths:
                    return "Length of network's input vector and length of training dataset's vector is not equals!";
                case ErrorType.OperationWithNonexistentNetwork:
                    return "Error in operation with nonexistent network! Please, create the Network first!";
                case ErrorType.NoTrainingConfiguration:
                    return "Error: No training configuration!";
                case ErrorType.MemoryFolderNotSet:
                    return "Memory folder or clear memory file name is not set (null, empty or whitespace)!";
                case ErrorType.MemoryBackupError:
                    return "Memory backuping error!";
                case ErrorType.ReportError:
                    return "Report creating error!";
                case ErrorType.UnknownError:
                default:
                    return "Unknown error!";
            }
#pragma warning restore CS0618
        }

        /// <summary>
        /// Appending the message to the log file of the day "{yyyy-MM-dd}.txt" in the folder.
        /// Before, every message was written to a new file: an error in a loop created thousands of files.
        /// A failure to write the log does not break the operation being logged
        /// </summary>
        private static void WriteLogFile(string directoryName, string text, string additionalText)
        {
            DateTime now = DateTime.Now;

            var entry = new StringBuilder();
            entry.AppendLine();
            entry.AppendLine("Time: " + now.ToString("yyyy-MM-dd HH:mm:ss.fff", CultureInfo.InvariantCulture));
            entry.AppendLine("System error text: " + text);

            if (!string.IsNullOrEmpty(additionalText))
            {
                entry.AppendLine("Additional error text: " + additionalText);
            }

            try
            {
                lock (FileSync)
                {
                    Directory.CreateDirectory(directoryName);
                    File.AppendAllText(Path.Combine(directoryName, GetLogFileName(now)), entry.ToString());
                }
            }
            catch (IOException) { }
            catch (UnauthorizedAccessException) { }
        }

        /// <summary>
        /// Name of the log file of the day
        /// </summary>
        internal static string GetLogFileName(DateTime time)
        {
            return time.ToString("yyyy-MM-dd", CultureInfo.InvariantCulture) + ".txt";
        }

        #endregion

        #region Information (before, printed to the console by every class)

        /// <summary>
        /// Information about the work of the library (start and end of training, checks, statistic)
        /// </summary>
        internal static void Info(string text)
        {
            Write(LogLevel.Information, text, ConsoleColor.Gray);
        }

        /// <summary>
        /// A successful check (green in the console)
        /// </summary>
        internal static void Success(string text)
        {
            Write(LogLevel.Information, text, ConsoleColor.Green);
        }

        /// <summary>
        /// A problem found by a check (red in the console, the level Warning): the operation reports its failure itself
        /// </summary>
        internal static void Problem(string text)
        {
            Write(LogLevel.Warning, text, ConsoleColor.Red);
        }

        /// <summary>
        /// One line of parts of different colors (the answers of the network on the test vectors)
        /// </summary>
        internal static void InfoParts(IList<(string Text, ConsoleColor Color)> parts)
        {
            ILogger target = _target;

            if (target != null)
            {
                var line = new StringBuilder();

                foreach (var part in parts)
                {
                    line.Append(part.Text);
                }

                target.Log(LogLevel.Information, 0, line.ToString(), null, (state, ex) => state);
                return;
            }

            lock (ConsoleSync)
            {
                foreach (var part in parts)
                {
                    Console.ForegroundColor = part.Color;
                    Console.Write(part.Text);
                }

                Console.ForegroundColor = ConsoleColor.Gray;
                Console.WriteLine();
            }
        }

        private static void Write(LogLevel level, string text, ConsoleColor color)
        {
            ILogger target = _target;

            if (target != null)
            {
                // The text is not a message template: the braces of a path or a dataset are not placeholders
                target.Log(level, 0, text, null, (state, ex) => state);
                return;
            }

            WriteToConsole(text, color);
        }

        private static void WriteToConsole(string text, ConsoleColor color)
        {
            lock (ConsoleSync)
            {
                if (color == ConsoleColor.Gray)
                {
                    Console.WriteLine(text);
                    return;
                }

                Console.ForegroundColor = color;
                Console.WriteLine(text);
                Console.ForegroundColor = ConsoleColor.Gray;
            }
        }

        #endregion
    }
}
