using NN.Eva.Models;
using System;
using System.Globalization;
using System.IO;
using System.Runtime.InteropServices;

namespace NN.Eva.Services
{
    public static class Logger
    {
        private static string TrainLogsDirectoryName { get; set; } = Path.Combine(".logs", "trainingLogs");

        private static string ErrorLogsDirectoryName { get; set; } = Path.Combine(".logs", "errorLogs");

        public static void LogTrainingResults(int testPassed, int testFailed, TrainingConfiguration trainConfig, string elapsedTime)
        {
            // Check for existing this logs-directory:
            if (!Directory.Exists(TrainLogsDirectoryName))
            {
                Directory.CreateDirectory(TrainLogsDirectoryName);
            }

            // Save log (to a new file: before, the log was named by EndIteration only and the previous one was overwritten):
            using (StreamWriter fileWriter = new StreamWriter(GetNewTrainingLogPath(trainConfig.EndIteration, DateTime.Now)))
            {
                fileWriter.WriteLine("Test passed: " + testPassed);
                fileWriter.WriteLine("Test failed: " + testFailed);
                if (testPassed + testFailed > 0)
                {
                    fileWriter.WriteLine("Percent learned: {0:f2}", (double)testPassed * 100 / (testPassed + testFailed));
                }
                else
                {
                    fileWriter.WriteLine("Percent learned: no data");
                }
                
                // Writing additional training data:
                fileWriter.WriteLine("\n============================\n");

                // Writing elapsed time: 
                if(elapsedTime != "")
                {
                    fileWriter.WriteLine("Time spend: " + elapsedTime);
                    fileWriter.WriteLine("Start iteration: " + trainConfig.StartIteration);
                    fileWriter.WriteLine("End iteration: " + trainConfig.EndIteration);
                    fileWriter.WriteLine("============================\n");
                }

                WriteSystemCharacteristics(fileWriter);
            }

            Console.WriteLine("Learn statistic logs saved in {0}!", TrainLogsDirectoryName);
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

        public static void LogWarning(WarningType warningType)
        {
            WriteLog(GetWarningTextByType(warningType));
        }

        public static void LogWarning(WarningType warningType, string warningText)
        {
            WriteLog(GetWarningTextByType(warningType), warningText);
        }

        public static void LogError(ErrorType errorType, Exception ex)
        {
            WriteLog(GetErrorTextByType(errorType), ex.Message);
        }

        public static void LogError(ErrorType errorType, string errorText = "")
        {
            WriteLog(GetErrorTextByType(errorType), errorText);
        }

        private static string GetWarningTextByType(WarningType warningType)
        {
            string warningText;

            // The obsolete types are still described for the code of previous versions that logs them:
#pragma warning disable CS0618
            switch (warningType)
            {
                case WarningType.UsingUnsafeTrainingMode:
                    warningText = "You are using unsafe training mode! Make sure that your input-vectors lengths are equals with Network's ones!";
                    break;
                case WarningType.TrainingMemoryFolderIgnored:
                    warningText = "TrainingConfiguration.MemoryFolder differs from the network's memory folder and is ignored: the network's memory is loaded from and saved to the folder passed to CreateNetwork!";
                    break;
                case WarningType.ProcessPriorityNotChanged:
                    warningText = "The process priority class could not be changed: the call goes on with the current one!";
                    break;
                default:
                    warningText = "";
                    break;
            }
#pragma warning restore CS0618

            Console.ForegroundColor = ConsoleColor.DarkYellow;
            Console.WriteLine("[WARNING] " + warningText);
            Console.ForegroundColor = ConsoleColor.Gray;

            return warningText + "\n";
        }

        private static string GetErrorTextByType(ErrorType errorType)
        {
            string errorText;

#pragma warning disable CS0618 // See GetWarningTextByType
            switch (errorType)
            {
                case ErrorType.MemoryMissing:
                    errorText = "Memory is missing!";
                    break;
                case ErrorType.MemoryInitializeError:
                    errorText = "Memory initialize error! Check compliance the network structure and the memory-file!";
                    break;
                case ErrorType.MemoryGenerateError:
                    errorText = "Memory generate error!";
                    break;
                case ErrorType.SetMissing:
                    errorText = "One or more train set is missing!";
                    break;
                case ErrorType.TrainError:
                    errorText = "Network training error!";
                    break;
                case ErrorType.HandleError:
                    errorText = "Network handling error!";
                    break;
                case ErrorType.DBConnectionError:
                    errorText = "Database connection error!";
                    break;
                case ErrorType.DBInsertError:
                    errorText = "Database inserting error!";
                    break;
                case ErrorType.DBDeleteError:
                    errorText = "Database deleting error!";
                    break;
                case ErrorType.DBMemoryLoadError:
                    errorText = "Database loading error!";
                    break;
                case ErrorType.NonEqualsInputLengths:
                    errorText = "Length of network's input vector and length of training dataset's vector is not equals!";
                    break;
                case ErrorType.OperationWithNonexistentNetwork:
                    errorText = "Error in operation with nonexistent network! Please, create the Network first!";
                    break;
                case ErrorType.NoTrainingConfiguration:
                    errorText = "Error: No training configuration!";
                    break;
                case ErrorType.MemoryFolderNotSet:
                    errorText = "Memory folder or clear memory file name is not set (null, empty or whitespace)!";
                    break;
                case ErrorType.UnknownError:
                default:
                    errorText = "Unknown error!";
                    break;
            }
#pragma warning restore CS0618

            Console.ForegroundColor = ConsoleColor.Red;
            Console.WriteLine("[ERROR] " + errorText);
            Console.ForegroundColor = ConsoleColor.Gray;

            return errorText + "\n";
        }

        private static void WriteLog(string systemErrorText, string additionalErrorText = "")
        {
            // Check for existing this logs - directory:
            if (!Directory.Exists(ErrorLogsDirectoryName))
            {
                Directory.CreateDirectory(ErrorLogsDirectoryName);
            }

            // Save log:
            try
            {
                using (StreamWriter fileWriter = new StreamWriter(Path.Combine(ErrorLogsDirectoryName,
                                                                                          DateTime.Now.Day + "_"
                                                                                          + DateTime.Now.Month + "_"
                                                                                          + DateTime.Now.Year + "_"
                                                                                          + DateTime.Now.Ticks +
                                                                                          ".txt")))
                {
                    fileWriter.WriteLine("\nTime: " + DateTime.Now);
                    fileWriter.WriteLine("System error text: " + systemErrorText);

                    if (additionalErrorText != "")
                    {
                        fileWriter.Write("Additional error text: " + additionalErrorText);
                    }
                }

                Console.WriteLine("Error log saved in {0}!", ErrorLogsDirectoryName);
            }
            catch { }
        }
    }
}
