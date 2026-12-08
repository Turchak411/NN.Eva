using NN.Eva.Models;
using System;
using System.Globalization;
using System.IO;
using System.Management;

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

                // Writing system characteristics:
                fileWriter.WriteLine("System characteristics:");
                fileWriter.WriteLine("OS Version: {0} {1}", Environment.OSVersion, Environment.Is64BitOperatingSystem ? "64 bit" : "32 bit");
                fileWriter.WriteLine("Processors count: " + Environment.ProcessorCount);

                ManagementClass myManagementClass = new ManagementClass("Win32_Processor");
                PropertyDataCollection myProperties = myManagementClass.Properties;

                foreach (var myProperty in myProperties)
                {
                    switch (myProperty.Name)
                    {
                        case "CurrentClockSpeed":
                        case "Name":
                            fileWriter.WriteLine($"{myProperty.Name}: { myProperty.Value ?? "-"}");
                            break;
                    }
                }
            }

            Console.WriteLine("Learn statistic logs saved in {0}!", TrainLogsDirectoryName);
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

            switch (warningType)
            {
                case WarningType.UsingUnsafeTrainingMode:
                    warningText = "You are using unsafe training mode! Make sure that your input-vectors lengths are equals with Network's ones!";
                    break;
                case WarningType.TrainingMemoryFolderIgnored:
                    warningText = "TrainingConfiguration.MemoryFolder differs from the network's memory folder and is ignored: the network's memory is loaded from and saved to the folder passed to CreateNetwork!";
                    break;
                default:
                    warningText = "";
                    break;
            }

            Console.ForegroundColor = ConsoleColor.DarkYellow;
            Console.WriteLine("[WARNING] " + warningText);
            Console.ForegroundColor = ConsoleColor.Gray;

            return warningText + "\n";
        }

        private static string GetErrorTextByType(ErrorType errorType)
        {
            string errorText;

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
