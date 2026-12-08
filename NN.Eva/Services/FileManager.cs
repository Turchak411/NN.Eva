using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using NN.Eva.Models;
using NN.Eva.Services.WeightsGenerator;

namespace NN.Eva.Services
{
    public static class FileManager
    {
        /// <summary>
        /// Name of the clear memory file of the last network created by ServiceEvaNN.CreateNetwork, ServiceEvaRL.CreateAgent or CheckMemoryIntegrity
        /// </summary>
        [Obsolete("Global state: it is overwritten by every created network. The library does not use it anymore: every network keeps its own memory folder. It will be removed in 2.0.")]
        public static string DefaultMemoryFilePath;

        /// <summary>
        /// Memory folder of the last network created by ServiceEvaNN.CreateNetwork, ServiceEvaRL.CreateAgent or CheckMemoryIntegrity
        /// </summary>
        [Obsolete("Global state: it is overwritten by every created network. The library does not use it anymore: every network keeps its own memory folder. It will be removed in 2.0.")]
        public static string MemoryFolderPath;

        /// <summary>
        /// Memory location of the last network created by ServiceEvaNN.CreateNetwork, ServiceEvaRL.CreateAgent or CheckMemoryIntegrity.
        /// Used only by the public members of previous versions that do not get a memory folder
        /// </summary>
        /// <exception cref="InvalidOperationException">No network was created yet</exception>
        internal static MemoryLocation GetGlobalMemoryLocation()
        {
#pragma warning disable CS0618 // The global fields are read only for compatibility
            if (string.IsNullOrWhiteSpace(MemoryFolderPath))
            {
                throw new InvalidOperationException("Memory folder is not set: create a network (ServiceEvaNN.CreateNetwork) first.");
            }

            return new MemoryLocation(MemoryFolderPath,
                                      string.IsNullOrWhiteSpace(DefaultMemoryFilePath) ? MemoryLocation.DefaultClearMemoryFileName : DefaultMemoryFilePath);
#pragma warning restore CS0618
        }

        /// <summary>
        /// Not only a check: prepares the memory folder as PrepareMemory does (creates the folder,
        /// generates the clear memory, creates memory.txt from it) and sets the global MemoryFolderPath and DefaultMemoryFilePath
        /// </summary>
        /// <param name="netStructure">Structure of the network; null - the clear memory must exist (it is checked by its metadata)</param>
        /// <param name="memoryFolderPath"></param>
        /// <param name="defaultMemoryFilePath"></param>
        /// <returns>The memory folder is ready: the clear memory exists and matches the structure</returns>
        [Obsolete("Not only checks the memory: creates the memory folder, generates the clear memory and memory.txt, and sets the global FileManager.MemoryFolderPath. Create a network by ServiceEvaNN.CreateNetwork (an agent by ServiceEvaRL.CreateAgent); to check a memory file without changes use MemoryChecker.IsValid. Will be removed in 2.0, see docs/MIGRATION.md in https://github.com/Turchak411/NN.Eva")]
        public static bool CheckMemoryIntegrity(NetworkStructure netStructure = null, string memoryFolderPath = MemoryLocation.DefaultFolderPath, string defaultMemoryFilePath = MemoryLocation.DefaultClearMemoryFileName)
        {
            return PrepareMemory(memoryFolderPath, netStructure, defaultMemoryFilePath);
        }

        /// <summary>
        /// Preparing the memory folder of a network being created (see PrepareMemory(MemoryLocation, NetworkStructure)).
        /// Also sets the global MemoryFolderPath and DefaultMemoryFilePath: the public members of previous versions
        /// without a memory folder (FileManager.LoadMemory, new NeuralNetwork(layers, "memory.txt", alpha) etc.) work with them
        /// </summary>
        /// <returns>The memory folder is ready (an error is logged otherwise)</returns>
        internal static bool PrepareMemory(string memoryFolderPath, NetworkStructure netStructure, string clearMemoryFileName = MemoryLocation.DefaultClearMemoryFileName)
        {
            if (string.IsNullOrWhiteSpace(memoryFolderPath) || string.IsNullOrWhiteSpace(clearMemoryFileName))
            {
                Logger.LogError(ErrorType.MemoryFolderNotSet,
                                $"Memory folder: \"{memoryFolderPath}\", clear memory file: \"{clearMemoryFileName}\".");
                return false;
            }

            // Kept for code that still reads the global fields; the library itself does not:
#pragma warning disable CS0618
            DefaultMemoryFilePath = clearMemoryFileName;
            MemoryFolderPath = memoryFolderPath;
#pragma warning restore CS0618

            return PrepareMemory(new MemoryLocation(memoryFolderPath, clearMemoryFileName), netStructure);
        }

        /// <summary>
        /// Preparing the memory folder of a network being created - the only method that creates memory files before training:
        /// creates the folder; generates the clear memory if it does not exist (a first start is not an error),
        /// otherwise checks it against the structure; creates memory.txt from the clear memory if it does not exist.
        /// Reading the memory (ReadNetworkMemory, LoadMemory) does not create files.
        /// Before, a missing clear memory was logged as the error "Memory is missing!",
        /// and without a structure the generator read the structure from the console
        /// </summary>
        /// <param name="netStructure">Structure of the network; null - the clear memory must exist (it is checked by its metadata)</param>
        /// <returns>The memory folder is ready (an error is logged otherwise)</returns>
        internal static bool PrepareMemory(MemoryLocation memoryLocation, NetworkStructure netStructure)
        {
            Directory.CreateDirectory(memoryLocation.ClearMemoryFolderPath);

            if (!File.Exists(memoryLocation.ClearMemoryFilePath))
            {
                string structureProblem = FindStructureProblem(netStructure);

                if (structureProblem != null)
                {
                    Logger.LogError(ErrorType.MemoryGenerateError,
                                    $"Clear memory \"{memoryLocation.ClearMemoryFilePath}\" does not exist and can't be generated: {structureProblem}");
                    return false;
                }

                new Generator().GenerateMemory(netStructure.InputVectorLength, netStructure.NeuronsByLayers, memoryLocation.ClearMemoryFilePath);
            }
            else if (!new MemoryChecker().IsValid(memoryLocation.ClearMemoryFilePath, netStructure))
            {
                // The clear memory exists, but does not match the structure:
                Logger.LogError(ErrorType.MemoryInitializeError);
                return false;
            }

            CreateNetworkMemoryIfMissing(memoryLocation, MemoryLocation.NetworkMemoryFileName);

            return true;
        }

        /// <summary>
        /// Why the clear memory can't be generated for the structure, or null
        /// </summary>
        private static string FindStructureProblem(NetworkStructure netStructure)
        {
            if (netStructure == null)
            {
                return "the network structure is not set.";
            }

            if (netStructure.InputVectorLength <= 0)
            {
                return $"the input vector length is {netStructure.InputVectorLength}, a positive one is expected.";
            }

            if (netStructure.NeuronsByLayers == null || netStructure.NeuronsByLayers.Length == 0)
            {
                return "the network structure has no layers.";
            }

            for (int i = 0; i < netStructure.NeuronsByLayers.Length; i++)
            {
                if (netStructure.NeuronsByLayers[i] <= 0)
                {
                    return $"layer {i} has {netStructure.NeuronsByLayers[i]} neurons, a positive count is expected.";
                }
            }

            return null;
        }

        /// <summary>
        /// Checking memory for equaling to checked
        /// </summary>
        /// <param name="memoryPathToCheck">Memory file in the memory folder of the last created network</param>
        /// <returns></returns>
        [Obsolete("Compares only the sizes of the files (±50%), not the structure: a valid memory can differ in size, a broken one can be of the same size. The library no longer uses it. Use MemoryChecker.IsValid. Will be removed in 2.0, see docs/MIGRATION.md in https://github.com/Turchak411/NN.Eva")]
        public static bool IsMemoryEqualsDefault(string memoryPathToCheck)
        {
            MemoryLocation memoryLocation = GetGlobalMemoryLocation();

            FileInfo fileDefaultMemory = new FileInfo(memoryLocation.ClearMemoryFilePath);
            FileInfo fileToCheck = new FileInfo(memoryLocation.GetFilePath(memoryPathToCheck));

            // Возвращает false, если вес проверяемого файла памяти отличается от файла с чистой памятью больше чем на 50%
            return Math.Abs(fileDefaultMemory.Length - fileToCheck.Length) < fileDefaultMemory.Length * 0.5;
        }

        /// <summary>
        /// Loading network's clear memory (from the memory folder of the last created network)
        /// </summary>
        /// <param name="layerNumber"></param>
        /// <param name="neuronNumber"></param>
        /// <param name="offsetValue"></param>
        /// <param name="offsetWeight"></param>
        /// <returns></returns>
        public static double[] LoadMemory(int layerNumber, int neuronNumber, ref double offsetValue, ref double offsetWeight)
        {
            return LoadNeuronMemory(GetGlobalMemoryLocation().ClearMemoryFilePath, layerNumber, neuronNumber, ref offsetValue, ref offsetWeight);
        }

        /// <summary>
        /// Loading network's exists memory from memory-file (in the memory folder of the last created network).
        /// If the file does not exist, the clear memory is loaded (before, the clear memory was copied to the file)
        /// </summary>
        /// <param name="layerNumber"></param>
        /// <param name="neuronNumber"></param>
        /// <param name="memoryPath"></param>
        /// <param name="offsetValue"></param>
        /// <param name="offsetWeight"></param>
        /// <returns></returns>
        public static double[] LoadMemory(int layerNumber, int neuronNumber, string memoryPath, ref double offsetValue, ref double offsetWeight)
        {
            return LoadNeuronMemory(GetMemoryPathToRead(GetGlobalMemoryLocation(), memoryPath), layerNumber, neuronNumber, ref offsetValue, ref offsetWeight);
        }

        /// <summary>
        /// Searching the line of one neuron (only the matching line is parsed, by the same rules as ReadMemoryFile).
        /// To load the whole network use ReadMemoryFile: it reads the file once instead of once per neuron
        /// </summary>
        /// <exception cref="InvalidDataException">The file has no line of the neuron, or the line does not match the format
        /// (before, a missing neuron gave an empty array of weights)</exception>
        private static double[] LoadNeuronMemory(string fullMemoryPath, int layerNumber, int neuronNumber, ref double offsetValue, ref double offsetWeight)
        {
            string linePrefix = "layer_" + layerNumber.ToString(CultureInfo.InvariantCulture) +
                                " neuron_" + neuronNumber.ToString(CultureInfo.InvariantCulture) + " ";

            using (StreamReader fileReader = new StreamReader(fullMemoryPath))
            {
                int lineNumber = 0;
                string line;

                while ((line = fileReader.ReadLine()) != null)
                {
                    lineNumber++;

                    if (lineNumber > 1 && line.StartsWith(linePrefix, StringComparison.Ordinal))
                    {
                        ParseNeuronLine(line, lineNumber, fullMemoryPath, out _, out _, out offsetValue, out offsetWeight, out double[] weights);
                        return weights;
                    }
                }
            }

            throw new InvalidDataException($"Memory file \"{fullMemoryPath}\" has no memory of layer_{layerNumber} neuron_{neuronNumber}!");
        }

        /// <summary>
        /// Path of the memory file to read: the network's memory file in the memory folder,
        /// or the clear memory if the file does not exist yet. Nothing is created
        /// </summary>
        private static string GetMemoryPathToRead(MemoryLocation memoryLocation, string memoryPath)
        {
            string fullMemoryPath = memoryLocation.GetFilePath(memoryPath);

            return File.Exists(fullMemoryPath) ? fullMemoryPath : memoryLocation.ClearMemoryFilePath;
        }

        /// <summary>
        /// Path of the network's memory file in the memory folder.
        /// The file is created from the clear memory if it does not exist yet: used only where the memory is prepared
        /// (PrepareMemory) or written (the genetic algorithm), never by reading
        /// </summary>
        internal static string CreateNetworkMemoryIfMissing(MemoryLocation memoryLocation, string memoryPath)
        {
            string fullMemoryPath = memoryLocation.GetFilePath(memoryPath);

            // Создание памяти для отдельного класса в случае отсутствия таковой
            // (через временный файл: копирование, прерванное посередине, не оставляет обрезанный файл памяти):
            if (!File.Exists(fullMemoryPath))
            {
                string tempPath = fullMemoryPath + TempFileExtension;

                File.Copy(memoryLocation.ClearMemoryFilePath, tempPath, true);
                File.Move(tempPath, fullMemoryPath);
            }

            return fullMemoryPath;
        }

        /// <summary>
        /// Reading the clear memory of the last created network in one pass
        /// </summary>
        internal static NetworkMemory ReadClearMemory()
        {
            return ReadClearMemory(GetGlobalMemoryLocation());
        }

        /// <summary>
        /// Reading the clear memory of the memory folder in one pass
        /// </summary>
        internal static NetworkMemory ReadClearMemory(MemoryLocation memoryLocation)
        {
            return ReadMemoryFile(memoryLocation.ClearMemoryFilePath);
        }

        /// <summary>
        /// Reading the memory of the last created network in one pass
        /// (the clear memory, if the file does not exist yet; nothing is created)
        /// </summary>
        internal static NetworkMemory ReadNetworkMemory(string memoryPath)
        {
            return ReadNetworkMemory(GetGlobalMemoryLocation(), memoryPath);
        }

        /// <summary>
        /// Reading the network's memory from the memory folder in one pass
        /// (the clear memory, if the file does not exist yet; nothing is created)
        /// </summary>
        internal static NetworkMemory ReadNetworkMemory(MemoryLocation memoryLocation, string memoryPath)
        {
            return ReadMemoryFile(GetMemoryPathToRead(memoryLocation, memoryPath));
        }

        /// <summary>
        /// Reading a whole memory file in one pass.
        /// Format: the first line - metadata (input vector length and neurons count of every layer),
        /// other lines - "layer_N neuron_M offsetValue offsetWeight weight0 weight1 ..."
        /// </summary>
        /// <exception cref="InvalidDataException">The file does not match the format</exception>
        internal static NetworkMemory ReadMemoryFile(string fullMemoryPath)
        {
            using (StreamReader fileReader = new StreamReader(fullMemoryPath))
            {
                int lineNumber = 1;
                NetworkMemory memory = new NetworkMemory(fullMemoryPath, ParseMemoryMetadata(fileReader.ReadLine(), fullMemoryPath));

                string line;

                while ((line = fileReader.ReadLine()) != null)
                {
                    lineNumber++;

                    ParseNeuronLine(line, lineNumber, fullMemoryPath, out int layerNumber, out int neuronNumber,
                                    out double offsetValue, out double offsetWeight, out double[] weights);

                    memory.Add(layerNumber, neuronNumber, new NeuronMemory(offsetValue, offsetWeight, weights));
                }

                return memory;
            }
        }

        /// <summary>
        /// Parsing a neuron's line "layer_N neuron_M offsetValue offsetWeight weight0 weight1 ..."
        /// </summary>
        /// <exception cref="InvalidDataException">The line does not match the format</exception>
        private static void ParseNeuronLine(string line, int lineNumber, string fullMemoryPath, out int layerNumber, out int neuronNumber,
                                            out double offsetValue, out double offsetWeight, out double[] weights)
        {
            string[] readedLine = line.Split(' ');

            neuronNumber = -1;
            offsetValue = 0;
            offsetWeight = 0;

            if (readedLine.Length < 4 ||
                !TryParseIndex(readedLine[0], "layer_", out layerNumber) ||
                !TryParseIndex(readedLine[1], "neuron_", out neuronNumber) ||
                !FileNumberFormat.TryParse(readedLine[2], out offsetValue) ||
                !FileNumberFormat.TryParse(readedLine[3], out offsetWeight))
            {
                throw new InvalidDataException($"Memory file \"{fullMemoryPath}\", line {lineNumber}: wrong format of a neuron's memory!");
            }

            weights = new double[readedLine.Length - 4];

            for (int i = 0; i < weights.Length; i++)
            {
                if (!FileNumberFormat.TryParse(readedLine[i + 4], out weights[i]))
                {
                    throw new InvalidDataException($"Memory file \"{fullMemoryPath}\", line {lineNumber}: wrong weight value \"{readedLine[i + 4]}\"!");
                }
            }
        }

        /// <summary>
        /// Reading only the metadata (the first line) of a memory file
        /// </summary>
        /// <exception cref="InvalidDataException">The file is empty or its first line is not the metadata</exception>
        internal static NetworkStructure ReadMemoryMetadata(string fullMemoryPath)
        {
            using (StreamReader fileReader = new StreamReader(fullMemoryPath))
            {
                return ParseMemoryMetadata(fileReader.ReadLine(), fullMemoryPath);
            }
        }

        private static NetworkStructure ParseMemoryMetadata(string line, string fullMemoryPath)
        {
            string[] readedLine = line?.Split(' ');

            // The input vector length and at least one layer:
            if (readedLine == null || readedLine.Length < 2)
            {
                throw new InvalidDataException($"Memory file \"{fullMemoryPath}\" has no network metadata!");
            }

            int[] values = new int[readedLine.Length];

            for (int i = 0; i < readedLine.Length; i++)
            {
                // Positive integers only (before, a layer of 0 neurons was accepted):
                if (!int.TryParse(readedLine[i], NumberStyles.None, CultureInfo.InvariantCulture, out values[i]) || values[i] == 0)
                {
                    throw new InvalidDataException($"Memory file \"{fullMemoryPath}\": wrong network metadata \"{line}\" " +
                                                   "(positive input vector length and neurons count of every layer are expected)!");
                }
            }

            int[] neuronsByLayers = new int[values.Length - 1];
            Array.Copy(values, 1, neuronsByLayers, 0, neuronsByLayers.Length);

            return new NetworkStructure
            {
                InputVectorLength = values[0],
                NeuronsByLayers = neuronsByLayers
            };
        }

        private static bool TryParseIndex(string value, string prefix, out int index)
        {
            index = -1;

            return value.StartsWith(prefix, StringComparison.Ordinal) &&
                   int.TryParse(value.Substring(prefix.Length), NumberStyles.None, CultureInfo.InvariantCulture, out index);
        }

        /// <summary>
        /// Extension of the temporary file a memory file is written to before it replaces the memory file
        /// </summary>
        internal const string TempFileExtension = ".tmp";

        /// <summary>
        /// Extension of the previous version of a memory file, kept when the file is overwritten
        /// </summary>
        internal const string BackupFileExtension = ".bak";

        private static readonly System.Text.Encoding MemoryFileEncoding = new System.Text.UTF8Encoding(false);

        /// <summary>
        /// Writing a memory file atomically: the content is written by one writer to "{path}.tmp" next to the file,
        /// flushed to the disk, and then replaces the file; the previous version is kept as "{path}.bak".
        /// An exception or a stop of the process while writing leaves the previous file whole
        /// (before, the file was deleted and then written neuron by neuron, every neuron opening it again)
        /// </summary>
        /// <param name="path">Memory file to create or overwrite</param>
        /// <param name="write">Writes the whole content: the metadata line and all neurons</param>
        internal static void WriteMemoryFile(string path, Action<TextWriter> write)
        {
            string fullPath = Path.GetFullPath(path);
            string tempPath = fullPath + TempFileExtension;

            try
            {
                using (FileStream stream = new FileStream(tempPath, FileMode.Create, FileAccess.Write, FileShare.None))
                {
                    using (StreamWriter fileWriter = new StreamWriter(stream, MemoryFileEncoding, 65536, true))
                    {
                        write(fileWriter);
                    }

                    // The content is on the disk before the file replaces the previous one:
                    stream.Flush(true);
                }

                if (File.Exists(fullPath))
                {
                    File.Replace(tempPath, fullPath, fullPath + BackupFileExtension);
                }
                else
                {
                    File.Move(tempPath, fullPath);
                }
            }
            catch
            {
                try
                {
                    File.Delete(tempPath);
                }
                catch (IOException) { }
                catch (UnauthorizedAccessException) { }

                throw;
            }
        }

        /// <summary>
        /// Used in saving method for preparing memory files to saving procedure
        /// </summary>
        /// <param name="path"></param>
        /// <param name="networkStructure"></param>
        [Obsolete("Writes the memory file neuron by neuron (with SaveMemory), not atomically: an exception in the middle leaves a cut file. Use NeuralNetwork.SaveMemory or NeuralNetworkRProp.SaveMemory. Will be removed in 2.0, see docs/MIGRATION.md in https://github.com/Turchak411/NN.Eva")]
        public static void PrepareToSaveMemory(string path, NetworkStructure networkStructure)
        {
            // StreamWriter overwrites the file (before, it was deleted first, and an error of the deletion was ignored):
            using (StreamWriter fileWriter = new StreamWriter(path))
            {
                WriteNetworkMetadata(fileWriter, networkStructure.InputVectorLength, networkStructure.NeuronsByLayers);
            }
        }

        /// <summary>
        /// Writing the first line of a memory file: input vector length and neurons count of every layer
        /// </summary>
        internal static void WriteNetworkMetadata(TextWriter fileWriter, int inputVectorLength, int[] neuronsByLayers)
        {
            fileWriter.Write(inputVectorLength.ToString(CultureInfo.InvariantCulture));

            for (int i = 0; i < neuronsByLayers.Length; i++)
            {
                fileWriter.Write(' ');
                fileWriter.Write(neuronsByLayers[i].ToString(CultureInfo.InvariantCulture));
            }

            fileWriter.WriteLine();
        }

        /// <summary>
        /// Writing the beginning of a neuron's line: "layer_N neuron_M offsetValue offsetWeight"
        /// (weights are written after it by WriteMemoryValue, then the line is ended)
        /// </summary>
        internal static void WriteNeuronMetadata(TextWriter fileWriter, int layerNumber, int neuronNumber, double offsetValue, double offsetWeight)
        {
            fileWriter.Write("layer_");
            fileWriter.Write(layerNumber.ToString(CultureInfo.InvariantCulture));
            fileWriter.Write(" neuron_");
            fileWriter.Write(neuronNumber.ToString(CultureInfo.InvariantCulture));
            WriteMemoryValue(fileWriter, offsetValue);
            WriteMemoryValue(fileWriter, offsetWeight);
        }

        /// <summary>
        /// Writing a number of a memory file, preceded by a space
        /// </summary>
        internal static void WriteMemoryValue(TextWriter fileWriter, double value)
        {
            fileWriter.Write(' ');
            fileWriter.Write(FileNumberFormat.Format(value));
        }

        /// <summary>
        /// Writing a whole neuron's line: "layer_N neuron_M offsetValue offsetWeight w0 w1 ..."
        /// </summary>
        internal static void WriteNeuron(TextWriter fileWriter, int layerNumber, int neuronNumber, double[] weights, double offsetValue, double offsetWeight)
        {
            WriteNeuronMetadata(fileWriter, layerNumber, neuronNumber, offsetValue, offsetWeight);

            for (int i = 0; i < weights.Length; i++)
            {
                WriteMemoryValue(fileWriter, weights[i]);
            }

            fileWriter.WriteLine();
        }

        /// <summary>
        /// Main method of saving memory: appends the neuron's line to the file
        /// </summary>
        /// <param name="layerNumber"></param>
        /// <param name="neuronNumber"></param>
        /// <param name="weights"></param>
        /// <param name="path"></param>
        [Obsolete("Opens the memory file for every neuron and writes it not atomically: an exception in the middle leaves a cut file. Use NeuralNetwork.SaveMemory or NeuralNetworkRProp.SaveMemory. Will be removed in 2.0, see docs/MIGRATION.md in https://github.com/Turchak411/NN.Eva")]
        public static void SaveMemory(int layerNumber, int neuronNumber, double[] weights, double offsetValue, double offsetWeight, string path)
        {
            using (StreamWriter fileWriter = new StreamWriter(path, true))
            {
                WriteNeuron(fileWriter, layerNumber, neuronNumber, weights, offsetValue, offsetWeight);
            }
        }

        /// <summary>
        /// Saving memory from textList memory-model (atomically, see WriteMemoryFile)
        /// </summary>
        /// <param name="memoryInTextList"></param>
        public static void SaveMemoryFromModel(NetworkStructure networkStructure, List<string> memoryInTextList, string destinationMemoryFilePath)
        {
            WriteMemoryFile(destinationMemoryFilePath, fileWriter =>
            {
                WriteNetworkMetadata(fileWriter, networkStructure.InputVectorLength, networkStructure.NeuronsByLayers);

                for (int i = 0; i < memoryInTextList.Count; i++)
                {
                    fileWriter.WriteLine(memoryInTextList[i]);
                }
            });
        }

        /// <summary>
        /// Saving memory from network's weights and structure
        /// to memory.txt in the memory folder of the last created network
        /// </summary>
        /// <param name="weights"></param>
        /// <param name="networkStructure"></param>
        [Obsolete("Saves only the weights: every bias is written as 0.5 · (-1), so the trained biases are lost. The genetic algorithm no longer uses it (its chromosome has the biases too). Will be removed in 2.0, see docs/MIGRATION.md in https://github.com/Turchak411/NN.Eva")]
        public static void SaveMemoryFromWeightsAndStructure(List<double> weights, NetworkStructure networkStructure)
        {
            SaveMemoryFromWeightsAndStructure(weights, networkStructure, GetGlobalMemoryLocation().NetworkMemoryFilePath);
        }

        /// <summary>
        /// Saving memory from network's weights and structure
        /// </summary>
        /// <param name="weights"></param>
        /// <param name="networkStructure"></param>
        /// <param name="destinationMemoryFilePath">Memory-file to create or overwrite</param>
        [Obsolete("Saves only the weights: every bias is written as 0.5 · (-1), so the trained biases are lost. The genetic algorithm no longer uses it (its chromosome has the biases too). Will be removed in 2.0, see docs/MIGRATION.md in https://github.com/Turchak411/NN.Eva")]
        public static void SaveMemoryFromWeightsAndStructure(List<double> weights, NetworkStructure networkStructure, string destinationMemoryFilePath)
        {
            int index = 0;

            double offsetValue = 0.5;
            double offsetWeight = -1;

            WriteMemoryFile(destinationMemoryFilePath, fileWriter =>
            {
                WriteNetworkMetadata(fileWriter, networkStructure.InputVectorLength, networkStructure.NeuronsByLayers);

                for (int i = 0; i < networkStructure.NeuronsByLayers.Length; i++)
                {
                    int inputsCount = i == 0 ? networkStructure.InputVectorLength : networkStructure.NeuronsByLayers[i - 1];

                    for (int k = 0; k < networkStructure.NeuronsByLayers[i]; k++)
                    {
                        WriteNeuronMetadata(fileWriter, i, k, offsetValue, offsetWeight);

                        for (int j = 0; j < inputsCount; j++)
                        {
                            WriteMemoryValue(fileWriter, weights[index]);
                            index++;
                        }

                        fileWriter.WriteLine();
                    }
                }
            });
        }

        [Obsolete("Reads only the weights, without the biases. The genetic algorithm no longer uses it (its chromosome has the biases too). Will be removed in 2.0, see docs/MIGRATION.md in https://github.com/Turchak411/NN.Eva")]
        public static List<double> LoadWholeMemoryFile(string fullMemoryPath)
        {
            List<double> memoryWeights = new List<double>();

            using (StreamReader fileReader = new StreamReader(fullMemoryPath))
            {
                try
                {
                    // Skip metadata:
                    fileReader.ReadLine();

                    while (!fileReader.EndOfStream)
                    {
                        string[] readedLine = fileReader.ReadLine().Split(' ');

                        for (int i = 4; i < readedLine.Length; i++)
                        {
                            memoryWeights.Add(FileNumberFormat.Parse(readedLine[i]));
                        }
                    }
                }
                catch
                {
                    return new List<double>();
                }
            }

            return memoryWeights;
        }

        /// <summary>
        /// Loading testing dataset
        /// </summary>
        /// <param name="filePath"></param>
        /// <returns></returns>
        public static List<TrainObject> LoadTestDataset(string filePath)
        {
            if (!File.Exists(filePath))
            {
                Logger.LogError(ErrorType.SetMissing, filePath + " is missing!");
                return null;
            }

            var vectors = new List<TrainObject>();

            // Every row: a name and the input vector, separated by spaces or tabs
            foreach (DatasetRow row in ReadDatasetRows(filePath, DatasetFormat.Default))
            {
                var inputVector = new double[row.Values.Length - 1];

                for (int i = 0; i < inputVector.Length; i++)
                {
                    inputVector[i] = ParseDatasetValue(filePath, row, i + 1);
                }

                vectors.Add(new TrainObject(row.Values[0], inputVector));
            }

            return vectors;
        }

        /// <summary>
        /// Loading training dataset data
        /// </summary>
        /// <param name="pathInputSets"></param>
        /// <param name="pathOutputSets"></param>
        /// <param name="validationSetSizePercent"></param>
        /// <returns></returns>
        public static Tuple<List<double[]>, List<double[]>, List<double[]>, List<double[]>> LoadTrainingDatasetData(string pathInputSets, string pathOutputSets, int validationSetSizePercent)
        {
            // Load all input sets:
            var inputSetFull = LoadTrainingSets(pathInputSets, DatasetFormat.Default);
            var outputSetFull = LoadTrainingSets(pathOutputSets, DatasetFormat.Default);

            // Getting training sets and validation sets from training sets:
            return SplitTrainingSets(inputSetFull, outputSetFull, validationSetSizePercent, null);
        }

        /// <summary>
        /// Loading both files of the training dataset (all rows, in the files' order).
        /// An error is logged, so the caller only has to stop
        /// </summary>
        internal static bool TryLoadTrainingDatasets(TrainingConfiguration trainingConfig, out List<double[]> inputSets, out List<double[]> outputSets)
        {
            try
            {
                DatasetFormat format = DatasetFormat.From(trainingConfig);

                inputSets = LoadTrainingSets(trainingConfig.InputDatasetFilename, format);
                outputSets = LoadTrainingSets(trainingConfig.OutputDatasetFilename, format);
                return true;
            }
            catch (Exception ex)
            {
                Logger.LogError(ErrorType.SetMissing, ex);
                inputSets = null;
                outputSets = null;
                return false;
            }
        }

        /// <summary>
        /// Loading all rows of a dataset file (columns separated by spaces or tabs, no header)
        /// </summary>
        /// <param name="path"></param>
        /// <returns></returns>
        /// <exception cref="FormatException">A value is not a number (the message has the line and the column)</exception>
        public static List<double[]> LoadTrainingDataset(string path)
        {
            return LoadTrainingSets(path, DatasetFormat.Default);
        }

        /// <summary>
        /// Loading all rows of a dataset file in the format of the training configuration
        /// </summary>
        internal static List<double[]> LoadTrainingDataset(string path, TrainingConfiguration trainingConfig)
        {
            return LoadTrainingSets(path, DatasetFormat.From(trainingConfig));
        }

        private static List<double[]> LoadTrainingSets(string path, DatasetFormat format)
        {
            var sets = new List<double[]>();

            foreach (DatasetRow row in ReadDatasetRows(path, format))
            {
                double[] set = new double[row.Values.Length];

                for (int i = 0; i < set.Length; i++)
                {
                    set[i] = ParseDatasetValue(path, row, i);
                }

                sets.Add(set);
            }

            return sets;
        }

        private static readonly char[] WhitespaceSeparators = { ' ', '\t' };

        private struct DatasetRow
        {
            public int LineNumber;

            public string[] Values;
        }

        /// <summary>
        /// Reading the rows of a dataset file: empty lines and comments ('#' at the beginning) are skipped,
        /// the header (if the format has it) is skipped, the values of a row are trimmed
        /// </summary>
        private static IEnumerable<DatasetRow> ReadDatasetRows(string path, DatasetFormat format)
        {
            // UTF-8 (or the encoding of the BOM) on every platform: Encoding.Default is ANSI on .NET Framework, but UTF-8 on .NET Core:
            using (var fileReader = new StreamReader(path))
            {
                bool isHeaderSkipped = !format.HasHeader;
                int lineNumber = 0;
                string line;

                while ((line = fileReader.ReadLine()) != null)
                {
                    lineNumber++;
                    line = line.Trim();

                    if (line.Length == 0 || line[0] == '#')
                    {
                        continue;
                    }

                    if (!isHeaderSkipped)
                    {
                        isHeaderSkipped = true;
                        continue;
                    }

                    string[] values;

                    if (format.IsWhitespaceSeparated)
                    {
                        values = line.Split(WhitespaceSeparators, StringSplitOptions.RemoveEmptyEntries);
                    }
                    else
                    {
                        values = line.Split(format.ColumnSeparator.Value);

                        for (int i = 0; i < values.Length; i++)
                        {
                            values[i] = values[i].Trim();
                        }
                    }

                    yield return new DatasetRow { LineNumber = lineNumber, Values = values };
                }
            }
        }

        /// <exception cref="FormatException">The value is not a number</exception>
        private static double ParseDatasetValue(string path, DatasetRow row, int columnIndex)
        {
            string value = row.Values[columnIndex];

            if (!FileNumberFormat.TryParse(value, out double number))
            {
                string reason = value.Length == 0 ? "the value is missing (missing values are not supported)" : $"\"{value}\" is not a number";

                throw new FormatException($"Dataset file \"{path}\", line {row.LineNumber}, column {columnIndex + 1}: {reason}!");
            }

            return number;
        }

        /// <summary>
        /// Splitting the dataset into training and validation sets in O(n).
        /// Validation rows are picked at random (partial Fisher–Yates shuffle of row indexes),
        /// training rows keep the files' order. The source lists are not changed
        /// </summary>
        /// <param name="inputSets"></param>
        /// <param name="outputSets"></param>
        /// <param name="validationSetSizePercent"></param>
        /// <param name="seed">Seed of the random split; null - a new split every time</param>
        /// <returns>Input training, input validation, output training, output validation sets</returns>
        internal static Tuple<List<double[]>, List<double[]>, List<double[]>, List<double[]>> SplitTrainingSets(List<double[]> inputSets, List<double[]> outputSets, int validationSetSizePercent, int? seed)
        {
            if (inputSets.Count != outputSets.Count)
            {
                throw new InvalidDataException($"Training dataset's rows counts are not equal: input dataset has {inputSets.Count} rows, output dataset has {outputSets.Count} rows!");
            }

            int setsCount = inputSets.Count;
            int validationSetsCount = Convert.ToInt32(setsCount / 100.0 * validationSetSizePercent);

            var rndGenerator = seed.HasValue ? new Random(seed.Value) : new Random();

            var inputSets_training = new List<double[]>(setsCount - validationSetsCount);
            var outputSets_training = new List<double[]>(setsCount - validationSetsCount);
            var inputSets_validation = new List<double[]>(validationSetsCount);
            var outputSets_validation = new List<double[]>(validationSetsCount);

            int[] order = new int[setsCount];
            for (int i = 0; i < setsCount; i++)
            {
                order[i] = i;
            }

            bool[] isValidationSet = new bool[setsCount];

            // The first validationSetsCount items of the shuffled order are distinct random rows:
            for (int i = 0; i < validationSetsCount; i++)
            {
                int k = rndGenerator.Next(i, setsCount);

                int pickedIndex = order[k];
                order[k] = order[i];
                order[i] = pickedIndex;

                isValidationSet[pickedIndex] = true;
                inputSets_validation.Add(inputSets[pickedIndex]);
                outputSets_validation.Add(outputSets[pickedIndex]);
            }

            for (int i = 0; i < setsCount; i++)
            {
                if (!isValidationSet[i])
                {
                    inputSets_training.Add(inputSets[i]);
                    outputSets_training.Add(outputSets[i]);
                }
            }

            return Tuple.Create(inputSets_training, inputSets_validation, outputSets_training, outputSets_validation);
        }
    }
}
