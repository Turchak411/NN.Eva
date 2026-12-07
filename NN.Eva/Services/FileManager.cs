using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Text;
using NN.Eva.Models;
using NN.Eva.Services.WeightsGenerator;

namespace NN.Eva.Services
{
    public static class FileManager
    {
        /// <summary>
        /// Path of default memory
        /// </summary>
        public static string DefaultMemoryFilePath;

        /// <summary>
        /// Path of a memory folder
        /// </summary>
        public static string MemoryFolderPath;

        /// <summary>
        /// Culture of numbers in memory and dataset files (decimal comma).
        /// Created once: creating a CultureInfo for every number was a noticeable part of loading time
        /// </summary>
        private static readonly CultureInfo FileNumberCulture = CultureInfo.GetCultureInfo("ru-RU");

        /// <summary>
        /// Chack for correct memory at all
        /// </summary>
        /// <param name="netStructure"></param>
        /// <param name="memoryFolderPath"></param>
        /// <param name="defaultMemoryFilePath"></param>
        /// <returns>State of memory integrity</returns>
        public static bool CheckMemoryIntegrity(NetworkStructure netStructure = null, string memoryFolderPath = "Memory", string defaultMemoryFilePath = "memoryClear.txt")
        {
            if (memoryFolderPath == "" || defaultMemoryFilePath == "")
            {
                return false;
            }

            DefaultMemoryFilePath = defaultMemoryFilePath;
            MemoryFolderPath = memoryFolderPath;

            // Check for existing memory folder:
            if (!Directory.Exists(MemoryFolderPath))
            {
                Directory.CreateDirectory(MemoryFolderPath);
            }

            // Запуск процесса генерации памяти в случае ее отсутствия:
            if (!File.Exists(MemoryFolderPath + "//.clear//" + DefaultMemoryFilePath))
            {
                Logger.LogError(ErrorType.MemoryMissing);

                Directory.CreateDirectory(MemoryFolderPath + "//.clear");

                Console.WriteLine("Start generating process...");
                ServiceWeightsGenerator weightsGenerator = new ServiceWeightsGenerator();

                if (netStructure != null)
                {
                    weightsGenerator.GenerateMemory(MemoryFolderPath + "//.clear//" + DefaultMemoryFilePath, netStructure.InputVectorLength, netStructure.NeuronsByLayers);
                }
                else
                {
                    weightsGenerator.GenerateMemory(MemoryFolderPath + "//.clear//" + DefaultMemoryFilePath);
                }

                return true;
            }
            else
            {
                // Дополнительная проверка, если файл памяти существует, но не подходит по структуре
                MemoryChecker memoryChecker = new MemoryChecker();
                
                if (!memoryChecker.IsValid(MemoryFolderPath + "//.clear//" + DefaultMemoryFilePath, netStructure))
                {
                    Logger.LogError(ErrorType.MemoryInitializeError);
                    return false;
                }

                return true;
            }
        }

        /// <summary>
        /// Checking memory for equaling to checked
        /// </summary>
        /// <param name="memoryPathToCheck"></param>
        /// <returns></returns>
        public static bool IsMemoryEqualsDefault(string memoryPathToCheck)
        {
            FileInfo fileDefaultMemory = new FileInfo(MemoryFolderPath + "//.clear//" + DefaultMemoryFilePath);
            FileInfo fileToCheck = new FileInfo(MemoryFolderPath + "//" + memoryPathToCheck);

            // Возвращает false, если вес проверяемого файла памяти отличается от файла с чистой памятью больше чем на 50%
            return Math.Abs(fileDefaultMemory.Length - fileToCheck.Length) < fileDefaultMemory.Length * 0.5;
        }

        /// <summary>
        /// Loading network's clear memory
        /// </summary>
        /// <param name="layerNumber"></param>
        /// <param name="neuronNumber"></param>
        /// <param name="offsetValue"></param>
        /// <param name="offsetWeight"></param>
        /// <returns></returns>
        public static double[] LoadMemory(int layerNumber, int neuronNumber, ref double offsetValue, ref double offsetWeight)
        {
            return LoadNeuronMemory(MemoryFolderPath + "//.clear//" + DefaultMemoryFilePath, layerNumber, neuronNumber, ref offsetValue, ref offsetWeight);
        }

        /// <summary>
        /// Loading network's exists memory from memory-file
        /// </summary>
        /// <param name="layerNumber"></param>
        /// <param name="neuronNumber"></param>
        /// <param name="memoryPath"></param>
        /// <param name="offsetValue"></param>
        /// <param name="offsetWeight"></param>
        /// <returns></returns>
        public static double[] LoadMemory(int layerNumber, int neuronNumber, string memoryPath, ref double offsetValue, ref double offsetWeight)
        {
            return LoadNeuronMemory(GetNetworkMemoryPath(memoryPath), layerNumber, neuronNumber, ref offsetValue, ref offsetWeight);
        }

        /// <summary>
        /// Searching the line of one neuron (only the matching line is split and parsed).
        /// To load the whole network use ReadMemoryFile: it reads the file once instead of once per neuron
        /// </summary>
        private static double[] LoadNeuronMemory(string fullMemoryPath, int layerNumber, int neuronNumber, ref double offsetValue, ref double offsetWeight)
        {
            string linePrefix = "layer_" + layerNumber + " neuron_" + neuronNumber + " ";

            using (StreamReader fileReader = new StreamReader(fullMemoryPath))
            {
                string line;

                while ((line = fileReader.ReadLine()) != null)
                {
                    if (line.StartsWith(linePrefix, StringComparison.Ordinal))
                    {
                        string[] readedLine = line.Split(' ');

                        offsetValue = double.Parse(readedLine[2], FileNumberCulture);
                        offsetWeight = double.Parse(readedLine[3], FileNumberCulture);
                        return GetWeights(readedLine);
                    }
                }
            }

            return new double[0];
        }

        private static double[] GetWeights(string[] readedLine)
        {
            double[] weights = new double[readedLine.Length - 4];

            for (int i = 0; i < weights.Length; i++)
            {
                weights[i] = double.Parse(readedLine[i + 4], FileNumberCulture);
            }

            return weights;
        }

        /// <summary>
        /// Path of the network's memory file in the memory folder.
        /// The file is created from the clear memory if it does not exist yet
        /// </summary>
        private static string GetNetworkMemoryPath(string memoryPath)
        {
            string fullMemoryPath = MemoryFolderPath + "//" + memoryPath;

            // Создание памяти для отдельного класса в случае отсутствия таковой:
            if (!File.Exists(fullMemoryPath))
            {
                File.Copy(MemoryFolderPath + "//.clear//" + DefaultMemoryFilePath, fullMemoryPath);
            }

            return fullMemoryPath;
        }

        /// <summary>
        /// Reading the network's clear memory in one pass
        /// </summary>
        internal static NetworkMemory ReadClearMemory()
        {
            return ReadMemoryFile(MemoryFolderPath + "//.clear//" + DefaultMemoryFilePath);
        }

        /// <summary>
        /// Reading the network's memory from the memory folder in one pass
        /// (the file is created from the clear memory if it does not exist yet)
        /// </summary>
        internal static NetworkMemory ReadNetworkMemory(string memoryPath)
        {
            return ReadMemoryFile(GetNetworkMemoryPath(memoryPath));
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

                    string[] readedLine = line.Split(' ');

                    if (readedLine.Length < 4 ||
                        !TryParseIndex(readedLine[0], "layer_", out int layerNumber) ||
                        !TryParseIndex(readedLine[1], "neuron_", out int neuronNumber) ||
                        !double.TryParse(readedLine[2], NumberStyles.Float, FileNumberCulture, out double offsetValue) ||
                        !double.TryParse(readedLine[3], NumberStyles.Float, FileNumberCulture, out double offsetWeight))
                    {
                        throw new InvalidDataException($"Memory file \"{fullMemoryPath}\", line {lineNumber}: wrong format of a neuron's memory!");
                    }

                    double[] weights = new double[readedLine.Length - 4];

                    for (int i = 0; i < weights.Length; i++)
                    {
                        if (!double.TryParse(readedLine[i + 4], NumberStyles.Float, FileNumberCulture, out weights[i]))
                        {
                            throw new InvalidDataException($"Memory file \"{fullMemoryPath}\", line {lineNumber}: wrong weight value \"{readedLine[i + 4]}\"!");
                        }
                    }

                    memory.Add(layerNumber, neuronNumber, new NeuronMemory(offsetValue, offsetWeight, weights));
                }

                return memory;
            }
        }

        private static NetworkStructure ParseMemoryMetadata(string line, string fullMemoryPath)
        {
            string[] readedLine = line?.Split(' ');

            // As in MemoryChecker.IsFileNotCorrupted, every line must have at least two values:
            if (readedLine == null || readedLine.Length < 2)
            {
                throw new InvalidDataException($"Memory file \"{fullMemoryPath}\" has no network metadata!");
            }

            int[] values = new int[readedLine.Length];

            for (int i = 0; i < readedLine.Length; i++)
            {
                if (!int.TryParse(readedLine[i], NumberStyles.None, CultureInfo.InvariantCulture, out values[i]))
                {
                    throw new InvalidDataException($"Memory file \"{fullMemoryPath}\": wrong network metadata!");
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
        /// Used in saving method for preparing memory files to saving procedure
        /// </summary>
        /// <param name="path"></param>
        /// <param name="networkStructure"></param>
        public static void PrepareToSaveMemory(string path, NetworkStructure networkStructure)
        {
            try
            {
                File.Delete(path);
            }
            catch { }

            WriteNetworkMetadata(networkStructure, path);
        }

        private static void WriteNetworkMetadata(NetworkStructure networkStructure, string path)
        {
            // Запись мета данных в начало файла памяти:
            using (StreamWriter fileWriter = new StreamWriter(path))
            {
                fileWriter.Write(networkStructure.InputVectorLength);

                for (int i = 0; i < networkStructure.NeuronsByLayers.Length; i++)
                {
                    fileWriter.Write(" " + networkStructure.NeuronsByLayers[i]);
                }

                fileWriter.WriteLine();
            }
        }

        /// <summary>
        /// Main method of saving memory
        /// </summary>
        /// <param name="layerNumber"></param>
        /// <param name="neuronNumber"></param>
        /// <param name="weights"></param>
        /// <param name="path"></param>
        public static void SaveMemory(int layerNumber, int neuronNumber, double[] weights, double offsetValue, double offsetWeight, string path)
        {
            using (StreamWriter fileWriter = new StreamWriter(path, true))
            {
                fileWriter.Write("layer_{0} neuron_{1} {2} {3}", layerNumber, neuronNumber, 
                                                                 offsetValue.ToString().Replace('.', ','),
                                                                 offsetWeight.ToString().Replace('.', ','));

                for (int i = 0; i < weights.Length; i++)
                {
                    fileWriter.Write(" " + weights[i].ToString().Replace('.',','));
                }

                fileWriter.WriteLine("");
            }
        }

        /// <summary>
        /// Saving memory from textList memory-model
        /// </summary>
        /// <param name="memoryInTextList"></param>
        public static void SaveMemoryFromModel(NetworkStructure networkStructure, List<string> memoryInTextList, string destinationMemoryFilePath)
        {
            WriteNetworkMetadata(networkStructure, destinationMemoryFilePath);

            using(StreamWriter fileWriter = new StreamWriter(destinationMemoryFilePath, true))
            {
                for (int i = 0; i < memoryInTextList.Count; i++)
                {
                    fileWriter.WriteLine(memoryInTextList[i]);
                }
            }
        }

        /// <summary>
        /// Saving memory from network's weights and structure
        /// </summary>
        /// <param name="weights"></param>
        /// <param name="networkStructure"></param>
        public static void SaveMemoryFromWeightsAndStructure(List<double> weights, NetworkStructure networkStructure)
        {
            WriteNetworkMetadata(networkStructure, MemoryFolderPath + "//memory.txt");
            int index = 0;

            double offsetValue = 0.5;
            double offsetWeight = -1;

            using (StreamWriter fileWriter = new StreamWriter(MemoryFolderPath + "//memory.txt", true))
            {
                // Save the first layer:
                for (int i = 0; i < networkStructure.NeuronsByLayers[0]; i++)
                {
                    fileWriter.Write("layer_0 neuron_{0} {1} {2}",
                                                        i,
                                                        offsetValue.ToString().Replace('.', ','),
                                                        offsetWeight.ToString().Replace('.', ','));

                    for (int k = 0; k < networkStructure.InputVectorLength; k++)
                    {
                        fileWriter.Write(" " + weights[index].ToString().Replace('.', ','));
                        index++;
                    }

                    fileWriter.WriteLine();
                }

                // Save the other layers:
                for (int i = 1; i < networkStructure.NeuronsByLayers.Length; i++)
                {
                    for (int k = 0; k < networkStructure.NeuronsByLayers[i]; k++)
                    {
                        fileWriter.Write("layer_{0} neuron_{1} {2} {3}",
                                                                        i,
                                                                        k,
                                                                        offsetValue.ToString().Replace('.', ','),
                                                                        offsetWeight.ToString().Replace('.', ','));

                        for (int j = 0; j < networkStructure.NeuronsByLayers[i - 1]; j++)
                        {
                            fileWriter.Write(" " + weights[index].ToString().Replace('.', ','));
                            index++;
                        }

                        fileWriter.WriteLine();
                    }
                }
            }
        }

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
                            memoryWeights.Add(double.Parse(readedLine[i], FileNumberCulture));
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
                Logger.LogError(ErrorType.SetMissing, filePath + "is missing!");
                return null;
            }

            var vectors = new List<TrainObject>();
            using (StreamReader fileReader = new StreamReader(filePath, Encoding.Default))
            {
                while (!fileReader.EndOfStream)
                {
                    string[] readedData = fileReader.ReadLine().Split(' ');

                    // Check for space in the last position:
                    int additionalSpaceIndex = readedData[readedData.Length - 1] == "" ? 1 : 0;

                    var inputVector = new double[readedData.Length - 1 - additionalSpaceIndex];

                    for (int i = 0; i < readedData.Length - 1 - additionalSpaceIndex; i++)
                    {
                        inputVector[i] = double.Parse(readedData[i + 1], FileNumberCulture);
                    }

                    vectors.Add(new TrainObject(readedData[0], inputVector));
                }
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
            var inputSetFull = LoadTrainingSets(pathInputSets);
            var outputSetFull = LoadTrainingSets(pathOutputSets);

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
                inputSets = LoadTrainingSets(trainingConfig.InputDatasetFilename);
                outputSets = LoadTrainingSets(trainingConfig.OutputDatasetFilename);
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
        /// Loading all rows of a dataset file
        /// </summary>
        /// <param name="path"></param>
        /// <returns></returns>
        public static List<double[]> LoadTrainingDataset(string path)
        {
            return LoadTrainingSets(path);
        }

        private static List<double[]> LoadTrainingSets(string path)
        {
            var sets = new List<double[]>();

            using (var fileReader = new StreamReader(path))
            {
                while (!fileReader.EndOfStream)
                {
                    string[] readedLine = fileReader.ReadLine().Trim().Split(' ');
                    double[] set = new double[readedLine.Length];

                    for (int i = 0; i < readedLine.Length; i++)
                    {
                        set[i] = double.Parse(readedLine[i], FileNumberCulture);
                    }

                    sets.Add(set);
                }
            }

            return sets;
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
