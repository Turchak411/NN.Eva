using System;
using System.IO;
using NN.Eva.Models;

namespace NN.Eva.Services
{
    public class MemoryChecker
    {
        /// <summary>
        /// Быстрая проверка памяти на отсутсвие повреждений при прошлой записи
        /// и соответствия метадаты памяти загружаемойструктуре
        /// </summary>
        /// <param name="memoryPath"></param>
        /// <param name="networkStructure"></param>
        /// <returns>Validity of memory after quick check</returns>
        public bool IsValidQuickCheck(string memoryPath, NetworkStructure networkStructure)
        {
            return IsFileNotCorrupted(memoryPath) && IsMetaDataEquals(memoryPath, networkStructure);
        }

        /// <summary>
        /// Быстрая проверка памяти на отсутствие повреждений при прошлой записи
        /// </summary>
        /// <param name="memoryPath"></param>
        /// <returns>Validity of memory after quick file check</returns>
        public bool IsFileNotCorrupted(string memoryPath)
        {
            try
            {
                using (StreamReader fileReader = new StreamReader(memoryPath))
                {
                    while (!fileReader.EndOfStream)
                    {
                        if (fileReader.ReadLine().Split(' ').Length < 2)
                        {
                            return false;
                        }
                    }
                }
            }
            catch
            {
                return false;
            }

            return true;
        }

        private bool IsMetaDataEquals(string memoryPath, NetworkStructure networkStructure)
        {
            NetworkStructure readedNetworkStructure = ReadNetworkMetadata(memoryPath);

            return NetworkStructureModelsEquals(readedNetworkStructure, networkStructure);
        }

        /// <summary>
        /// Read the network's metadata
        /// </summary>
        /// <param name="path"></param>
        /// <returns></returns>
        public NetworkStructure ReadNetworkMetadata(string path)
        {
            using (StreamReader fileReader = new StreamReader(path))
            {
                string[] readedLine = fileReader.ReadLine().Split(' ');

                NetworkStructure networkStructure = new NetworkStructure();
                networkStructure.InputVectorLength = FileNumberFormat.ParseInt(readedLine[0]);
                networkStructure.NeuronsByLayers = new int[readedLine.Length - 1];

                for (int i = 1; i < readedLine.Length; i++)
                {
                    networkStructure.NeuronsByLayers[i - 1] = FileNumberFormat.ParseInt(readedLine[i]);
                }

                return networkStructure;
            }
        }

        private bool NetworkStructureModelsEquals(NetworkStructure networkStructure0,
                                                  NetworkStructure networkStructure1)
        {
            // Checking input vector length equal:
            if (networkStructure0.InputVectorLength != networkStructure1.InputVectorLength)
            {
                return false;
            }

            // Check number of layers equal:
            if (networkStructure0.NeuronsByLayers.Length != networkStructure1.NeuronsByLayers.Length)
            {
                return false;
            }

            for (int i = 0; i < networkStructure0.NeuronsByLayers.Length; i++)
            {
                if (networkStructure0.NeuronsByLayers[i] != networkStructure1.NeuronsByLayers[i])
                {
                    return false;
                }
            }

            return true;
        }

        /// <summary>
        /// Полноценная проверка файла памяти в соответствии с представленной структурой
        /// </summary>
        /// <param name="memoryPath"></param>
        /// <param name="networkStructure"></param>
        /// <returns>Validity of memory</returns>
        public bool IsValid(string memoryPath, NetworkStructure networkStructure)
        {
            NetworkMemory memory;

            // The file is read once; a damaged file (wrong format or numbers) is invalid:
            try
            {
                memory = FileManager.ReadMemoryFile(memoryPath);
            }
            catch
            {
                return false;
            }

            return IsValid(memory, networkStructure);
        }

        /// <summary>
        /// Full check of the network's memory file with the reason of a failure:
        /// the file exists, can be read, matches the structure and its size is close to the clear memory
        /// </summary>
        /// <param name="memoryFilePath"></param>
        /// <param name="networkStructure">Structure to check; null - only a quick check of the file</param>
        /// <param name="memoryLocation">Memory folder with the clear memory to compare the size with</param>
        /// <returns>Why the memory is invalid; null - the memory is valid</returns>
        internal string FindMemoryProblem(string memoryFilePath, NetworkStructure networkStructure, MemoryLocation memoryLocation)
        {
            if (!File.Exists(memoryFilePath))
            {
                return $"\"{memoryFilePath}\" is not found.";
            }

            if (networkStructure == null)
            {
                return IsFileNotCorrupted(memoryFilePath)
                    ? null
                    : $"\"{memoryFilePath}\" is damaged: every line must have at least two values.";
            }

            try
            {
                NetworkMemory memory = FileManager.ReadMemoryFile(memoryFilePath);

                if (!NetworkStructureModelsEquals(memory.Metadata, networkStructure))
                {
                    return $"\"{memoryFilePath}\" is saved for another network structure: " +
                           $"{DescribeStructure(memory.Metadata)} instead of {DescribeStructure(networkStructure)} " +
                           "(input vector length and neurons count of every layer).";
                }

                if (!IsValid(memory, networkStructure))
                {
                    return $"\"{memoryFilePath}\" does not have exactly one line with the right count of weights " +
                           $"for every neuron of the structure {DescribeStructure(networkStructure)}.";
                }

                if (!FileManager.IsMemoryEqualsDefault(memoryLocation, memoryFilePath))
                {
                    return $"\"{memoryFilePath}\" size differs from the clear memory \"{memoryLocation.ClearMemoryFilePath}\" by more than a half.";
                }
            }
            catch (Exception ex) when (ex is InvalidDataException || ex is IOException || ex is UnauthorizedAccessException)
            {
                return $"\"{memoryFilePath}\" can't be read: {ex.Message}";
            }

            return null;
        }

        private static string DescribeStructure(NetworkStructure networkStructure)
        {
            return networkStructure.InputVectorLength + " " + string.Join(" ", networkStructure.NeuronsByLayers);
        }

        /// <summary>
        /// Checking already loaded memory: metadata is equal to the structure,
        /// and there is exactly one line with the right count of weights for every neuron of the structure
        /// </summary>
        /// <param name="memory"></param>
        /// <param name="networkStructure">Structure to check; null - the structure from the memory's metadata</param>
        internal bool IsValid(NetworkMemory memory, NetworkStructure networkStructure)
        {
            networkStructure = networkStructure ?? memory.Metadata;

            if (!NetworkStructureModelsEquals(memory.Metadata, networkStructure))
            {
                return false;
            }

            int neuronsCount = 0;

            for (int layerNumber = 0; layerNumber < networkStructure.NeuronsByLayers.Length; layerNumber++)
            {
                int inputsCount = layerNumber == 0
                    ? networkStructure.InputVectorLength
                    : networkStructure.NeuronsByLayers[layerNumber - 1];

                for (int neuronNumber = 0; neuronNumber < networkStructure.NeuronsByLayers[layerNumber]; neuronNumber++)
                {
                    if (!memory.TryGetNeuron(layerNumber, neuronNumber, out NeuronMemory neuronMemory) ||
                        neuronMemory.Weights.Length != inputsCount)
                    {
                        return false;
                    }

                    neuronsCount++;
                }
            }

            // No duplicated lines and no neurons outside of the structure:
            return memory.NeuronLinesCount == neuronsCount;
        }
    }
}
