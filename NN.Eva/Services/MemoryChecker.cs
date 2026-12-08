using System;
using System.IO;
using NN.Eva.Models;

namespace NN.Eva.Services
{
    public class MemoryChecker
    {
        /// <summary>
        /// Проверка памяти на отсутствие повреждений и соответствие метадаты памяти загружаемой структуре.
        /// Now the same full check as IsValid: before, only the metadata and the count of values in every line were checked
        /// </summary>
        /// <param name="memoryPath"></param>
        /// <param name="networkStructure">Structure to check; null - the structure from the file's metadata</param>
        /// <returns>Validity of memory</returns>
        public bool IsValidQuickCheck(string memoryPath, NetworkStructure networkStructure)
        {
            return IsValid(memoryPath, networkStructure);
        }

        /// <summary>
        /// Проверка памяти на отсутствие повреждений: the file matches the format and has exactly one line
        /// with the right count of weights for every neuron of the structure in its own metadata.
        /// Before, only "at least two values in every line" was checked, and an empty file was not corrupted
        /// </summary>
        /// <param name="memoryPath"></param>
        /// <returns>Validity of memory</returns>
        public bool IsFileNotCorrupted(string memoryPath)
        {
            return IsValid(memoryPath, null);
        }

        /// <summary>
        /// Read the network's metadata
        /// </summary>
        /// <param name="path"></param>
        /// <returns></returns>
        /// <exception cref="InvalidDataException">The file is empty or its first line is not the metadata
        /// (before, an empty file gave NullReferenceException, a wrong number - FormatException)</exception>
        public NetworkStructure ReadNetworkMetadata(string path)
        {
            return FileManager.ReadMemoryMetadata(path);
        }

        /// <summary>
        /// Equality of the input vector lengths and the neurons counts of all layers; null is equal only to null
        /// </summary>
        private static bool NetworkStructureModelsEquals(NetworkStructure networkStructure0,
                                                         NetworkStructure networkStructure1)
        {
            if (ReferenceEquals(networkStructure0, networkStructure1))
            {
                return true;
            }

            if (networkStructure0?.NeuronsByLayers == null || networkStructure1?.NeuronsByLayers == null)
            {
                return false;
            }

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
        /// <param name="networkStructure">Structure to check; null - the structure from the file's metadata</param>
        /// <returns>Validity of memory</returns>
        public bool IsValid(string memoryPath, NetworkStructure networkStructure)
        {
            NetworkMemory memory;

            // The file is read once; a damaged file (wrong format or numbers) or a file that can't be read is invalid:
            try
            {
                memory = FileManager.ReadMemoryFile(memoryPath);
            }
            catch (Exception ex) when (IsReadingError(ex))
            {
                return false;
            }

            return IsValid(memory, networkStructure);
        }

        private static bool IsReadingError(Exception ex)
        {
            return ex is InvalidDataException || ex is IOException || ex is UnauthorizedAccessException ||
                   ex is ArgumentException || ex is NotSupportedException;
        }

        /// <summary>
        /// Full check of the network's memory file with the reason of a failure:
        /// the file exists, can be read and matches the structure neuron by neuron
        /// (before, its size was also compared with the clear memory: a valid memory could fail that check)
        /// </summary>
        /// <param name="memoryFilePath"></param>
        /// <param name="networkStructure">Structure to check; null - the structure from the file's metadata</param>
        /// <returns>Why the memory is invalid; null - the memory is valid</returns>
        internal static string FindMemoryProblem(string memoryFilePath, NetworkStructure networkStructure)
        {
            if (!File.Exists(memoryFilePath))
            {
                return $"\"{memoryFilePath}\" is not found.";
            }

            try
            {
                return FindProblem(FileManager.ReadMemoryFile(memoryFilePath), networkStructure);
            }
            catch (Exception ex) when (IsReadingError(ex))
            {
                return $"\"{memoryFilePath}\" can't be read: {ex.Message}";
            }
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
        internal static bool IsValid(NetworkMemory memory, NetworkStructure networkStructure)
        {
            return FindProblem(memory, networkStructure) == null;
        }

        /// <summary>
        /// Checking memory before a network is built from it
        /// </summary>
        /// <exception cref="InvalidDataException">The memory does not match the structure; the message says where</exception>
        internal static void CheckMatches(NetworkMemory memory, NetworkStructure networkStructure)
        {
            string problem = FindProblem(memory, networkStructure);

            if (problem != null)
            {
                throw new InvalidDataException(problem);
            }
        }

        /// <summary>
        /// Why the memory does not match the structure; null - it matches
        /// </summary>
        /// <param name="memory"></param>
        /// <param name="networkStructure">Structure to check; null - the structure from the memory's metadata</param>
        internal static string FindProblem(NetworkMemory memory, NetworkStructure networkStructure)
        {
            networkStructure = networkStructure ?? memory.Metadata;

            if (networkStructure.NeuronsByLayers == null)
            {
                return "The network structure has no layers (NeuronsByLayers is null).";
            }

            if (!NetworkStructureModelsEquals(memory.Metadata, networkStructure))
            {
                return $"\"{memory.Path}\" is saved for another network structure: " +
                       $"{DescribeStructure(memory.Metadata)} instead of {DescribeStructure(networkStructure)} " +
                       "(input vector length and neurons count of every layer).";
            }

            int neuronsCount = 0;

            for (int layerNumber = 0; layerNumber < networkStructure.NeuronsByLayers.Length; layerNumber++)
            {
                int inputsCount = layerNumber == 0
                    ? networkStructure.InputVectorLength
                    : networkStructure.NeuronsByLayers[layerNumber - 1];

                for (int neuronNumber = 0; neuronNumber < networkStructure.NeuronsByLayers[layerNumber]; neuronNumber++)
                {
                    if (!memory.TryGetNeuron(layerNumber, neuronNumber, out NeuronMemory neuronMemory))
                    {
                        return $"\"{memory.Path}\" has no memory of layer_{layerNumber} neuron_{neuronNumber}.";
                    }

                    if (neuronMemory.Weights.Length != inputsCount)
                    {
                        return $"\"{memory.Path}\": layer_{layerNumber} neuron_{neuronNumber} has {neuronMemory.Weights.Length} weights, " +
                               $"the network structure {DescribeStructure(networkStructure)} requires {inputsCount}.";
                    }

                    neuronsCount++;
                }
            }

            // No duplicated lines and no neurons outside of the structure:
            if (memory.NeuronLinesCount != neuronsCount)
            {
                return $"\"{memory.Path}\" has {memory.NeuronLinesCount} neuron lines, the network structure " +
                       $"{DescribeStructure(networkStructure)} has {neuronsCount} neurons (duplicated lines or neurons outside of the structure).";
            }

            return null;
        }
    }
}
