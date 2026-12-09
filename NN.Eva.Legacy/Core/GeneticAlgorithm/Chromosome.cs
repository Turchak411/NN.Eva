using System;
using System.Collections.Generic;
using System.Linq;
using NN.Eva.Models;
using NN.Eva.Services;
using NN.Eva.Services.WeightsGenerator;

namespace NN.Eva.Core.GeneticAlgorithm
{
    /// <summary>
    /// Chromosome of the genetic algorithm - all parameters of the network in one vector (NetworkParameters.ToVector):
    /// the weights of all neurons (layer by layer, neuron by neuron, as before), then the biases of all neurons
    /// in the same order. Before, the chromosome had only the weights: the bias was the constant 0.5 · (-1),
    /// and saving the best network overwrote the biases trained by BProp or RProp.
    /// The memory file is read and written by NetworkParameters, as for BProp and RProp
    /// </summary>
    internal static class Chromosome
    {
        public static int WeightsCount(NetworkStructure networkStructure)
        {
            return NetworkParameters.GetWeightsCount(networkStructure.InputVectorLength, networkStructure.NeuronsByLayers);
        }

        public static int Length(NetworkStructure networkStructure)
        {
            return NetworkParameters.GetVectorLength(networkStructure.InputVectorLength, networkStructure.NeuronsByLayers);
        }

        /// <summary>
        /// Chromosome of the network in the memory; the bias is offsetValue · offsetWeight, as in BProp and RProp
        /// </summary>
        /// <exception cref="System.IO.InvalidDataException">The memory does not match the structure</exception>
        public static List<double> FromMemory(NetworkMemory memory, NetworkStructure networkStructure)
        {
            return NetworkParameters.FromMemory(memory, networkStructure).ToVector();
        }

        /// <summary>
        /// Chromosome of the network in the memory file
        /// </summary>
        /// <exception cref="System.IO.InvalidDataException">The file does not match the format or the structure</exception>
        public static List<double> Load(string memoryPath, NetworkStructure networkStructure)
        {
            return FromMemory(FileManager.ReadMemoryFile(memoryPath), networkStructure);
        }

        /// <summary>
        /// Saving the chromosome as a memory file; the bias b is saved as offsetValue = 1, offsetWeight = b (as BProp and RProp save it)
        /// </summary>
        public static void Save(List<double> chromosome, NetworkStructure networkStructure, string destinationMemoryFilePath)
        {
            NetworkParameters.FromVector(chromosome, networkStructure).Save(destinationMemoryFilePath);
        }

        /// <summary>
        /// Random chromosome: weights as in the clear memory, biases from the same range
        /// </summary>
        public static List<double> GenerateRandom(NetworkStructure networkStructure, Random rnd)
        {
            List<double> chromosome = new ServiceWeightsGenerator().GenerateMemoryWeights(networkStructure, rnd);

            int biasesCount = networkStructure.NeuronsByLayers.Sum();

            for (int i = 0; i < biasesCount; i++)
            {
                chromosome.Add(rnd.NextDouble() - 0.5);
            }

            return chromosome;
        }

        /// <exception cref="ArgumentException">The length of the chromosome does not match the structure</exception>
        public static void CheckLength(List<double> chromosome, NetworkStructure networkStructure)
        {
            if (chromosome.Count != Length(networkStructure))
            {
                throw new ArgumentException($"The chromosome has {chromosome.Count} values, the network structure requires " +
                                            $"{Length(networkStructure)} (weights and biases).", nameof(chromosome));
            }
        }
    }
}
