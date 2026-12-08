using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using NN.Eva.Models;
using NN.Eva.Services;
using NN.Eva.Services.WeightsGenerator;

namespace NN.Eva.Core.GeneticAlgorithm
{
    /// <summary>
    /// Chromosome of the genetic algorithm - all parameters of the network in one vector:
    /// the weights of all neurons (layer by layer, neuron by neuron, as before), then the biases of all neurons
    /// in the same order. Before, the chromosome had only the weights: the bias was the constant 0.5 · (-1),
    /// and saving the best network overwrote the biases trained by BProp or RProp
    /// </summary>
    internal static class Chromosome
    {
        public static int WeightsCount(NetworkStructure networkStructure)
        {
            int count = 0;

            for (int i = 0; i < networkStructure.NeuronsByLayers.Length; i++)
            {
                int inputsCount = i == 0 ? networkStructure.InputVectorLength : networkStructure.NeuronsByLayers[i - 1];
                count += networkStructure.NeuronsByLayers[i] * inputsCount;
            }

            return count;
        }

        public static int Length(NetworkStructure networkStructure)
        {
            return WeightsCount(networkStructure) + networkStructure.NeuronsByLayers.Sum();
        }

        /// <summary>
        /// Chromosome of the network in the memory; the bias is offsetValue · offsetWeight, as in BProp and RProp
        /// </summary>
        public static List<double> FromMemory(NetworkMemory memory, NetworkStructure networkStructure)
        {
            var weights = new List<double>(Length(networkStructure));
            var biases = new List<double>(networkStructure.NeuronsByLayers.Sum());

            for (int i = 0; i < networkStructure.NeuronsByLayers.Length; i++)
            {
                int inputsCount = i == 0 ? networkStructure.InputVectorLength : networkStructure.NeuronsByLayers[i - 1];

                for (int k = 0; k < networkStructure.NeuronsByLayers[i]; k++)
                {
                    NeuronMemory neuronMemory = memory.GetNeuron(i, k);

                    if (neuronMemory.Weights.Length != inputsCount)
                    {
                        throw new InvalidDataException($"Memory file \"{memory.Path}\": layer_{i} neuron_{k} has {neuronMemory.Weights.Length} weights, " +
                                                       $"the network structure requires {inputsCount}.");
                    }

                    weights.AddRange(neuronMemory.Weights);
                    biases.Add(neuronMemory.OffsetValue * neuronMemory.OffsetWeight);
                }
            }

            weights.AddRange(biases);

            return weights;
        }

        /// <summary>
        /// Chromosome of the network in the memory file
        /// </summary>
        /// <exception cref="InvalidDataException">The file does not match the format or the structure</exception>
        public static List<double> Load(string memoryPath, NetworkStructure networkStructure)
        {
            return FromMemory(FileManager.ReadMemoryFile(memoryPath), networkStructure);
        }

        /// <summary>
        /// Saving the chromosome as a memory file; the bias b is saved as offsetValue = 1, offsetWeight = b (as BProp and RProp save it)
        /// </summary>
        public static void Save(List<double> chromosome, NetworkStructure networkStructure, string destinationMemoryFilePath)
        {
            CheckLength(chromosome, networkStructure);

            int weightIndex = 0;
            int biasIndex = WeightsCount(networkStructure);

            // Atomically, as BProp and RProp save the memory (see FileManager.WriteMemoryFile):
            FileManager.WriteMemoryFile(destinationMemoryFilePath, fileWriter =>
            {
                FileManager.WriteNetworkMetadata(fileWriter, networkStructure.InputVectorLength, networkStructure.NeuronsByLayers);

                for (int i = 0; i < networkStructure.NeuronsByLayers.Length; i++)
                {
                    int inputsCount = i == 0 ? networkStructure.InputVectorLength : networkStructure.NeuronsByLayers[i - 1];

                    for (int k = 0; k < networkStructure.NeuronsByLayers[i]; k++)
                    {
                        FileManager.WriteNeuronMetadata(fileWriter, i, k, Neuron.BiasOffsetValue, chromosome[biasIndex]);
                        biasIndex++;

                        for (int j = 0; j < inputsCount; j++)
                        {
                            FileManager.WriteMemoryValue(fileWriter, chromosome[weightIndex]);
                            weightIndex++;
                        }

                        fileWriter.WriteLine();
                    }
                }
            });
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
