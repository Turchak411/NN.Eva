using System.Collections.Generic;
using System.IO;

namespace NN.Eva.Models
{
    /// <summary>
    /// Memory of one neuron: offset value, offset weight and input weights
    /// </summary>
    internal sealed class NeuronMemory
    {
        public NeuronMemory(double offsetValue, double offsetWeight, double[] weights)
        {
            OffsetValue = offsetValue;
            OffsetWeight = offsetWeight;
            Weights = weights;
        }

        public double OffsetValue { get; }

        public double OffsetWeight { get; }

        public double[] Weights { get; }
    }

    /// <summary>
    /// Whole memory file read in one pass: metadata and memory of every neuron
    /// </summary>
    internal sealed class NetworkMemory
    {
        private readonly Dictionary<long, NeuronMemory> _neurons = new Dictionary<long, NeuronMemory>();

        public NetworkMemory(string path, NetworkStructure metadata)
        {
            Path = path;
            Metadata = metadata;
        }

        /// <summary>
        /// Path of the memory file (for error messages)
        /// </summary>
        public string Path { get; }

        /// <summary>
        /// Network structure from the first line of the memory file
        /// </summary>
        public NetworkStructure Metadata { get; }

        /// <summary>
        /// Count of neuron lines in the file (duplicates included)
        /// </summary>
        public int NeuronLinesCount { get; private set; }

        /// <summary>
        /// Adding a neuron's memory; as before, the first line of a neuron wins
        /// </summary>
        public void Add(int layerNumber, int neuronNumber, NeuronMemory neuronMemory)
        {
            NeuronLinesCount++;

            long key = GetKey(layerNumber, neuronNumber);

            if (!_neurons.ContainsKey(key))
            {
                _neurons.Add(key, neuronMemory);
            }
        }

        public bool TryGetNeuron(int layerNumber, int neuronNumber, out NeuronMemory neuronMemory)
        {
            return _neurons.TryGetValue(GetKey(layerNumber, neuronNumber), out neuronMemory);
        }

        public NeuronMemory GetNeuron(int layerNumber, int neuronNumber)
        {
            if (!TryGetNeuron(layerNumber, neuronNumber, out NeuronMemory neuronMemory))
            {
                throw new InvalidDataException($"Memory file \"{Path}\" has no memory of layer_{layerNumber} neuron_{neuronNumber}!");
            }

            return neuronMemory;
        }

        private static long GetKey(int layerNumber, int neuronNumber)
        {
            return ((long)layerNumber << 32) | (uint)neuronNumber;
        }
    }
}
