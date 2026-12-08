using System;
using System.Collections.Generic;
using System.IO;
using NN.Eva.Core.ResilientPropagation.ActivationFunctions;
using NN.Eva.Models;
using NN.Eva.Services;

namespace NN.Eva.Core
{
    /// <summary>
    /// The one model of the network's parameters shared by BProp (NeuralNetwork), RProp (NeuralNetworkRProp,
    /// MultiThreadNeuralNetworkRProp) and the genetic algorithm (chromosome, NeuralNetworkGeneticAlg):
    /// a matrix of weights and a vector of biases of every layer.
    /// Every algorithm is created from it and exports its trained network into it; the memory file, the chromosome
    /// and the forward pass of a neuron are defined here once. Before, every algorithm read and wrote the memory itself,
    /// and the trained network went from RProp and the genetic algorithm to BProp only through memory.txt
    /// </summary>
    internal sealed class NetworkParameters
    {
        /// <param name="weights">Weights [layer][neuron][input]; the arrays are taken, not copied</param>
        /// <param name="biases">Biases [layer][neuron]; the arrays are taken, not copied</param>
        /// <exception cref="ArgumentException">The arrays do not form a network: no layers, a layer without neurons,
        /// weights of a neuron do not match the inputs of its layer, biases do not match the neurons</exception>
        public NetworkParameters(int inputVectorLength, double[][][] weights, double[][] biases)
        {
            if (inputVectorLength <= 0)
            {
                throw new ArgumentOutOfRangeException(nameof(inputVectorLength), inputVectorLength, "The input vector length must be positive.");
            }

            if (weights == null || biases == null || weights.Length == 0 || weights.Length != biases.Length)
            {
                throw new ArgumentException("The network must have at least one layer, every layer - its weights and biases.");
            }

            int inputsCount = inputVectorLength;

            for (int layer = 0; layer < weights.Length; layer++)
            {
                if (weights[layer] == null || biases[layer] == null || weights[layer].Length == 0 ||
                    weights[layer].Length != biases[layer].Length)
                {
                    throw new ArgumentException($"Layer {layer} must have at least one neuron and a bias of every neuron.");
                }

                for (int neuron = 0; neuron < weights[layer].Length; neuron++)
                {
                    if (weights[layer][neuron] == null || weights[layer][neuron].Length != inputsCount)
                    {
                        throw new ArgumentException($"Layer {layer} neuron {neuron} must have {inputsCount} weights " +
                                                    $"(one per input of the layer).");
                    }
                }

                inputsCount = weights[layer].Length;
            }

            InputVectorLength = inputVectorLength;
            Weights = weights;
            Biases = biases;
        }

        public int InputVectorLength { get; }

        /// <summary>
        /// Weights [layer][neuron][input]
        /// </summary>
        public double[][][] Weights { get; }

        /// <summary>
        /// Biases [layer][neuron]: z = w·x + b
        /// </summary>
        public double[][] Biases { get; }

        public int LayersCount => Weights.Length;

        public int[] NeuronsByLayers
        {
            get
            {
                int[] neuronsByLayers = new int[Weights.Length];

                for (int i = 0; i < neuronsByLayers.Length; i++)
                {
                    neuronsByLayers[i] = Weights[i].Length;
                }

                return neuronsByLayers;
            }
        }

        /// <summary>
        /// Count of inputs of the layer: the input vector length for the first layer, otherwise the neurons of the previous one
        /// </summary>
        public static int GetInputsCount(NetworkStructure networkStructure, int layer)
        {
            return layer == 0 ? networkStructure.InputVectorLength : networkStructure.NeuronsByLayers[layer - 1];
        }

        #region Forward pass

        /// <summary>
        /// Output of a neuron: f(w·x + b). The only implementation of the forward pass of a neuron:
        /// BProp, RProp (one and several threads) and the genetic algorithm compute it here,
        /// so they give the same answers for the same parameters
        /// </summary>
        public static double ComputeNeuron(IActivationFunction function, double[] weights, double bias, double[] input)
        {
            double sum = 0;

            for (int i = 0; i < weights.Length; i++)
            {
                sum += weights[i] * input[i];
            }

            return function.ActivationFunction(sum + bias);
        }

        /// <summary>
        /// Output of the network (for the tests and the algorithms that have no network objects)
        /// </summary>
        public double[] Compute(IActivationFunction function, double[] input)
        {
            double[] current = input;

            for (int layer = 0; layer < Weights.Length; layer++)
            {
                double[] output = new double[Weights[layer].Length];

                for (int neuron = 0; neuron < output.Length; neuron++)
                {
                    output[neuron] = ComputeNeuron(function, Weights[layer][neuron], Biases[layer][neuron], current);
                }

                current = output;
            }

            return current;
        }

        #endregion

        #region Memory file

        /// <summary>
        /// Parameters from the memory: the bias is offsetValue · offsetWeight (as all algorithms read it).
        /// The arrays are copied: networks created from one memory object are independent
        /// </summary>
        /// <exception cref="InvalidDataException">The memory does not match the structure: another metadata,
        /// a missing or duplicated neuron, a wrong count of weights</exception>
        public static NetworkParameters FromMemory(NetworkMemory memory, NetworkStructure networkStructure)
        {
            MemoryChecker.CheckMatches(memory, networkStructure);

            int layersCount = networkStructure.NeuronsByLayers.Length;
            double[][][] weights = new double[layersCount][][];
            double[][] biases = new double[layersCount][];

            for (int layer = 0; layer < layersCount; layer++)
            {
                int neuronsCount = networkStructure.NeuronsByLayers[layer];

                weights[layer] = new double[neuronsCount][];
                biases[layer] = new double[neuronsCount];

                for (int neuron = 0; neuron < neuronsCount; neuron++)
                {
                    ReadNeuron(memory, layer, neuron, GetInputsCount(networkStructure, layer),
                               out weights[layer][neuron], out biases[layer][neuron]);
                }
            }

            return new NetworkParameters(networkStructure.InputVectorLength, weights, biases);
        }

        /// <summary>
        /// Weights (a copy) and bias of one neuron of the memory
        /// </summary>
        /// <exception cref="InvalidDataException">The neuron is missing or has another count of weights</exception>
        public static void ReadNeuron(NetworkMemory memory, int layer, int neuron, int inputsCount, out double[] weights, out double bias)
        {
            NeuronMemory neuronMemory = memory.GetNeuron(layer, neuron);

            if (neuronMemory.Weights.Length != inputsCount)
            {
                throw new InvalidDataException($"Memory file \"{memory.Path}\": layer_{layer} neuron_{neuron} has {neuronMemory.Weights.Length} weights, " +
                                               $"the layer has {inputsCount} inputs.");
            }

            weights = (double[])neuronMemory.Weights.Clone();
            bias = neuronMemory.OffsetValue * neuronMemory.OffsetWeight;
        }

        /// <summary>
        /// Saving the memory file: the metadata of these parameters, then a line per neuron
        /// with the bias b as offsetValue = 1, offsetWeight = b. The file is written atomically,
        /// the previous version is kept as "{path}.bak" (see FileManager.WriteMemoryFile)
        /// </summary>
        public void Save(string path)
        {
            FileManager.WriteMemoryFile(path, Write);
        }

        private void Write(TextWriter fileWriter)
        {
            FileManager.WriteNetworkMetadata(fileWriter, InputVectorLength, NeuronsByLayers);

            for (int layer = 0; layer < Weights.Length; layer++)
            {
                for (int neuron = 0; neuron < Weights[layer].Length; neuron++)
                {
                    FileManager.WriteNeuron(fileWriter, layer, neuron, Weights[layer][neuron], Neuron.BiasOffsetValue, Biases[layer][neuron]);
                }
            }
        }

        #endregion

        #region Vector of parameters (chromosome)

        /// <summary>
        /// All parameters in one vector: the weights of all neurons (layer by layer, neuron by neuron),
        /// then the biases of all neurons in the same order. The genetic algorithm works with this vector
        /// </summary>
        public List<double> ToVector()
        {
            var vector = new List<double>(GetVectorLength(InputVectorLength, NeuronsByLayers));

            foreach (double[][] layerWeights in Weights)
            {
                foreach (double[] neuronWeights in layerWeights)
                {
                    vector.AddRange(neuronWeights);
                }
            }

            foreach (double[] layerBiases in Biases)
            {
                vector.AddRange(layerBiases);
            }

            return vector;
        }

        /// <summary>
        /// Parameters from a vector of ToVector
        /// </summary>
        /// <exception cref="ArgumentException">The length of the vector does not match the structure</exception>
        public static NetworkParameters FromVector(IReadOnlyList<double> vector, NetworkStructure networkStructure)
        {
            int expectedLength = GetVectorLength(networkStructure.InputVectorLength, networkStructure.NeuronsByLayers);

            if (vector.Count != expectedLength)
            {
                throw new ArgumentException($"The chromosome has {vector.Count} values, the network structure requires " +
                                            $"{expectedLength} (weights and biases).", nameof(vector));
            }

            int layersCount = networkStructure.NeuronsByLayers.Length;
            double[][][] weights = new double[layersCount][][];
            double[][] biases = new double[layersCount][];

            int index = 0;

            for (int layer = 0; layer < layersCount; layer++)
            {
                int inputsCount = GetInputsCount(networkStructure, layer);
                weights[layer] = new double[networkStructure.NeuronsByLayers[layer]][];

                for (int neuron = 0; neuron < weights[layer].Length; neuron++)
                {
                    double[] neuronWeights = new double[inputsCount];

                    for (int i = 0; i < inputsCount; i++)
                    {
                        neuronWeights[i] = vector[index++];
                    }

                    weights[layer][neuron] = neuronWeights;
                }
            }

            for (int layer = 0; layer < layersCount; layer++)
            {
                biases[layer] = new double[networkStructure.NeuronsByLayers[layer]];

                for (int neuron = 0; neuron < biases[layer].Length; neuron++)
                {
                    biases[layer][neuron] = vector[index++];
                }
            }

            return new NetworkParameters(networkStructure.InputVectorLength, weights, biases);
        }

        /// <summary>
        /// Count of weights of the network
        /// </summary>
        public static int GetWeightsCount(int inputVectorLength, int[] neuronsByLayers)
        {
            int count = 0;
            int inputsCount = inputVectorLength;

            foreach (int neuronsCount in neuronsByLayers)
            {
                count += neuronsCount * inputsCount;
                inputsCount = neuronsCount;
            }

            return count;
        }

        /// <summary>
        /// Length of the vector of parameters: all weights and all biases
        /// </summary>
        public static int GetVectorLength(int inputVectorLength, int[] neuronsByLayers)
        {
            int biasesCount = 0;

            foreach (int neuronsCount in neuronsByLayers)
            {
                biasesCount += neuronsCount;
            }

            return GetWeightsCount(inputVectorLength, neuronsByLayers) + biasesCount;
        }

        #endregion

        /// <summary>
        /// Whether the parameters have the shape of the structure (input vector length and neurons of every layer)
        /// </summary>
        public bool Matches(NetworkStructure networkStructure)
        {
            if (networkStructure?.NeuronsByLayers == null ||
                networkStructure.InputVectorLength != InputVectorLength ||
                networkStructure.NeuronsByLayers.Length != Weights.Length)
            {
                return false;
            }

            for (int layer = 0; layer < Weights.Length; layer++)
            {
                if (networkStructure.NeuronsByLayers[layer] != Weights[layer].Length)
                {
                    return false;
                }
            }

            return true;
        }

        /// <exception cref="ArgumentException">The parameters do not have the shape of the structure</exception>
        public void CheckMatches(NetworkStructure networkStructure)
        {
            if (!Matches(networkStructure))
            {
                throw new ArgumentException($"The network has the input vector length {InputVectorLength} and layers [{string.Join(", ", NeuronsByLayers)}], " +
                                            $"the network structure requires {networkStructure?.InputVectorLength} and " +
                                            $"[{string.Join(", ", networkStructure?.NeuronsByLayers ?? Array.Empty<int>())}].", nameof(networkStructure));
            }
        }
    }
}
