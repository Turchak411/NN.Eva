using System;
using System.IO;
using NN.Eva.Models;
using NN.Eva.Services;

namespace NN.Eva.Core.ResilientPropagation.Layers
{
    public class LayerRProp
    {
        protected int _inputsCount = 0;

        public int InputsCount => _inputsCount;

        protected int _neuronsCount = 0;

        public int NeuronsCount => _neuronsCount;

        protected NeuronRProp[] _neurons;

        public NeuronRProp[] Neurons => _neurons;

        protected double[] _output;

        public double[] Output => _output;

        private readonly object _lockLayer = new object();

        /// <summary>
        /// Outputs of the training forward pass (Forward): allocated once, not on every example
        /// </summary>
        private readonly double[] _forwardOutput;

        protected LayerRProp(int neuronsCount, int inputsCount)
        {
            _inputsCount = Math.Max(1, inputsCount);
            _neuronsCount = Math.Max(1, neuronsCount);
            _neurons = new NeuronRProp[_neuronsCount];
            _forwardOutput = new double[_neuronsCount];
        }

        /// <summary>
        /// Forward pass of NeuralNetworkRProp.Train: the outputs are stored in the neurons and in Output
        /// as Compute does, but in a buffer of the layer that the next call overwrites. Not thread-safe
        /// </summary>
        internal double[] Forward(double[] input)
        {
            for (int i = 0; i < _neurons.Length; i++)
                _forwardOutput[i] = _neurons[i].Compute(input);

            _output = _forwardOutput;

            return _forwardOutput;
        }
        
        /// <summary>
        /// Forward pass without changing the layer (inference): can be called from several threads at once
        /// </summary>
        internal double[] ComputeOutput(double[] input)
        {
            double[] output = new double[_neuronsCount];

            for (int i = 0; i < _neurons.Length; i++)
                output[i] = _neurons[i].ComputeOutput(input);

            return output;
        }

        /// <summary>
        /// Forward pass of training: the outputs are stored in Output and in the neurons. Not thread-safe
        /// </summary>
        public double[] Compute(double[] input)
        {
            lock (_lockLayer)
            {
                // local variable to avoid mutlithread conflicts
                double[] output = new double[_neuronsCount];

                // compute each neuron
                for (int i = 0; i < _neurons.Length; i++)
                    output[i] = _neurons[i].Compute(input);

                // assign output property as well (works correctly for single threaded usage)
                _output = output;

                return output;
            }
        }

        public void LoadMemoryLayerRProp(int layerNumber)
        {
            LoadMemoryLayerRProp(FileManager.ReadNetworkMemory("memory.txt"), layerNumber);
        }

        /// <summary>
        /// Loading the layer from already loaded memory (the memory file is read once for the whole network)
        /// </summary>
        internal void LoadMemoryLayerRProp(NetworkMemory memory, int layerNumber)
        {
            for (int i = 0; i < _neurons.Length; i++)
            {
                NeuronMemory neuronMemory = memory.GetNeuron(layerNumber, i);

                // Before, weights of another count were loaded, and the error showed up only when the layer computed:
                if (neuronMemory.Weights.Length != _inputsCount)
                {
                    throw new InvalidDataException($"Memory file \"{memory.Path}\": layer_{layerNumber} neuron_{i} has {neuronMemory.Weights.Length} weights, " +
                                                   $"the layer has {_inputsCount} inputs.");
                }

                // The network gets its own copy of the weights: networks loaded from one memory object are independent
                _neurons[i].Weights = (double[])neuronMemory.Weights.Clone();
                // The bias is offsetValue · offsetWeight, as BProp reads it (before, offsetValue was ignored,
                // so a network trained by BProp computed another function after loading here):
                _neurons[i].Threshold = neuronMemory.OffsetValue * neuronMemory.OffsetWeight;
            }
        }

        [Obsolete("Appends the layer to the memory file, opening it for every neuron; the file is not written atomically. Use NeuralNetworkRProp.SaveMemory. Will be removed in 2.0, see docs/MIGRATION.md in https://github.com/Turchak411/NN.Eva")]
        public void SaveMemory(int layerNumber, string path)
        {
            using (StreamWriter fileWriter = new StreamWriter(path, true))
            {
                WriteMemory(fileWriter, layerNumber);
            }
        }

        /// <summary>
        /// Writing the lines of the layer's neurons to the memory file
        /// </summary>
        internal void WriteMemory(TextWriter fileWriter, int layerNumber)
        {
            for (int i = 0; i < _neurons.Length; i++)
            {
                _neurons[i].WriteMemory(fileWriter, layerNumber, i);
            }
        }
    }
}
