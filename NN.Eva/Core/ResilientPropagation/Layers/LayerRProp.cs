using System;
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

        protected LayerRProp(int neuronsCount, int inputsCount)
        {
            _inputsCount = Math.Max(1, inputsCount);
            _neuronsCount = Math.Max(1, neuronsCount);
            _neurons = new NeuronRProp[_neuronsCount];
        }
        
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

                _neurons[i].Weights = neuronMemory.Weights;
                // The bias is offsetValue · offsetWeight, as BProp reads it (before, offsetValue was ignored,
                // so a network trained by BProp computed another function after loading here):
                _neurons[i].Threshold = neuronMemory.OffsetValue * neuronMemory.OffsetWeight;
            }
        }

        public void SaveMemory(int layerNumber, string path)
        {
            for (int i = 0; i < _neurons.Length; i++)
            {
                _neurons[i].SaveMemory(layerNumber, i, path);
            }
        }
    }
}
