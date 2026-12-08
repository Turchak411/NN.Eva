using System;
using System.IO;
using NN.Eva.Core.ResilientPropagation.ActivationFunctions;
using NN.Eva.Services;

namespace NN.Eva.Core.ResilientPropagation
{
    // Hidden from IntelliSense: the machinery of the library, it will be internal in 2.0 (see docs/MIGRATION.md)
    [System.ComponentModel.EditorBrowsable(System.ComponentModel.EditorBrowsableState.Never)]
    public class NeuronRProp
    {
        /// <summary>
        /// Neuron's inputs count
        /// </summary>
        protected int _inputsCount = 0;

        /// <summary>
        /// Neuron's weights
        /// </summary>
        protected double[] _weights = null;

        /// <summary>
        /// Neuron's output value
        /// </summary>
        protected double _output = 0;


        public int InputsCount => _inputsCount;

        public double Output => _output;

        public double[] Weights
        {
            get => _weights;
            internal set => _weights = value;
        } 

        protected IActivationFunction _function = null;

        protected double _threshold = 0.0;

        public double Threshold
        {
            get => _threshold;
            internal set => _threshold = value;
        }

        /// <summary>
        /// Neuron's activation function.
        /// </summary>
        /// 
        public IActivationFunction ActivationFunction
        {
            get => _function;
            set => _function = value;
        }

        public NeuronRProp(int inputs, IActivationFunction function) : this(inputs) => _function = function;
       

        public NeuronRProp(int inputs)
        {
            _inputsCount = inputs;
            _weights = new double[_inputsCount];
        }


        /// <summary>
        /// Forward pass of training: the output is stored in Output. Not thread-safe;
        /// NeuralNetworkRProp.Compute uses ComputeOutput, which stores nothing
        /// </summary>
        public double Compute(double[] input)
        {
            double output = ComputeOutput(input);

            // assign output property as well (works correctly for single threaded usage)
            _output = output;

            return output;
        }

        /// <summary>
        /// Forward pass without changing the neuron: can be called from several threads at once
        /// (not concurrently with training, which changes the weights)
        /// </summary>
        internal double ComputeOutput(double[] input)
        {
            // check for corrent input vector
            if (input.Length != _inputsCount)
                throw new ArgumentException("Wrong length of the input vector.");

            // The same forward pass as in BProp and the genetic algorithm:
            return NetworkParameters.ComputeNeuron(_function, _weights, _threshold, input);
        }


        [Obsolete("Appends the neuron to the memory file, opening it for every neuron; the file is not written atomically. Use NeuralNetworkRProp.SaveMemory. Will be removed in 2.0, see docs/MIGRATION.md in https://github.com/Turchak411/NN.Eva")]
        public void SaveMemory(int layerNumber, int neuronNumber, string memoryPath)
        {
            using (StreamWriter fileWriter = new StreamWriter(memoryPath, true))
            {
                WriteMemory(fileWriter, layerNumber, neuronNumber);
            }
        }

        /// <summary>
        /// Writing the neuron's line of the memory file
        /// </summary>
        internal void WriteMemory(TextWriter fileWriter, int layerNumber, int neuronNumber)
        {
            // The bias b is saved as offsetValue = 1, offsetWeight = b (BProp and the genetic algorithm read it as their product):
            FileManager.WriteNeuron(fileWriter, layerNumber, neuronNumber, _weights, Neuron.BiasOffsetValue, _threshold);
        }

    }
}
