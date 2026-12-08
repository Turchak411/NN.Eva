using NN.Eva.Core.ResilientPropagation.ActivationFunctions;
using NN.Eva.Models;

namespace NN.Eva.Core.GeneticAlgorithm
{
    public class NeuronGeneticAlg
    {
        public double[] Weights { get; set; }

        public double OffsetValue { get; set; }

        public double OffsetWeight { get; set; }

        public ActivationFunction ActivationFunctionType
        {
            get => _activationFunctionType;
            set
            {
                _activationFunctionType = value;
                _function = null;
            }
        }

        /// <summary>
        /// Slope of the sigmoid. Default 1 - as before for the public constructors;
        /// the training sets NetworkStructure.Alpha, as BProp and RProp use it
        /// </summary>
        internal double Alpha
        {
            get => _alpha;
            set
            {
                _alpha = value;
                _function = null;
            }
        }

        private ActivationFunction _activationFunctionType;

        private double _alpha = 1.0;

        /// <summary>
        /// The same activation function as in BProp and RProp (before, it was a separate switch without Alpha)
        /// </summary>
        private IActivationFunction _function;

        public double Handle(double[] data)
        {
            if (_function == null)
            {
                _function = ActivationFunctionFactory.Create(_activationFunctionType, _alpha);
            }

            double x = CalcSum(data);
            double actFunc = _function.ActivationFunction(x);

            return actFunc;
        }

        private double CalcSum(double[] data)
        {
            double x = 0;

            for (int i = 0; i < Weights.Length; i++)
            {
                x += Weights[i] * data[i];
            }

            return x + OffsetValue * OffsetWeight;
        }
    }
}
