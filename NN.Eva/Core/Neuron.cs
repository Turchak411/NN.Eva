using System;
using NN.Eva.Core.Database;
using NN.Eva.Core.ResilientPropagation.ActivationFunctions;
using NN.Eva.Models;
using NN.Eva.Services;

namespace NN.Eva.Core
{
    public class Neuron
    {
        public Guid Id { get; set; } = Guid.NewGuid();

        private double[] _weights;

        /// <summary>
        /// Bias b: z = w·x + b. The memory file stores it as offsetValue · offsetWeight;
        /// RProp and the genetic algorithm read it the same way (before, each algorithm had its own bias)
        /// </summary>
        private double _bias;

        private double _lastAnswer;

        private double _error;

        /// <summary>
        /// Activation function and its derivative (before, the derivative was always the sigmoid's one)
        /// </summary>
        private readonly IActivationFunction _function;

        /// <summary>
        /// offsetValue of a saved bias: the bias b is saved as offsetValue = 1, offsetWeight = b
        /// </summary>
        internal const double BiasOffsetValue = 1.0;

        #region Out properties

        public double Error => _error;

        internal double Bias => _bias;

        public double[] Weights => _weights;

        public double LastAnswer => _lastAnswer;

        #endregion

        private Neuron() { }

        public Neuron(double[] weightsValues, double offsetValue, double offsetWeight, ActivationFunction activationFunctionType, double alpha = 1)
        {
            _weights = weightsValues;
            _bias = offsetValue * offsetWeight;

            _error = 1;
            _function = ActivationFunctionFactory.Create(activationFunctionType, alpha);
        }

        #region Handling

        public double Handle(double[] data)
        {
            double x = CalcSum(data);
            double actFunc = _function.ActivationFunction(x);

            _lastAnswer = actFunc;
            return actFunc;
        }

        private double CalcSum(double[] data)
        {
            double x = 0;

            int foreachIndex = 0;

            foreach (double weight in _weights)
            {
                x += weight * data[foreachIndex];
                foreachIndex++;
            }

            return x + _bias;
        }

        #endregion

        #region Teaching

        #region Error calculating

        public void CalcErrorForOutNeuron(double rightAnswer)
        {
            // The derivative of the neuron's activation function by its output (for the sigmoid - α·y·(1 - y), as before):
            _error = (rightAnswer - _lastAnswer) * _function.Derivative2Function(_lastAnswer);
        }

        public double CalcErrorForHiddenNeuron(int neuronIndex, double[][] nextLayerWeights, double[] nextLayerErrors)
        {
            // Вычисление производной активационной функции:
            _error = _function.Derivative2Function(_lastAnswer);

            // Суммирование ошибок со следующего слоя:
            double sum = 0;

            int foreachIndex = 0;

            foreach (double[] nextLayerWeight in nextLayerWeights)
            {
                sum += nextLayerWeight[neuronIndex] * nextLayerErrors[foreachIndex];
                foreachIndex++;
            }

            _error = _error * sum;

            return _error;
        }

        #endregion

        #region Weights changing

        public void ChangeWeightsBProp(double learnSpeed, double[] answersFromPrevLayer)
        {
            int foreachIndex = 0;

            foreach(double weight in _weights)
            {
                _weights[foreachIndex] = weight + learnSpeed * _error * answersFromPrevLayer[foreachIndex];
                foreachIndex++;
            }

            // Изменение величины смещения: ∂z/∂b = 1, so the bias is learned as a weight of the constant input 1
            // (before, offsetWeight was changed without the factor offsetValue = 0.5 of its gradient):
            _bias = _bias + learnSpeed * _error;
        }

        #endregion

        #endregion

        #region Memory operations

        public void SaveMemory(int layerNumber, int neuronNumber, string memoryPath)
        {
            // The bias is saved as offsetValue = 1, offsetWeight = b (as RProp saves it); previous versions read it the same way:
            FileManager.SaveMemory(layerNumber, neuronNumber, _weights, BiasOffsetValue, _bias, memoryPath);
        }

        #region Database operations

        public void SaveMemoryToDB(Guid layerId, Guid userId, int number, DBInserter dbInserter)
        {
            // Saving networks info:
            dbInserter.InsertNeuron(Id, userId, layerId, number, BiasOffsetValue, _bias);

            // Saving weights info:
            for (int i = 0; i < _weights.Length; i++)
            {
                dbInserter.InsertWeight(Id, userId, i, _weights[i]);
            }
        }

        /// <summary>
        /// Deleting weights of this neuron from database.
        /// The neuron row itself is deleted together with its layer (see Layer.DBMemoryAbort).
        /// </summary>
        /// <param name="layerId">Not used, kept for compatibility</param>
        /// <param name="dbDeleter"></param>
        public void DBMemoryAbort(Guid layerId, DBDeleter dbDeleter)
        {
            // One query deletes all weights of the neuron:
            dbDeleter.DeleteFromTableWeights(Id);
        }

        #endregion

        #endregion
    }
}
