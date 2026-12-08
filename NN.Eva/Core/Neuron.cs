using System;
using System.IO;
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

        private Neuron(double[] weights, double bias, IActivationFunction function)
        {
            _weights = weights;
            _bias = bias;
            _error = 1;
            _function = function;
        }

        /// <summary>
        /// Copy with its own weights (the activation function object is stateless and is shared)
        /// </summary>
        internal Neuron Clone()
        {
            return new Neuron((double[])_weights.Clone(), _bias, _function);
        }

        #region Handling

        /// <summary>
        /// Forward pass of training: the answer is stored for CalcError... and ChangeWeightsBProp.
        /// Not thread-safe; for inference NeuralNetwork.Handle uses Compute, which stores nothing
        /// </summary>
        public double Handle(double[] data)
        {
            double actFunc = Compute(data);

            _lastAnswer = actFunc;
            return actFunc;
        }

        /// <summary>
        /// Forward pass without changing the neuron: can be called from several threads at once
        /// (not concurrently with training, which changes the weights)
        /// </summary>
        internal double Compute(double[] data)
        {
            return _function.ActivationFunction(CalcSum(data));
        }

        private double CalcSum(double[] data)
        {
            double[] weights = _weights;
            double x = 0;

            for (int i = 0; i < weights.Length; i++)
            {
                x += weights[i] * data[i];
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

            for (int k = 0; k < nextLayerWeights.Length; k++)
            {
                sum += nextLayerWeights[k][neuronIndex] * nextLayerErrors[k];
            }

            _error = _error * sum;

            return _error;
        }

        /// <summary>
        /// Error of a hidden neuron from the neurons of the next layer directly
        /// (the public overload needs arrays of their weights and errors, which were created for every example)
        /// </summary>
        internal void CalcErrorForHiddenNeuron(int neuronIndex, Neuron[] nextLayerNeurons)
        {
            double sum = 0;

            for (int k = 0; k < nextLayerNeurons.Length; k++)
            {
                sum += nextLayerNeurons[k]._weights[neuronIndex] * nextLayerNeurons[k]._error;
            }

            _error = _function.Derivative2Function(_lastAnswer) * sum;
        }

        #endregion

        #region Weights changing

        public void ChangeWeightsBProp(double learnSpeed, double[] answersFromPrevLayer)
        {
            // A for loop: before, the array was changed while foreach enumerated it
            for (int i = 0; i < _weights.Length; i++)
            {
                _weights[i] = _weights[i] + learnSpeed * _error * answersFromPrevLayer[i];
            }

            // Изменение величины смещения: ∂z/∂b = 1, so the bias is learned as a weight of the constant input 1
            // (before, offsetWeight was changed without the factor offsetValue = 0.5 of its gradient):
            _bias = _bias + learnSpeed * _error;
        }

        #endregion

        #endregion

        #region Memory operations

        [Obsolete("Appends the neuron to the memory file, opening it for every neuron; the file is not written atomically. Use NeuralNetwork.SaveMemory. Will be removed in 2.0, see docs/MIGRATION.md in https://github.com/Turchak411/NN.Eva")]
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
            // The bias is saved as offsetValue = 1, offsetWeight = b (as RProp saves it); previous versions read it the same way:
            FileManager.WriteNeuron(fileWriter, layerNumber, neuronNumber, _weights, BiasOffsetValue, _bias);
        }

        #region Database operations

        /// <summary>
        /// Neuron's rows for the database (see NeuralNetwork.SaveMemoryToDB)
        /// </summary>
        internal NeuronDBRecord ToDBRecord()
        {
            return new NeuronDBRecord
            {
                Id = Id,
                OffsetValue = BiasOffsetValue,
                OffsetWeight = _bias,
                Weights = _weights
            };
        }

        [Obsolete("Inserts every weight by a separate query with its own connection, without a transaction. Use NeuralNetwork.SaveMemoryToDB: it saves the whole network in one transaction. Will be removed in 2.0, see docs/MIGRATION.md in https://github.com/Turchak411/NN.Eva")]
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
