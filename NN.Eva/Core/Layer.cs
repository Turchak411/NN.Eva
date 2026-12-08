using NN.Eva.Services;
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using NN.Eva.Core.Database;
using NN.Eva.Models;

namespace NN.Eva.Core
{
    // Hidden from IntelliSense: the machinery of the library, it will be internal in 2.0 (see docs/MIGRATION.md)
    [System.ComponentModel.EditorBrowsable(System.ComponentModel.EditorBrowsableState.Never)]
    public class Layer
    {
        public Guid Id { get; set; } = Guid.NewGuid();

        private Neuron[] _neuronList;

        /// <summary>
        /// Answers of the neurons in the training forward pass (Forward): the buffer is allocated once,
        /// not on every example (6.4)
        /// </summary>
        private double[] _answers;

        private Layer(Neuron[] neurons)
        {
            _neuronList = neurons;
            _answers = new double[neurons.Length];
        }

        /// <summary>
        /// Copy with its own weights
        /// </summary>
        internal Layer Clone()
        {
            return new Layer(_neuronList.Select(neuron => neuron.Clone()).ToArray());
        }

        /// <summary>
        /// Layer from the clear memory
        /// </summary>
        public Layer(int neuronCount, int layerNumber, double alpha)
            : this(FileManager.ReadClearMemory(), neuronCount, layerNumber, alpha) { }

        /// <summary>
        /// Layer from the memory file in the memory folder
        /// </summary>
        public Layer(int neuronCount, int layerNumber, string memoryPath, double alpha)
            : this(FileManager.ReadNetworkMemory(memoryPath), neuronCount, layerNumber, alpha) { }

        /// <summary>
        /// Layer from already loaded memory (the memory file is read once for the whole network)
        /// </summary>
        internal Layer(NetworkMemory memory, int neuronCount, int layerNumber, double alpha)
            : this(memory, neuronCount, layerNumber, alpha, ActivationFunction.Sigmoid) { }

        /// <summary>
        /// Layer from already loaded memory with the activation function of the network
        /// (before, it was always the sigmoid)
        /// </summary>
        internal Layer(NetworkMemory memory, int neuronCount, int layerNumber, double alpha, ActivationFunction activationFunction)
            : this(ReadWeights(memory, neuronCount, layerNumber), ReadBiases(memory, neuronCount, layerNumber), activationFunction, alpha) { }

        /// <summary>
        /// Weights [neuron][input] of the layer in the memory (the arrays of the memory: the constructor copies them).
        /// Before, this constructor had its own copy of the loop of Layer(weights, biases, activationFunction, alpha)
        /// </summary>
        private static double[][] ReadWeights(NetworkMemory memory, int neuronCount, int layerNumber)
        {
            double[][] weights = new double[neuronCount][];

            for (int i = 0; i < neuronCount; i++)
            {
                weights[i] = memory.GetNeuron(layerNumber, i).Weights;
            }

            return weights;
        }

        /// <summary>
        /// Biases [neuron] of the layer in the memory: b = offsetValue · offsetWeight
        /// </summary>
        private static double[] ReadBiases(NetworkMemory memory, int neuronCount, int layerNumber)
        {
            double[] biases = new double[neuronCount];

            for (int i = 0; i < neuronCount; i++)
            {
                NeuronMemory neuronMemory = memory.GetNeuron(layerNumber, i);
                biases[i] = neuronMemory.OffsetValue * neuronMemory.OffsetWeight;
            }

            return biases;
        }

        /// <summary>
        /// Layer with weights [neuron][input] and biases [neuron] of NetworkParameters (copies of the arrays)
        /// </summary>
        internal Layer(double[][] weights, double[] biases, ActivationFunction activationFunction, double alpha)
        {
            _neuronList = new Neuron[weights.Length];

            for (int i = 0; i < weights.Length; i++)
            {
                _neuronList[i] = new Neuron((double[])weights[i].Clone(), Neuron.BiasOffsetValue, biases[i], activationFunction, alpha);
            }

            _answers = new double[weights.Length];
        }

        /// <summary>
        /// Copies of the weights [neuron][input] of the layer and its biases [neuron]
        /// </summary>
        internal void ExportParameters(out double[][] weights, out double[] biases)
        {
            weights = new double[_neuronList.Length][];
            biases = new double[_neuronList.Length];

            for (int i = 0; i < _neuronList.Length; i++)
            {
                weights[i] = (double[])_neuronList[i].Weights.Clone();
                biases[i] = _neuronList[i].Bias;
            }
        }

        #region Handling

        /// <summary>
        /// Forward pass of training: the answers of the neurons are stored for TeachBProp. Not thread-safe
        /// </summary>
        public double[] Handle(double[] data)
        {
            double[] layerResultVector = new double[_neuronList.Length];

            for (int i = 0; i < _neuronList.Length; i++)
            {
                layerResultVector[i] = _neuronList[i].Handle(data);
            }

            return layerResultVector;
        }

        /// <summary>
        /// Forward pass without changing the layer (inference): can be called from several threads at once
        /// </summary>
        internal double[] Compute(double[] data)
        {
            double[] layerResultVector = new double[_neuronList.Length];

            for (int i = 0; i < _neuronList.Length; i++)
            {
                layerResultVector[i] = _neuronList[i].Compute(data);
            }

            return layerResultVector;
        }

        /// <summary>
        /// Forward pass of training (TeachBProp): the answers are stored in the neurons and in the buffer of the layer,
        /// which is returned. The buffer is overwritten by the next call. Not thread-safe
        /// </summary>
        internal double[] Forward(double[] data)
        {
            for (int i = 0; i < _neuronList.Length; i++)
            {
                _answers[i] = _neuronList[i].Handle(data);
            }

            return _answers;
        }

        /// <summary>
        /// Answers of the last Forward call (the buffer itself, without copying)
        /// </summary>
        internal double[] LastForwardAnswers => _answers;

        /// <summary>
        /// Length of the input vector of the layer
        /// </summary>
        internal int InputsCount => _neuronList[0].Weights.Length;

        #endregion

        #region Teaching

        #region Error calculating

        public void CalcErrorAsOut(double[] rightAnswersSet)
        {
            for (int i = 0; i < _neuronList.Length; i++)
            {
                _neuronList[i].CalcErrorForOutNeuron(rightAnswersSet[i]);
            }
        }

        public void CalcErrorAsHidden(double[][] nextLayerWeights, double[] nextLayerErrors)
        {
            for (int i = 0; i < _neuronList.Length; i++)
            {
                _neuronList[i].CalcErrorForHiddenNeuron(i, nextLayerWeights, nextLayerErrors);
            }
        }

        /// <summary>
        /// Errors of a hidden layer from the neurons of the next layer, without arrays of their weights and errors
        /// </summary>
        internal void CalcErrorAsHidden(Layer nextLayer)
        {
            for (int i = 0; i < _neuronList.Length; i++)
            {
                _neuronList[i].CalcErrorForHiddenNeuron(i, nextLayer._neuronList);
            }
        }

        /// <summary>
        /// Half of the sum of squared errors of the answers of the last Forward call (the layer is the output one)
        /// </summary>
        internal double GetHalfSquaredError(double[] rightAnswersSet)
        {
            double sum = 0;

            for (int i = 0; i < _answers.Length; i++)
            {
                double delta = rightAnswersSet[i] - _answers[i];
                sum += delta * delta;
            }

            return sum / 2;
        }

        #endregion

        #region Weights changing

        public void ChangeWeightsBProp(double learnSpeed, double[] answersFromPrevLayer)
        {
            foreach (Neuron neuron in _neuronList)
            {
                neuron.ChangeWeightsBProp(learnSpeed, answersFromPrevLayer);
            }
        }

        #endregion

        public double[] GetLastAnswers()
        {
            double[] lastAnswers = new double[_neuronList.Length];

            for (int i = 0; i < _neuronList.Length; i++)
            {
                lastAnswers[i] = _neuronList[i].LastAnswer;
            }

            return lastAnswers;
        }

        public double[][] GetWeights()
        {
            double[][] weights = new double[_neuronList.Length][];

            for (int i = 0; i < _neuronList.Length; i++)
            {
                weights[i] = _neuronList[i].Weights;
            }

            return weights;
        }

        public double[] GetNeuronErrors()
        {
            double[] errors = new double[_neuronList.Length];

            for (int i = 0; i < _neuronList.Length; i++)
            {
                errors[i] = _neuronList[i].Error;
            }

            return errors;
        }

        #endregion

        #region Memory operations

        [Obsolete("Appends the layer to the memory file, opening it for every neuron; the file is not written atomically. Use NeuralNetwork.SaveMemory. Will be removed in 2.0, see docs/MIGRATION.md in https://github.com/Turchak411/NN.Eva")]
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
            for (int i = 0; i < _neuronList.Length; i++)
            {
                _neuronList[i].WriteMemory(fileWriter, layerNumber, i);
            }
        }

        #region Database operations

        /// <summary>
        /// Layer's rows for the database (see NeuralNetwork.SaveMemoryToDB)
        /// </summary>
        internal LayerDBRecord ToDBRecord()
        {
            var record = new LayerDBRecord { Id = Id };

            for (int i = 0; i < _neuronList.Length; i++)
            {
                record.Neurons.Add(_neuronList[i].ToDBRecord());
            }

            return record;
        }

        [Obsolete("Inserts every row by a separate query with its own connection, without a transaction. Use NeuralNetwork.SaveMemoryToDB: it saves the whole network in one transaction. Will be removed in 2.0, see docs/MIGRATION.md in https://github.com/Turchak411/NN.Eva")]
        public void SaveMemoryToDB(Guid networkId, Guid userId, int number, DBInserter dbInserter)
        {
            // Saving layer info:
            dbInserter.InsertLayer(Id, userId, networkId, number);

            // Saving neurons info:
            for (int i = 0; i < _neuronList.Length; i++)
            {
                _neuronList[i].SaveMemoryToDB(Id, userId, i, dbInserter);
            }
        }

        /// <summary>
        /// Deleting weights and neurons of this layer from database.
        /// The layer row itself is deleted together with the network (see DBDeleter.DeleteNetwork).
        /// </summary>
        /// <param name="networkId">Not used, kept for compatibility</param>
        /// <param name="dbDeleter"></param>
        public void DBMemoryAbort(Guid networkId, DBDeleter dbDeleter)
        {
            // Deleting weights of each neuron:
            foreach (Neuron neuron in _neuronList)
            {
                neuron.DBMemoryAbort(Id, dbDeleter);
            }

            // Deleting all neurons of the layer with one query:
            dbDeleter.DeleteFromTableNeurons(Id);
        }

        #endregion

        #endregion
    }
}
