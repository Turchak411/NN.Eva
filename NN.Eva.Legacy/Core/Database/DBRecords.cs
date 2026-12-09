using System;
using System.Collections.Generic;

namespace NN.Eva.Core.Database
{
    /// <summary>
    /// Network's rows for the database: the row of table "networks" and the rows of its layers
    /// </summary>
    internal sealed class NetworkDBRecord
    {
        public Guid Id;
        public Guid UserId;
        public DateTime SavingDate;
        public string NetworkStructure;
        public int Iterations;
        public List<LayerDBRecord> Layers = new List<LayerDBRecord>();
    }

    /// <summary>
    /// Layer's row of table "layers" and the rows of its neurons (in the order of their numbers)
    /// </summary>
    internal sealed class LayerDBRecord
    {
        public Guid Id;
        public List<NeuronDBRecord> Neurons = new List<NeuronDBRecord>();
    }

    /// <summary>
    /// Neuron's row of table "neurons" and its weights (rows of table "weights", in the order of their numbers)
    /// </summary>
    internal sealed class NeuronDBRecord
    {
        public Guid Id;
        public double OffsetValue;
        public double OffsetWeight;
        public double[] Weights;
    }

    /// <summary>
    /// One INSERT statement of several rows: "INSERT INTO table VALUES (@p0, @p1, ...), (...)" and the values of its parameters
    /// </summary>
    internal sealed class DBInsertBatch
    {
        public DBInsertBatch(string tableName, string query, List<object> values, int rowsCount)
        {
            TableName = tableName;
            Query = query;
            Values = values;
            RowsCount = rowsCount;
        }

        public string TableName { get; }

        public string Query { get; }

        /// <summary>
        /// Value of the parameter "@p{index}"
        /// </summary>
        public List<object> Values { get; }

        public int RowsCount { get; }
    }
}
