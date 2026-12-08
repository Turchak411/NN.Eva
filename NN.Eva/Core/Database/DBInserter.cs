using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Text;
using MySql.Data.MySqlClient;
using NN.Eva.Models;
using NN.Eva.Models.Database;
using NN.Eva.Services;

namespace NN.Eva.Core.Database
{
    // Hidden from IntelliSense: the machinery of the library, it will be internal in 2.0 (see docs/MIGRATION.md)
    [System.ComponentModel.EditorBrowsable(System.ComponentModel.EditorBrowsableState.Never)]
    public class DBInserter
    {
        /// <summary>
        /// Database configuration
        /// </summary>
        public DatabaseConfig DatabaseConfiguration { get; set; }

        public DBInserter(DatabaseConfig databaseConfiguration)
        {
            DatabaseConfiguration = databaseConfiguration;
        }

        private const string ObsoleteRowByRowMessage = "Opens a connection for every row, without a transaction: a failure in the middle leaves a part of the network in the database, and every failed row writes its own error log. Use NeuralNetwork.SaveMemoryToDB: it saves the whole network in one transaction. Will be removed in 2.0, see docs/MIGRATION.md in https://github.com/Turchak411/NN.Eva";

        /// <summary>
        /// Maximum rows of one INSERT statement. A row of "weights" has 5 parameters,
        /// so a statement has at most 5000 parameters and stays far below max_allowed_packet (64 MB by default)
        /// </summary>
        internal const int RowsPerInsert = 1000;

        /// <summary>
        /// Saving the whole network (rows of "networks", "layers", "neurons" and "weights") through one connection
        /// in one transaction, by INSERT statements of up to RowsPerInsert rows.
        /// Before, every row was a separate INSERT with its own connection: 100 000 weights were 100 000 round trips,
        /// and a failure in the middle left a part of the network in the database
        /// </summary>
        /// <exception cref="MySqlException">The database is not available or an insert failed: nothing is saved
        /// (the transaction is rolled back when disposed)</exception>
        internal void InsertNetworkMemory(NetworkDBRecord network)
        {
            List<DBInsertBatch> batches = BuildInsertBatches(network, RowsPerInsert);

            using (MySqlConnection connection = DBSchema.OpenConnection(DatabaseConfiguration))
            using (MySqlTransaction transaction = connection.BeginTransaction())
            {
                foreach (DBInsertBatch batch in batches)
                {
                    using (var command = new MySqlCommand(batch.Query, connection, transaction))
                    {
                        for (int i = 0; i < batch.Values.Count; i++)
                        {
                            command.Parameters.AddWithValue(ParameterName(i), batch.Values[i]);
                        }

                        command.ExecuteNonQuery();
                    }
                }

                transaction.Commit();
            }
        }

        /// <summary>
        /// INSERT statements of the network: parents before children ("networks", "layers", "neurons", "weights"),
        /// so foreign keys are satisfied; every statement has up to rowsPerInsert rows.
        /// Values are passed as parameters and never become part of the SQL text
        /// </summary>
        internal static List<DBInsertBatch> BuildInsertBatches(NetworkDBRecord network, int rowsPerInsert)
        {
            if (rowsPerInsert <= 0)
            {
                throw new ArgumentOutOfRangeException(nameof(rowsPerInsert), rowsPerInsert, "A positive count of rows is expected.");
            }

            string userId = network.UserId.ToString();
            var batches = new List<DBInsertBatch>();

            // The values of a row follow DBTable.Columns of its table:
            AddInsertBatches(batches, DBSchema.Networks, rowsPerInsert, new[]
            {
                new object[] { network.Id.ToString(), userId, network.SavingDate, network.NetworkStructure, network.Iterations }
            });

            AddInsertBatches(batches, DBSchema.Layers, rowsPerInsert,
                network.Layers.Select((layer, number) => new object[] { layer.Id.ToString(), userId, network.Id.ToString(), number }));

            AddInsertBatches(batches, DBSchema.Neurons, rowsPerInsert,
                network.Layers.SelectMany(layer => layer.Neurons.Select((neuron, number) => new object[]
                {
                    neuron.Id.ToString(), userId, layer.Id.ToString(), number, neuron.OffsetValue, neuron.OffsetWeight
                })));

            AddInsertBatches(batches, DBSchema.Weights, rowsPerInsert,
                network.Layers.SelectMany(layer => layer.Neurons)
                              .SelectMany(neuron => neuron.Weights.Select((weight, number) => new object[]
                              {
                                  Guid.NewGuid().ToString(), userId, neuron.Id.ToString(), number, weight
                              })));

            return batches;
        }

        /// <summary>
        /// "INSERT INTO `table` (`c0`, `c1`, ...) VALUES (@p0, @p1, ...), (...)": the columns are named,
        /// so the statement does not depend on the order or the count of the table's columns
        /// (before, "INSERT INTO table VALUES(...)" broke on any change of the table)
        /// </summary>
        private static void AddInsertBatches(List<DBInsertBatch> batches, DBTable table, int rowsPerInsert, IEnumerable<object[]> rows)
        {
            StringBuilder query = null;
            List<object> values = null;
            int rowsCount = 0;

            foreach (object[] row in rows)
            {
                if (row.Length != table.Columns.Length)
                {
                    throw new ArgumentException($"A row of table \"{table.Name}\" has {row.Length} values, {table.Columns.Length} are expected.", nameof(rows));
                }

                if (query == null || values == null)
                {
                    query = new StringBuilder(DBSchema.InsertQueryStart(table));
                    values = new List<object>();
                }
                else
                {
                    query.Append(", ");
                }

                query.Append('(');

                for (int i = 0; i < row.Length; i++)
                {
                    if (i > 0)
                    {
                        query.Append(", ");
                    }

                    query.Append(ParameterName(values.Count));
                    values.Add(row[i]);
                }

                query.Append(')');
                rowsCount++;

                if (rowsCount == rowsPerInsert)
                {
                    batches.Add(new DBInsertBatch(table.Name, query.ToString(), values, rowsCount));
                    query = null;
                    rowsCount = 0;
                }
            }

            if (query != null)
            {
                batches.Add(new DBInsertBatch(table.Name, query.ToString(), values, rowsCount));
            }
        }

        private static string ParameterName(int index)
        {
            return "@p" + index.ToString(CultureInfo.InvariantCulture);
        }

        /// <summary>
        /// Inserting networks data to table "networks" (the date of saving is UTC)
        /// </summary>
        /// <param name="id"></param>
        /// <param name="userId"></param>
        /// <param name="iterations"></param>
        /// <param name="networkStructure"></param>
        [Obsolete(ObsoleteRowByRowMessage)]
        public void InsertNetwork(Guid id, Guid userId, int iterations, string networkStructure)
        {
            InsertRow(DBSchema.Networks, id.ToString(), userId.ToString(), DBSchema.GetSavingDate(), networkStructure, iterations);
        }

        /// <summary>
        /// Inserting layers data to table "layers"
        /// </summary>
        /// <param name="id"></param>
        /// <param name="userId"></param>
        /// <param name="networkId"></param>
        /// <param name="number"></param>
        [Obsolete(ObsoleteRowByRowMessage)]
        public void InsertLayer(Guid id, Guid userId, Guid networkId, int number)
        {
            InsertRow(DBSchema.Layers, id.ToString(), userId.ToString(), networkId.ToString(), number);
        }

        /// <summary>
        /// Inserting neurons data to table "neurons"
        /// </summary>
        /// <param name="id"></param>
        /// <param name="userId"></param>
        /// <param name="layerId"></param>
        /// <param name="number"></param>
        /// <param name="offsetValue"></param>
        /// <param name="offsetWeight"></param>
        [Obsolete(ObsoleteRowByRowMessage)]
        public void InsertNeuron(Guid id, Guid userId, Guid layerId, int number, double offsetValue, double offsetWeight)
        {
            InsertRow(DBSchema.Neurons, id.ToString(), userId.ToString(), layerId.ToString(), number, offsetValue, offsetWeight);
        }

        /// <summary>
        /// Inserting weights data to table "weights"
        /// </summary>
        /// <param name="neuronId"></param>
        /// <param name="userId"></param>
        /// <param name="number"></param>
        /// <param name="value"></param>
        [Obsolete(ObsoleteRowByRowMessage)]
        public void InsertWeight(Guid neuronId, Guid userId, int number, double value)
        {
            InsertRow(DBSchema.Weights, Guid.NewGuid().ToString(), userId.ToString(), neuronId.ToString(), number, value);
        }

        /// <summary>
        /// Inserting one row with its own connection; an error is logged and not thrown (as the row-by-row methods did before).
        /// Before, a failed creation of the connection left it null, and NullReferenceException was logged as the insert error
        /// </summary>
        private void InsertRow(DBTable table, params object[] values)
        {
            var batches = new List<DBInsertBatch>();
            AddInsertBatches(batches, table, 1, new[] { values });
            DBInsertBatch batch = batches[0];

            try
            {
                using (MySqlConnection connection = DBSchema.OpenConnection(DatabaseConfiguration))
                using (var command = new MySqlCommand(batch.Query, connection))
                {
                    for (int i = 0; i < batch.Values.Count; i++)
                    {
                        command.Parameters.AddWithValue(ParameterName(i), batch.Values[i]);
                    }

                    command.ExecuteNonQuery();
                }
            }
            catch (Exception ex)
            {
                // The whole exception, logged once (before, also printed to the console):
                Logger.LogError(ErrorType.DBInsertError, ex, $"Insert-error in table \"{table.Name}\"!");
            }
        }
    }
}
